"""Batched CTC decoding (greedy or pyctcdecode beam search) to JSONL.

Emits raw JSONL predictions decoupled from the untouched December 2026
baseline evaluation scorer (`asr_eval/src/eval/eval.py`):
    {"utt_id": ..., "source": ..., "reference": ..., "prediction": ..., "audio_duration_s": ...}
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.factory import build_processor_and_model


def _load_audio_16k(path: Path, target_sr: int = 16000) -> tuple[np.ndarray, float]:
    array, sr = sf.read(str(path), dtype="float32", always_2d=False)
    array = np.asarray(array, dtype=np.float32)
    if array.ndim > 1:
        array = array.mean(axis=1)
    if sr != target_sr:
        import librosa

        array = librosa.resample(array, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr
    duration_s = float(array.shape[0] / sr)
    return array, duration_s


def _load_test_items(test_dataset: str | Path) -> list[dict[str, Any]]:
    """Load test utterances from a JSONL manifest (asr_eval format) or Arrow dataset."""
    path = Path(test_dataset).expanduser().resolve()
    items: list[dict[str, Any]] = []

    if path.is_file() and path.suffix == ".jsonl":
        # Infer base dir for relative audio_path entries (e.g., asr_eval/data/manifests/...)
        base_dir = path.parent.parent.parent if path.parent.name == "manifests" else path.parent
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                utt_id = str(row.get("utt_id") or row.get("id"))
                audio_path_raw = row.get("audio_path") or row.get("path")
                audio_path = Path(audio_path_raw)
                if not audio_path.is_absolute():
                    audio_path = (base_dir / audio_path).resolve()
                items.append(
                    {
                        "utt_id": utt_id,
                        "source": str(row.get("source", "unknown")),
                        "reference": str(row.get("reference") or row.get("raw_text") or ""),
                        "audio_path": audio_path,
                        "audio_array": None,
                        "duration_s": float(row.get("duration_sec") or row.get("duration_s") or 0.0),
                    }
                )
        return items

    if path.is_dir():
        import io
        from datasets import Audio, load_from_disk

        ds = load_from_disk(str(path))
        if "audio" in ds.column_names:
            ds = ds.cast_column("audio", Audio(sampling_rate=16000, decode=False))
        for row in ds:
            audio_val = row["audio"]
            if isinstance(audio_val, dict) and audio_val.get("array") is not None:
                arr = np.asarray(audio_val["array"], dtype=np.float32)
            elif isinstance(audio_val, dict) and audio_val.get("bytes") is not None:
                arr, sr = sf.read(io.BytesIO(audio_val["bytes"]), dtype="float32", always_2d=False)
                arr = np.asarray(arr, dtype=np.float32)
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                if sr != 16000:
                    import librosa
                    arr = librosa.resample(arr, orig_sr=sr, target_sr=16000).astype(np.float32)
            else:
                arr, _sr = _load_audio_16k(Path(audio_val["path"]), target_sr=16000)
            dur = float(row.get("duration_s") or (arr.shape[0] / 16000.0))
            items.append(
                {
                    "utt_id": str(row.get("utt_id") or row.get("id")),
                    "source": str(row.get("source", "unknown")),
                    "reference": str(row.get("raw_text") or row.get("reference") or row.get("norm_text") or ""),
                    "audio_path": None,
                    "audio_array": arr,
                    "duration_s": dur,
                }
            )
        return items

    raise ValueError(
        f"Unsupported --test-dataset {path}. Provide a .jsonl manifest or saved Arrow directory."
    )


def _maybe_wrap_with_lm(processor: Any, lm_path: str | None) -> Any:
    if not lm_path:
        return None
    try:
        from pyctcdecode import build_ctcdecoder
        from transformers import Wav2Vec2ProcessorWithLM
    except ImportError as exc:
        raise ImportError(
            "Beam search decoding with --lm-path requires `pyctcdecode` and `kenlm`. "
            "Install optional Stage 5 deps or omit --lm-path for greedy CTC."
        ) from exc

    vocab = processor.tokenizer.get_vocab()
    sorted_vocab = sorted(vocab.items(), key=lambda kv: kv[1])
    labels = [tok for tok, _idx in sorted_vocab]
    # Replace word delimiter with space and pad token with empty string for pyctcdecode.
    pad_tok = processor.tokenizer.pad_token
    word_delim = getattr(processor.tokenizer, "word_delimiter_token", "|")
    cleaned_labels = [
        "" if tok == pad_tok else (" " if tok == word_delim else tok)
        for tok in labels
    ]
    decoder = build_ctcdecoder(labels=cleaned_labels, kenlm_model_path=str(lm_path))
    return Wav2Vec2ProcessorWithLM(
        feature_extractor=processor.feature_extractor,
        tokenizer=processor.tokenizer,
        decoder=decoder,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decode test utterances with a CTC checkpoint.")
    parser.add_argument("--track-config", required=True, help="Path to track YAML config.")
    parser.add_argument("--checkpoint-dir", required=True, help="Path to model checkpoint dir.")
    parser.add_argument(
        "--test-dataset",
        required=True,
        help="Path to test .jsonl manifest or Arrow dataset directory.",
    )
    parser.add_argument("--output-jsonl", required=True, help="Output JSONL prediction path.")
    parser.add_argument("--tokenizer-dir", default=None, help="Override tokenizer dir.")
    parser.add_argument("--batch-size", type=int, default=8, help="Decoding batch size.")
    parser.add_argument("--lm-path", default=None, help="Optional KenLM binary/ARPA path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with Path(args.track_config).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    workspace = Path(os.environ.get("OROMO_WORKSPACE", "./workspace")).expanduser().resolve()
    tokenizer_dir = (
        Path(args.tokenizer_dir).expanduser().resolve()
        if args.tokenizer_dir
        else Path(args.checkpoint_dir).expanduser().resolve()
    )
    if not (tokenizer_dir / "vocab.json").exists():
        tokenizer_dir = workspace / "processed_arrow" / "tokenizer"

    processor, model, _mode = build_processor_and_model(
        cfg,
        tokenizer_dir,
        checkpoint_dir=args.checkpoint_dir,
    )
    lm_processor = _maybe_wrap_with_lm(processor, args.lm_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    items = _load_test_items(args.test_dataset)
    out_path = Path(args.output_jsonl).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[decode] model={cfg['model_name']} ckpt={args.checkpoint_dir} "
        f"device={device} n={len(items)} lm={'yes' if lm_processor else 'no'}"
    )

    with out_path.open("w", encoding="utf-8") as fh, torch.inference_mode():
        for start in tqdm(range(0, len(items), args.batch_size), desc="Decoding"):
            batch_items = items[start : start + args.batch_size]
            arrays: list[np.ndarray] = []
            durations: list[float] = []
            for item in batch_items:
                if item["audio_array"] is not None:
                    arr = item["audio_array"]
                    dur = item["duration_s"]
                else:
                    arr, dur = _load_audio_16k(item["audio_path"], target_sr=16000)
                arrays.append(arr)
                durations.append(dur)

            inputs = processor.feature_extractor(
                arrays,
                sampling_rate=16000,
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(**inputs).logits

            if lm_processor is not None:
                logits_np = logits.float().cpu().numpy()
                preds = lm_processor.batch_decode(logits_np).text
            else:
                pred_ids = torch.argmax(logits, dim=-1)
                preds = processor.batch_decode(pred_ids)

            for item, dur, pred in zip(batch_items, durations, preds):
                record = {
                    "utt_id": item["utt_id"],
                    "source": item["source"],
                    "reference": item["reference"],
                    "prediction": pred,
                    "audio_duration_s": round(float(dur), 4),
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[decode] Wrote {len(items)} predictions to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
