#!/usr/bin/env python3
"""Run one added Oromo ASR checkpoint on explicit benchmark manifests."""

import argparse
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.eval import evaluate
from models.base import BaseASRAdapter
from run_baseline import run_inference

CHECKPOINTS = {
    "hnde-whisper-small": (
        "HNDE/afaan-oromo-whisper-small",
        "167b2967ada4a094144d09bf474c5644e5ed17fc",
    ),
    "hohe-oromo": (
        "snapwre/hohe-asr-afaan-oromo",
        "76d49799fb2ee6e42c1334d9396da8be486574c9",
    ),
    "addis-scribe-oromo": (
        "addisai/addis-scribe-oromo-streaming",
        "75d604dfd2cd4e9b03665e017a9126112881cd4d",
    ),
}


class HNDEWhisperAdapter(BaseASRAdapter):
    def __init__(self, checkpoint: str, device: str):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

        processor = WhisperProcessor.from_pretrained(checkpoint)
        model = WhisperForConditionalGeneration.from_pretrained(
            checkpoint,
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        )
        self.pipeline = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            device=device,
        )

    def transcribe(self, batch_audio):
        decoded = self.pipeline(
            batch_audio,
            chunk_length_s=30,
            batch_size=len(batch_audio),
            generate_kwargs={"num_beams": 1, "do_sample": False},
        )
        return [item["text"].strip() for item in decoded]


class HoheAdapter(BaseASRAdapter):
    def __init__(self, checkpoint: str, device: str):
        from models.ethio_asr import EthioASRAdapter

        self.adapter = EthioASRAdapter(model_id=checkpoint, device=device)

    def transcribe(self, batch_audio):
        return [text.removeprefix("[ORM]").strip() for text in self.adapter.transcribe(batch_audio)]


class AddisScribeAdapter(BaseASRAdapter):
    def __init__(self, checkpoint: str, device: str):
        import torch
        from nemo.collections.asr.models import ASRModel

        self.model = ASRModel.restore_from(checkpoint, map_location=torch.device(device))
        self.model.eval()

    def transcribe(self, batch_audio):
        decoded = self.model.transcribe(
            audio=batch_audio,
            batch_size=len(batch_audio),
            target_lang="om-ET",
            verbose=False,
        )
        return [(item if isinstance(item, str) else item.text).strip() for item in decoded]


def build_checkpoint(model: str, device: str) -> BaseASRAdapter:
    from huggingface_hub import hf_hub_download, snapshot_download

    repo, revision = CHECKPOINTS[model]
    print(f"Loading {repo} at {revision} on {device}", flush=True)
    if model == "addis-scribe-oromo":
        checkpoint = hf_hub_download(repo, "addis-scribe-oromo-streaming.nemo", revision=revision)
        return AddisScribeAdapter(checkpoint, device)
    checkpoint = snapshot_download(
        repo,
        revision=revision,
        allow_patterns=[
            "*.safetensors",
            "*config.json",
            "*token*.json",
            "vocab.json",
            "merges.txt",
            "normalizer.json",
        ],
        ignore_patterns=["lm/*", "eval/*"],
    )
    adapter = HNDEWhisperAdapter if model == "hnde-whisper-small" else HoheAdapter
    return adapter(checkpoint, device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=CHECKPOINTS, required=True)
    parser.add_argument("--manifest", action="append", nargs=2, metavar=("NAME", "PATH"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    names = [name for name, _ in args.manifest]
    if len(set(names)) != len(names) or any(
        not name or Path(name).name != name or name in {".", ".."} for name in names
    ):
        parser.error("manifest names must be unique directory names")

    adapter = build_checkpoint(args.model, args.device)
    failed = False
    for dataset, manifest_path in args.manifest:
        manifest = Path(manifest_path)
        out = args.out / dataset / args.model
        predictions = out / "predictions.jsonl"
        print(f"Evaluating {args.model} on {dataset}", flush=True)
        try:
            if args.smoke:
                out.mkdir(parents=True, exist_ok=True)
                lines = manifest.read_text(encoding="utf-8").splitlines()[:4]
                manifest = out / "smoke_manifest.jsonl"
                manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
            run_inference(adapter, manifest, predictions, args.batch_size)
            evaluate(predictions, out, manifest_path=manifest)
            if not args.smoke:
                evaluate(
                    predictions,
                    out / "norm_hudhaa_blind",
                    normalizer_name="hudhaa_blind",
                    manifest_path=manifest,
                )
        except Exception:
            traceback.print_exc()
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
