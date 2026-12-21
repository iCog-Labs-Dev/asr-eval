"""Unified zero-shot ASR baseline runner for Phase A."""

import argparse
import json
from pathlib import Path
import sys

import torch
from tqdm import tqdm  # pyrefly: ignore[missing-import]

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.audio import load_audio
from models import MODEL_REGISTRY, build_adapter
from models.base import BaseASRAdapter


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def load_completed_ids(out_path: Path) -> set[str]:
    """Load already-transcribed utterance IDs; skip an unparseable final line."""
    if not out_path.exists():
        return set()
    completed: set[str] = set()
    lines = out_path.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError:
            if idx == len(lines) - 1:
                continue
            raise
        if "id" in rec:
            completed.add(str(rec["id"]))
    return completed


def run_inference(
    adapter: BaseASRAdapter,
    manifest_path: Path,
    out_path: Path,
    batch_size: int = 8,
    limit: int | None = None,
) -> int:
    """Run batched inference over manifest records with append-only resume support."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        records = records[:limit]

    completed_ids = load_completed_ids(out_path)
    pending = [r for r in records if str(r["id"]) not in completed_ids]

    if not pending:
        print(f"All {len(records)} utterances already completed in {out_path}")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with out_path.open("a", encoding="utf-8") as out_fh:
        for start in tqdm(
            range(0, len(pending), batch_size),
            desc=f"Transcribing ({out_path.parent.name})",
        ):
            batch_recs = pending[start : start + batch_size]
            batch_audio = [load_audio(r["audio_path"], target_sr=16000) for r in batch_recs]
            outputs = adapter.transcribe_with_metadata(batch_audio)

            for rec, pred in zip(batch_recs, outputs):
                out_record = {
                    "id": rec["id"],
                    "audio_path": rec["audio_path"],
                    "reference": rec["reference"],
                    "hypothesis": pred["hypothesis"],
                    "dialect": rec.get("dialect") or "unknown",
                    "condition": rec.get("condition") or "unknown",
                    "duration_sec": rec.get("duration_sec", 0.0),
                    "source": rec.get("source", "unknown"),
                }
                for extra_k, extra_v in pred.items():
                    if extra_k != "hypothesis":
                        out_record[extra_k] = extra_v

                out_fh.write(json.dumps(out_record, ensure_ascii=False) + "\n")
                written += 1

            out_fh.flush()

    print(f"Wrote {written} predictions to {out_path} (resumed from {len(completed_ids)} existing)")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-shot ASR baseline inference.")
    parser.add_argument(
        "--model",
        required=True,
        choices=sorted(MODEL_REGISTRY),
        help="Baseline model alias or Hugging Face model ID.",
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Input test manifest JSONL")
    parser.add_argument("--out", type=Path, required=True, help="Output predictions JSONL")
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N utterances")
    parser.add_argument("--device", default="auto", help="Torch device (auto, cpu, cuda, cuda:0)")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Loading model {args.model} on device={device}...")
    adapter = build_adapter(args.model, device=device)
    run_inference(
        adapter=adapter,
        manifest_path=args.manifest,
        out_path=args.out,
        batch_size=args.batch_size,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
