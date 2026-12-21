"""Download and freeze Sagalee and WAXAL Afaan Oromo test manifests."""

import argparse
import csv
import io
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download
import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

from data.manifest import (
    build_and_validate,
    compute_sha256,
    validate_manifest,
    write_checksums,
)

REPO_ROOT = Path(".")
DEFAULT_AUDIO_DIR = REPO_ROOT / "data" / "audio"
DEFAULT_MANIFEST_DIR = REPO_ROOT / "data" / "manifests"
DEFAULT_SHA_PATH = REPO_ROOT / "results" / "phase_a" / "MANIFESTS.sha256"

DATASET_CONFIGS = {
    "sagalee": {
        "hf_id": "turiabu/Sagalee",
        "test_files": ["data/test-00000-of-00001.parquet"],
        "split": "test",
        "id_field": "utterance_id",
        "text_field": "transcription",
        "dialect_field": "dialect",
        "condition_default": "read_speech",
        "manifest_name": "sagalee_test_manifest.jsonl",
    },
    "waxal": {
        "hf_id": "google/WaxalNLP",
        "test_files": [
            "data/ASR/orm/orm-test-00000.parquet",
            "data/ASR/orm/orm-test-00001.parquet",
        ],
        "split": "test",
        "id_field": "id",
        "text_field": "transcription",
        "dialect_field": None,
        "condition_default": "unknown",
        "manifest_name": "waxal_test_manifest.jsonl",
    },
}


def _export_audio_wav(audio_dict: dict, out_wav: Path, target_sr: int = 16000) -> float:
    """Decode audio bytes/path and write a 16 kHz mono PCM WAV; return duration in seconds."""
    if out_wav.exists() and out_wav.stat().st_size > 44:
        return float(sf.info(str(out_wav)).duration)

    raw_bytes = audio_dict.get("bytes")
    src = io.BytesIO(raw_bytes) if raw_bytes is not None else str(audio_dict["path"])
    data, sr = sf.read(src, dtype="float32", always_2d=True)
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    if sr != target_sr:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr)
    mono = np.ascontiguousarray(mono, dtype=np.float32)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), mono, target_sr, subtype="PCM_16")
    return float(len(mono) / target_sr)


def build_dataset_manifest(name: str, limit: int | None = None) -> Path:
    """Download only the test parquet shards, export WAVs, build, validate, and audit."""
    cfg = DATASET_CONFIGS[name]
    print(f"Downloading {cfg['hf_id']} test parquet files: {cfg['test_files']}...")
    local_parquets = [
        hf_hub_download(repo_id=cfg["hf_id"], filename=rel_path, repo_type="dataset")
        for rel_path in cfg["test_files"]
    ]
    ds = load_dataset("parquet", data_files={"test": local_parquets}, split="test")
    ds = ds.cast_column("audio", Audio(decode=False))

    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    raw_items: list[dict] = []
    audio_subdir = DEFAULT_AUDIO_DIR / name

    for idx, row in enumerate(tqdm(ds, desc=f"Exporting {name}")):
        utt_id = str(row.get(cfg["id_field"]) or f"{name}_{idx:05d}").strip()
        safe_id = utt_id.replace("/", "_")
        out_wav = audio_subdir / f"{safe_id}.wav"

        duration = _export_audio_wav(row["audio"], out_wav)
        dialect_val = row.get(cfg["dialect_field"]) if cfg["dialect_field"] else None

        raw_items.append(
            {
                "id": utt_id,
                "audio_path": out_wav.as_posix(),
                "reference": str(row.get(cfg["text_field"]) or ""),
                "duration_sec": duration,
                "source": name,
                "dialect": dialect_val or "unknown",
                "condition": cfg["condition_default"],
                "speaker_id": str(row.get("speaker_id") or "unknown"),
            }
        )

    out_manifest = DEFAULT_MANIFEST_DIR / cfg["manifest_name"]
    build_and_validate(raw_items, out_manifest, repo_root=REPO_ROOT)
    audit = validate_manifest(out_manifest, repo_root=REPO_ROOT)
    print(f"\n=== Audit Summary ({name}) ===")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return out_manifest


def load_exclusions(exclusions_path: Path) -> list[str]:
    """Load excluded utterance IDs from CSV and fail on empty/duplicate IDs."""
    if not exclusions_path.exists():
        raise FileNotFoundError(f"Exclusions file not found: {exclusions_path}")
    ids: list[str] = []
    with exclusions_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "id" not in reader.fieldnames:
            raise ValueError(f"{exclusions_path}: CSV must contain an 'id' column")
        for row in reader:
            utt_id = (row.get("id") or "").strip()
            if not utt_id:
                raise ValueError(f"{exclusions_path}: empty 'id' in exclusions CSV")
            if utt_id in ids:
                raise ValueError(f"{exclusions_path}: duplicate 'id' {utt_id!r}")
            ids.append(utt_id)
    return ids


def build_v2_manifest(
    v1_manifest: Path,
    out_path: Path,
    exclusions_path: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Create a v2 manifest from v1, applying exclusions and writing a sidecar JSON."""
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing manifest: {out_path}")
    if not v1_manifest.exists():
        raise FileNotFoundError(f"Parent v1 manifest not found: {v1_manifest}")

    excluded_ids: list[str] = load_exclusions(exclusions_path) if exclusions_path else []
    excluded_set = set(excluded_ids)

    v1_records = [
        json.loads(line)
        for line in v1_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    source_ids = {str(r["id"]) for r in v1_records}
    unknown = sorted(excluded_set - source_ids)
    if unknown:
        raise ValueError(
            f"Excluded ID(s) not found in {v1_manifest}: {unknown}"
        )

    kept_records = [r for r in v1_records if str(r["id"]) not in excluded_set]
    n_excluded = len(v1_records) - len(kept_records)
    if n_excluded != len(excluded_ids):
        raise ValueError(
            f"Excluded count mismatch: removed {n_excluded}, expected {len(excluded_ids)}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_lines = [json.dumps(r, ensure_ascii=False) for r in kept_records]
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    new_sha = compute_sha256(out_path)
    total_hours = round(sum(float(r.get("duration_sec", 0.0)) for r in kept_records) / 3600.0, 4)
    sidecar = {
        "manifest_version": "v2",
        "parent_manifest": v1_manifest.as_posix(),
        "parent_manifest_sha256": compute_sha256(v1_manifest),
        "exclusions_file": exclusions_path.as_posix() if exclusions_path else None,
        "exclusions_file_sha256": compute_sha256(exclusions_path) if exclusions_path else None,
        "n_excluded": n_excluded,
        "n_utterances": len(kept_records),
        "total_hours": total_hours,
        "sha256": new_sha,
    }
    sidecar_path = out_path.with_suffix(".meta.json")
    sidecar_path.write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(kept_records)} utterances ({total_hours:.4f}h) to {out_path}")
    print(f"Sidecar: {sidecar_path}")
    print(f"SHA-256 ({out_path.name}): {new_sha}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build and validate frozen Phase A test manifests."
    )
    parser.add_argument(
        "--dataset",
        choices=["sagalee", "waxal", "all"],
        default="all",
        help="Which test set to download and freeze.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional utterance limit for testing.",
    )
    parser.add_argument(
        "--exclusions",
        type=Path,
        default=None,
        help="Optional CSV of utterance IDs to exclude when building v2 manifest.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output manifest path (for v2 builds; fails if file already exists).",
    )
    args = parser.parse_args()

    if args.out is not None:
        if args.dataset == "all":
            parser.error("--out requires a single --dataset (sagalee or waxal)")
        v1_path = DEFAULT_MANIFEST_DIR / DATASET_CONFIGS[args.dataset]["manifest_name"]
        build_v2_manifest(v1_path, args.out, exclusions_path=args.exclusions)
        return

    targets = ["sagalee", "waxal"] if args.dataset == "all" else [args.dataset]
    manifests = [build_dataset_manifest(name, limit=args.limit) for name in targets]
    write_checksums(manifests, DEFAULT_SHA_PATH)
    print(f"\nSaved manifest checksums to {DEFAULT_SHA_PATH}")


if __name__ == "__main__":
    main()
