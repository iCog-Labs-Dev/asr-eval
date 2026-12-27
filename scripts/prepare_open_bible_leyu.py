#!/usr/bin/env python3
"""Freeze the Open Bible Oromo test split and the Leyu Oromo exploratory set."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pyarrow.parquet as pq
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval.normalizer import normalize_oromo

SOURCES = {
    "open_bible": {
        "repo": "AfriSpeech/open-bible-speech-african",
        "revision": "11c4c85fe67dfd9b4ba2942b1fc53b97f99c0e1e",
        "split": "test",
        "files": ["Oromo/test-00000-of-00002.parquet", "Oromo/test-00001-of-00002.parquet"],
        "expected_rows": 1521,
        "expected_speakers": 2,
    },
    "leyu": {
        "repo": "LeyuCompetition/benji-ethiopian-languages-speech-dataset",
        "revision": "2ad2b09430edff446156fd5ad227251a632c6a16",
        "split": "train, Oromo only",
        "files": ["data/train-om.parquet"],
        "expected_rows": 386,
        "expected_speakers": 3,
    },
}


def write_jsonl(path, records):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )


def prepare(root, name):
    config = SOURCES[name]
    source = root / "source" / name
    paths = [source / file for file in config["files"]]
    audio_dir = root / "audio" / name
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifests" / f"{name}.jsonl"
    metadata_path = manifest.with_suffix(".meta.json")
    if manifest.exists() or metadata_path.exists():
        raise ValueError(f"Manifest already exists for {name}; use a new root to regenerate it")

    records, exclusions = [], []
    byte_hashes = set()
    duplicate_audio_rows = 0
    published_duration_diffs = []
    row_count = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
            for row in batch.to_pylist():
                row_count += 1
                clip_id = f"{name}_{row_count:05d}"
                if name == "leyu" and row.get("language") not in ("om", None):
                    raise ValueError(f"{clip_id} is not labeled as Oromo")
                reference = row["text"]
                speaker = row.get("speaker_id")
                if not speaker:
                    raise ValueError(f"{clip_id} has no speaker or recording ID")
                if not normalize_oromo(reference):
                    exclusions.append({"id": clip_id, "reason": "empty normalized reference"})
                    continue

                payload = row["audio"]["bytes"]
                if payload is None:
                    raise ValueError(f"{clip_id} has no embedded audio in the pinned shard")
                wav = audio_dir / f"{clip_id}.wav"
                command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", "pipe:0",
                           "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)]
                if name == "leyu":
                    # Some M4A files place their index after the media payload.
                    with tempfile.NamedTemporaryFile(suffix=".m4a") as original:
                        original.write(payload)
                        original.flush()
                        command[6] = original.name
                        subprocess.run(command, check=True)
                else:
                    subprocess.run(command, input=payload, check=True)
                info = sf.info(wav)
                if info.samplerate != 16000 or info.channels != 1 or info.frames == 0:
                    raise ValueError(f"{clip_id} did not decode to nonempty 16 kHz mono")
                duration = round(info.duration, 4)
                if duration < 0.5:
                    exclusions.append({"id": clip_id, "reason": "audio shorter than 0.5 seconds"})
                    continue
                wav_hash = hashlib.sha256(wav.read_bytes()).hexdigest()
                duplicate_audio_rows += wav_hash in byte_hashes
                byte_hashes.add(wav_hash)
                if row.get("duration_seconds") is not None:
                    published_duration_diffs.append(abs(duration - float(row["duration_seconds"])))
                record = {
                    "id": clip_id,
                    "audio_path": str(wav),
                    "reference": reference,
                    "duration_sec": duration,
                    "sample_rate": 16000,
                    "speaker_id": str(speaker),
                    "source": name,
                    "condition": "verse_reading" if name == "open_bible" else "prompted_reading",
                }
                for field in ("book", "chapter", "verse", "dialect"):
                    if row.get(field) is not None:
                        record[field] = row[field]
                records.append(record)

    speakers = Counter(row["speaker_id"] for row in records)
    if row_count != config["expected_rows"] or len(speakers) != config["expected_speakers"]:
        raise ValueError(f"Unexpected coverage for {name}: {row_count} rows and {len(speakers)} speakers")
    smoke_records = []
    for speaker in sorted(speakers):
        clips = sorted((r for r in records if r["speaker_id"] == speaker), key=lambda r: r["duration_sec"])
        smoke_records.extend([clips[0], clips[-1]])

    manifest.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(manifest, records)
    smoke = manifest.with_name(f"{name}.smoke.jsonl")
    write_jsonl(smoke, smoke_records)
    metadata = {
        **config,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "smoke_sha256": hashlib.sha256(smoke.read_bytes()).hexdigest(),
        "rows": len(records),
        "hours": round(sum(row["duration_sec"] for row in records) / 3600, 4),
        "speaker_rows": dict(sorted(speakers.items())),
        "max_duration_sec": max(row["duration_sec"] for row in records),
        "clips_over_30s": sum(row["duration_sec"] > 30 for row in records),
        "max_published_duration_delta_sec": round(max(published_duration_diffs), 4) if published_duration_diffs else None,
        "duplicate_decoded_wav_rows": duplicate_audio_rows,
        "exclusions": exclusions,
        "smoke_rows": len(smoke_records),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", choices=SOURCES, required=True)
    args = parser.parse_args()
    prepare(args.root.resolve(), args.dataset)
