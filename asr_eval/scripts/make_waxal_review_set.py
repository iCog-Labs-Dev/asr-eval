"""
Create one self-contained review folder per suspected WAXAL sample.

Run from anywhere:
    python scripts/make_waxal_review_set.py

The script only READS the original manifest/audio and COPIES audio files.
It does not modify the originals.
"""

import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/waxal_test_manifest.jsonl"
AUDIO_ROOT = ROOT / "data/audio/waxal"
OUTPUT = ROOT / "review_sets/waxal_17_review"

SUSPECT_IDS = [
    "CXYqHB02XRKGE76rdp2B",
    "GTYe2RqGbx8DeciQrjpo",
    "Uovq1NSuRGJt1kdbAD4u",
    "Fi0tORo88i2KNaoIdmvK",
    "trgF9Eoq4NHMKe81mkDW",
    "PU7MuLHtlppHTDNYnHrZ",
    "HAX1MgJPHD471gpCqU64",
    "3mkvhccRvQZejiCS3QQE",
    "Pw1ybzZ5lA51qTegIo7K",
    "pGBRKF9XE4FVzhzjGnkp",
    "eeV7FsyE7JcTTvZ6Tnav",
    "RcAxbzENk1Q3HsFFk8jA",
    "ypsv5JUNw5CB7Uc20no3",
    "iakFbkevMUioEsDZerPE",
    "mBmA5ECSkKzOm9q3oYT9",
    "dY16mMhzmpG3V2uSGi1u",
    "HrdtLLVguihPezQRSA9T",
]

ID_KEYS = ("id", "utt_id", "utterance_id", "sample_id", "key")
AUDIO_KEYS = ("audio_path", "audio", "path", "wav", "file", "file_path")
TEXT_KEYS = ("reference", "text", "transcript", "transcription", "sentence", "raw_text")


def first_string(row, keys):
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def get_audio_value(row):
    value = first_string(row, AUDIO_KEYS)
    if value:
        return value

    audio_obj = row.get("audio")
    if isinstance(audio_obj, dict):
        return first_string(audio_obj, ("path", "file", "audio_path"))

    return None


def resolve_audio_path(value):
    path = Path(value)
    if path.is_absolute():
        return path

    # Try path relative to the project root, then the WAXAL audio directory.
    candidates = (ROOT / path, AUDIO_ROOT / path, AUDIO_ROOT / path.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return candidates[0]


def main():
    if not MANIFEST.is_file():
        raise SystemExit(f"Manifest not found: {MANIFEST}")

    # Read manifest into an ID -> record lookup.
    records = {}
    with MANIFEST.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON on line {line_no}: {exc}")

            sample_id = first_string(row, ID_KEYS)
            if sample_id:
                records[sample_id] = row

    OUTPUT.mkdir(parents=True, exist_ok=True)

    created = []
    problems = []

    for sample_id in SUSPECT_IDS:
        row = records.get(sample_id)
        if row is None:
            problems.append(f"{sample_id}: ID not found in manifest")
            continue

        audio_value = get_audio_value(row)
        if not audio_value:
            problems.append(
                f"{sample_id}: no audio path found; manifest fields: {list(row.keys())}"
            )
            continue

        source_audio = resolve_audio_path(audio_value)
        if not source_audio.is_file():
            problems.append(f"{sample_id}: audio file not found: {source_audio}")
            continue

        reference = first_string(row, TEXT_KEYS)
        if reference is None:
            problems.append(
                f"{sample_id}: no reference text found; manifest fields: {list(row.keys())}"
            )
            continue

        # One directory per sample. Copy audio; write a separate reference file.
        sample_dir = OUTPUT / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        audio_destination = sample_dir / f"audio{source_audio.suffix or '.wav'}"
        shutil.copy2(source_audio, audio_destination)

        (sample_dir / "reference.txt").write_text(
            reference + "\n", encoding="utf-8"
        )

        # Keep provenance and a place to record the human decision.
        metadata = {
            "id": sample_id,
            "original_audio_path": str(source_audio),
            "original_manifest": str(MANIFEST),
            "verdict": "",
            "notes": "",
        }
        (sample_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        created.append({
            "id": sample_id,
            "folder": str(sample_dir.relative_to(ROOT)),
            "audio": str(audio_destination.relative_to(ROOT)),
            "reference_file": str((sample_dir / "reference.txt").relative_to(ROOT)),
            "reference": reference,
        })

    # An overview index is convenient, but each sample is independently reviewable.
    index_path = OUTPUT / "INDEX.csv"
    with index_path.open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["id", "folder", "audio", "reference_file", "reference", "my_verdict", "my_notes"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in created:
            writer.writerow({**item, "my_verdict": "", "my_notes": ""})

    print(f"\nReview folders created: {len(created)} / {len(SUSPECT_IDS)}")
    print(f"Location: {OUTPUT}")
    print("\nEach sample folder contains:")
    print("  audio.wav       - copied audio")
    print("  reference.txt   - original reference text")
    print("  metadata.json   - source path and fields for your verdict/notes")
    print(f"\nOverview: {index_path}")

    if problems:
        print("\nItems needing attention:")
        for problem in problems:
            print(f"  - {problem}")

    print("\nOriginal manifest and original audio files were not modified.")


if __name__ == "__main__":
    main()

