"""Populate split-hygiene manifests from asr_eval v2 test manifests/exclusions."""
import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "asr_eval"
OUT_DIR = REPO_ROOT / "afaan-oromo-wav2vec-asr" / "manifests"


def main() -> None:
    locked: list[str] = []
    for name in ("waxal", "sagalee"):
        path = EVAL_DIR / f"data/manifests/{name}_test_manifest_v2.jsonl"
        ids = [
            str(json.loads(line)["id"]).strip()
            for line in path.open(encoding="utf-8")
            if line.strip()
        ]
        print(f"{name}: {len(ids)} test IDs")
        locked.extend(ids)

    locked = sorted(set(locked))
    print(f"total locked test IDs: {len(locked)}")
    with (OUT_DIR / "locked_test_ids.txt").open("w", encoding="utf-8") as fh:
        fh.write("# Locked test set clip IDs (one per line).\n")
        fh.write("# Source: asr_eval/data/manifests/*_test_manifest_v2.jsonl\n")
        fh.write(f"# Total: {len(locked)} IDs (WAXAL 3773 + Sagalee 1177).\n")
        for utt_id in locked:
            fh.write(utt_id + "\n")

    excluded: dict[str, list[str]] = {}
    for name in ("waxal", "sagalee"):
        path = EVAL_DIR / f"data/exclusions/{name}_test_exclusions.csv"
        with path.open(encoding="utf-8", newline="") as fh:
            excluded[name] = sorted(
                {row["id"].strip() for row in csv.DictReader(fh) if row.get("id", "").strip()}
            )
        print(f"{name}: {len(excluded[name])} excluded clips")
    with (OUT_DIR / "excluded_test_clips.json").open("w", encoding="utf-8") as fh:
        json.dump(excluded, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
