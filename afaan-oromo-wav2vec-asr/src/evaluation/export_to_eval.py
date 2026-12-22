"""Validate prediction JSONL files, filter exclusions, and summarize vs baselines.

Does NOT re-implement the December 2026 baseline scorer; for final headline
publication scores, feed the exported predictions into ``asr_eval/src/eval/eval.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import jiwer

REPO_ROOT = Path(__file__).resolve().parents[2]
EXCLUDED_DEFAULT = REPO_ROOT / "manifests" / "excluded_test_clips.json"

# Existing December 2026 v2 baseline scores (Headline normalizer, lower is better).
BASELINES = [
    {"model": "Ethio-ASR (w2v-BERT 2.0, CTC)", "waxal_wer": 24.20, "sagalee_wer": 30.92, "notes": "Best clean baseline on Sagalee; trained on WAXAL"},
    {"model": "Sunbird Whisper-51 (Whisper large-v3)", "waxal_wer": 20.64, "sagalee_wer": 34.78, "notes": "Possible WAXAL test overlap caveat"},
    {"model": "MMS-1B-all (wav2vec 2.0, CTC)", "waxal_wer": 31.87, "sagalee_wer": 39.31, "notes": "Multilingual adapter baseline"},
    {"model": "BuzzASR/oromo (Whisper large-v3)", "waxal_wer": 49.89, "sagalee_wer": 56.19, "notes": "Highest error rates"},
]


def _load_excluded(path: Path) -> set[str]:
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return {str(v).strip() for vals in data.values() for v in vals if str(v).strip()}
    if isinstance(data, list):
        return {str(v).strip() for v in data if str(v).strip()}
    return set()


def _load_manifest_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ids.add(str(row.get("id") or row.get("utt_id")).strip())
    return ids


def _score_jsonl(
    pred_path: Path,
    excluded_ids: set[str],
    expected_ids: set[str] | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with pred_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            utt_id = str(row["utt_id"]).strip()
            if utt_id in excluded_ids:
                continue
            seen_ids.add(utt_id)
            rows.append(row)

    missing = sorted(expected_ids - seen_ids) if expected_ids is not None else []
    if missing:
        raise ValueError(
            f"{pred_path}: missing {len(missing)} expected utterance IDs (first 5: {missing[:5]})"
        )

    refs = [str(r.get("reference", "")).lower().strip() for r in rows]
    preds = [str(r.get("prediction", "")).lower().strip() for r in rows]
    pairs = [(r, p) for r, p in zip(refs, preds) if r]
    wer = float(jiwer.wer([r for r, _ in pairs], [p for _, p in pairs]) * 100.0) if pairs else 0.0
    cer = float(jiwer.cer([r for r, _ in pairs], [p for _, p in pairs]) * 100.0) if pairs else 0.0
    return {
        "n_utterances": len(rows),
        "wer_pct": round(wer, 2),
        "cer_pct": round(cer, 2),
        "path": str(pred_path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate CTC prediction JSONLs and write comparison summary."
    )
    parser.add_argument("--track-a-waxal", default=None, help="Track A WAXAL predictions JSONL.")
    parser.add_argument("--track-a-sagalee", default=None, help="Track A Sagalee predictions JSONL.")
    parser.add_argument("--track-b-waxal", default=None, help="Track B WAXAL predictions JSONL.")
    parser.add_argument("--track-b-sagalee", default=None, help="Track B Sagalee predictions JSONL.")
    parser.add_argument("--waxal-manifest", default=None, help="Optional WAXAL manifest to check IDs.")
    parser.add_argument("--sagalee-manifest", default=None, help="Optional Sagalee manifest to check IDs.")
    parser.add_argument(
        "--excluded-json",
        default=str(EXCLUDED_DEFAULT),
        help="Path to excluded_test_clips.json.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for CSV/JSON summary.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    excluded_ids = _load_excluded(Path(args.excluded_json))
    waxal_expected = (
        _load_manifest_ids(Path(args.waxal_manifest)) - excluded_ids
        if args.waxal_manifest
        else None
    )
    sagalee_expected = (
        _load_manifest_ids(Path(args.sagalee_manifest)) - excluded_ids
        if args.sagalee_manifest
        else None
    )

    summary_rows: list[dict[str, Any]] = [dict(b) for b in BASELINES]

    for label, waxal_p, sagalee_p in [
        ("Track A: MMS-1B (CTC)", args.track_a_waxal, args.track_a_sagalee),
        ("Track B: w2v-BERT 2.0 (CTC)", args.track_b_waxal, args.track_b_sagalee),
    ]:
        if not waxal_p and not sagalee_p:
            continue
        row: dict[str, Any] = {"model": label, "notes": "Fine-tuned on WAXAL + Sagalee (quick preview; run asr_eval for official headline)"}
        if waxal_p:
            w = _score_jsonl(Path(waxal_p), excluded_ids, waxal_expected)
            row["waxal_wer"] = w["wer_pct"]
            row["waxal_cer"] = w["cer_pct"]
        if sagalee_p:
            s = _score_jsonl(Path(sagalee_p), excluded_ids, sagalee_expected)
            row["sagalee_wer"] = s["wer_pct"]
            row["sagalee_cer"] = s["cer_pct"]
        summary_rows.append(row)

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "comparison_summary.json"
    csv_path = out_dir / "comparison_summary.csv"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary_rows, fh, indent=2)
        fh.write("\n")

    fieldnames = ["model", "waxal_wer", "waxal_cer", "sagalee_wer", "sagalee_cer", "notes"]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    print(f"[export] Wrote {json_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
