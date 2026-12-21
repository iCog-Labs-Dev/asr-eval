"""Evaluation harness for Afaan Oromo ASR predictions."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jiwer

from eval.normalizer import NORMALIZER_VERSION, NORMALIZERS, removed_chars

REQUIRED_KEYS = {"id", "reference", "hypothesis"}
SLICE_KEYS = ("dialect", "condition", "speaker_id")


def load_and_validate_predictions(pred_path: Path) -> list[dict]:
    """Load a predictions JSONL file and fail loudly on schema violations."""
    if not pred_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {pred_path}")

    records: list[dict] = []
    seen_ids: set[str] = set()

    with pred_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{pred_path}:{line_no}: invalid JSON: {exc}") from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"{pred_path}:{line_no}: expected JSON object, got {type(record).__name__}"
                )

            missing = REQUIRED_KEYS - record.keys()
            if missing:
                raise ValueError(
                    f"{pred_path}:{line_no}: missing required keys {sorted(missing)}"
                )

            for key in REQUIRED_KEYS:
                if not isinstance(record[key], str):
                    raise ValueError(
                        f"{pred_path}:{line_no}: '{key}' must be a string, "
                        f"got {type(record[key]).__name__}"
                    )

            utt_id = record["id"].strip()
            if not utt_id:
                raise ValueError(f"{pred_path}:{line_no}: 'id' must be non-empty")
            if utt_id in seen_ids:
                raise ValueError(f"{pred_path}:{line_no}: duplicate utterance id '{utt_id}'")
            seen_ids.add(utt_id)
            record["id"] = utt_id

            duration = record.get("duration_sec", 0.0)
            if duration is None:
                duration = 0.0
            elif (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or not math.isfinite(duration)
                or duration < 0
            ):
                raise ValueError(
                    f"{pred_path}:{line_no}: 'duration_sec' must be a finite non-negative number, "
                    f"got {duration!r}"
                )

            records.append(record)

    return records


def compute_metrics(
    refs: list[str], hyps: list[str], durations_sec: list[float]
) -> dict[str, int | float]:
    """Compute corpus-level WER, CER, and S/D/I rates using jiwer."""
    if not refs:
        raise ValueError("Cannot compute metrics over zero utterances")

    word_out = jiwer.process_words(refs, hyps)
    char_out = jiwer.process_characters(refs, hyps)
    total_ref_words = word_out.hits + word_out.substitutions + word_out.deletions
    denom = max(total_ref_words, 1)

    return {
        "n_utterances": len(refs),
        "total_hours": round(sum(durations_sec) / 3600.0, 4),
        "wer": round(word_out.wer * 100.0, 2),
        "cer": round(char_out.cer * 100.0, 2),
        "sub_rate": round((word_out.substitutions / denom) * 100.0, 2),
        "del_rate": round((word_out.deletions / denom) * 100.0, 2),
        "ins_rate": round((word_out.insertions / denom) * 100.0, 2),
    }


def _slice_value(record: dict, key: str) -> str:
    val = record.get(key)
    if isinstance(val, str) and val.strip():
        return val.strip()
    return "unknown"


def _format_slice_table(title: str, groups: dict[str, dict]) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| Slice | n | Hours | WER (%) | CER (%) | Sub (%) | Del (%) | Ins (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in sorted(groups):
        m = groups[name]
        lines.append(
            f"| `{name}` | {m['n_utterances']} | {m['total_hours']:.4f} | "
            f"{m['wer']:.2f} | {m['cer']:.2f} | {m['sub_rate']:.2f} | "
            f"{m['del_rate']:.2f} | {m['ins_rate']:.2f} |"
        )
    lines.append("")
    return lines


def render_markdown_report(report: dict, pred_path: Path) -> str:
    """Render a human-readable evaluation report in Markdown."""
    overall = report["overall"]
    lines = [
        f"# ASR Evaluation Report: `{pred_path.name}`",
        "",
        f"- **Normalizer:** `{report['normalizer']}` (version `{report['normalizer_version']}`, `keep_digits={report['keep_digits']}`)",
        f"- **Scored Utterances:** {overall['n_utterances']} (skipped empty refs: {report['n_skipped_empty_ref']})",
        f"- **Total Audio Hours:** {overall['total_hours']:.4f} h"
        + (
            f" *(warning: {report['n_missing_duration']} utterance(s) had missing/zero duration)*"
            if report.get("n_missing_duration", 0) > 0
            else ""
        ),
        f"- **Hypothesis Removed Char Rate:** {report['hyp_removed_char_rate']:.2f}%",
    ]

    if report["top_removed_hyp_chars"]:
        top_chars = ", ".join(
            f"`{repr(ch)[1:-1]}` ({cnt})"
            for ch, cnt in report["top_removed_hyp_chars"].items()
        )
        lines.append(f"- **Top Removed Hypothesis Chars:** {top_chars}")

    lines.extend(
        [
            "",
            "## Overall Metrics",
            "",
            "| n | Hours | WER (%) | CER (%) | Sub (%) | Del (%) | Ins (%) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| {overall['n_utterances']} | {overall['total_hours']:.4f} | "
                f"{overall['wer']:.2f} | {overall['cer']:.2f} | "
                f"{overall['sub_rate']:.2f} | {overall['del_rate']:.2f} | {overall['ins_rate']:.2f} |"
            ),
            "",
        ]
    )

    for key, label in (
        ("dialect", "By Dialect"),
        ("condition", "By Condition"),
        ("speaker_id", "By Speaker"),
    ):
        if report["slices"].get(key):
            lines.extend(_format_slice_table(label, report["slices"][key]))

    lines.extend(["## Top-15 Worst Utterances", ""])
    for idx, item in enumerate(report["top_15_worst"], start=1):
        lines.extend(
            [
                (
                    f"### {idx}. `{item['id']}` — Errors: {item['word_errors']}w | "
                    f"WER: {item['wer']:.2f}% | CER: {item['cer']:.2f}% "
                    f"(`{item['dialect']}` / `{item['condition']}`)"
                ),
                f"- **Ref (raw):** `{item['ref_raw']}`",
                f"- **Hyp (raw):** `{item['hyp_raw']}`",
                f"- **Ref (norm):** `{item['ref_norm']}`",
                f"- **Hyp (norm):** `{item['hyp_norm']}`",
                "",
            ]
        )

    return "\n".join(lines)


def _load_manifest_index(manifest_path: Path) -> tuple[dict[str, dict], str]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    h = hashlib.sha256()
    index: dict[str, dict] = {}
    with manifest_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        rec = json.loads(stripped)
        index[str(rec["id"]).strip()] = rec
    return index, h.hexdigest()


def evaluate(
    pred_path: Path,
    out_dir: Path,
    keep_digits: bool = True,
    normalizer_name: str = "headline",
    manifest_path: Path | None = None,
) -> dict:
    """Evaluate a predictions JSONL file and write metrics.json and report.md."""
    if normalizer_name not in NORMALIZERS:
        raise ValueError(
            f"Unknown normalizer {normalizer_name!r}; choose from {sorted(NORMALIZERS)}"
        )
    norm_fn = NORMALIZERS[normalizer_name]
    records = load_and_validate_predictions(pred_path)

    manifest_sha256: str | None = None
    ignored_extra_preds = 0
    if manifest_path is not None:
        manifest_index, manifest_sha256 = _load_manifest_index(manifest_path)
        pred_ids = {rec["id"] for rec in records}
        missing_preds = sorted(set(manifest_index) - pred_ids)
        if missing_preds:
            raise ValueError(
                f"{pred_path}: missing predictions for {len(missing_preds)} manifest ID(s), "
                f"e.g. {missing_preds[:5]}"
            )
        filtered: list[dict] = []
        for rec in records:
            m_rec = manifest_index.get(rec["id"])
            if m_rec is None:
                ignored_extra_preds += 1
                continue
            if "speaker_id" not in rec and "speaker_id" in m_rec:
                rec["speaker_id"] = m_rec["speaker_id"]
            filtered.append(rec)
        records = filtered

    refs: list[str] = []
    hyps: list[str] = []
    durations: list[float] = []
    per_utt: list[dict] = []
    slices: dict[str, dict[str, dict[str, list]]] = {
        key: defaultdict(lambda: {"refs": [], "hyps": [], "durations": []})
        for key in SLICE_KEYS
    }

    skipped_empty_ref = 0
    missing_duration = 0
    total_hyp_chars = 0
    removed_hyp_counter: Counter[str] = Counter()

    for rec in records:
        raw_ref = rec["reference"]
        raw_hyp = rec["hypothesis"]
        ref_n = norm_fn(raw_ref, keep_digits)
        if not ref_n:
            skipped_empty_ref += 1
            continue

        hyp_n = norm_fn(raw_hyp, keep_digits)
        raw_dur = rec.get("duration_sec")
        dur = float(raw_dur) if raw_dur is not None else 0.0
        if raw_dur is None or dur == 0.0:
            missing_duration += 1
        dialect = _slice_value(rec, "dialect")
        condition = _slice_value(rec, "condition")
        speaker_id = _slice_value(rec, "speaker_id")

        refs.append(ref_n)
        hyps.append(hyp_n)
        durations.append(dur)

        total_hyp_chars += len(raw_hyp)
        removed_hyp_counter.update(removed_chars(raw_hyp, keep_digits=keep_digits))

        utt_words = jiwer.process_words(ref_n, hyp_n)
        utt_wer = utt_words.wer
        utt_word_errors = (
            utt_words.substitutions + utt_words.deletions + utt_words.insertions
        )
        utt_cer = jiwer.cer(ref_n, hyp_n)
        per_utt.append(
            {
                "id": rec["id"],
                "dialect": dialect,
                "condition": condition,
                "duration_sec": round(dur, 3),
                "word_errors": utt_word_errors,
                "wer": round(utt_wer * 100.0, 2),
                "cer": round(utt_cer * 100.0, 2),
                "ref_raw": raw_ref,
                "hyp_raw": raw_hyp,
                "ref_norm": ref_n,
                "hyp_norm": hyp_n,
            }
        )

        for key, val in (
            ("dialect", dialect),
            ("condition", condition),
            ("speaker_id", speaker_id),
        ):
            slices[key][val]["refs"].append(ref_n)
            slices[key][val]["hyps"].append(hyp_n)
            slices[key][val]["durations"].append(dur)

    if not refs:
        raise ValueError(f"No scorable utterances (non-empty references) in {pred_path}")

    total_removed = sum(removed_hyp_counter.values())
    hyp_removed_rate = round((total_removed / max(total_hyp_chars, 1)) * 100.0, 2)

    if missing_duration > 0:
        print(
            f"Warning: {missing_duration}/{len(refs)} utterance(s) had missing or zero duration_sec.",
            file=sys.stderr,
        )

    report = {
        "normalizer": normalizer_name,
        "normalizer_version": NORMALIZER_VERSION,
        "manifest_sha256": manifest_sha256,
        "n_ignored_extra_preds": ignored_extra_preds,
        "keep_digits": keep_digits,
        "n_skipped_empty_ref": skipped_empty_ref,
        "n_missing_duration": missing_duration,
        "hyp_removed_char_rate": hyp_removed_rate,
        "top_removed_hyp_chars": dict(removed_hyp_counter.most_common(10)),
        "overall": compute_metrics(refs, hyps, durations),
        "slices": {
            key: {
                val: compute_metrics(d["refs"], d["hyps"], d["durations"])
                for val, d in groups.items()
            }
            for key, groups in slices.items()
        },
        "top_15_worst": sorted(
            per_utt,
            key=lambda x: (x["word_errors"], x["wer"], x["cer"]),
            reverse=True,
        )[:15],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(
        render_markdown_report(report, pred_path),
        encoding="utf-8",
    )

    overall = report["overall"]
    print(
        f"Scored {overall['n_utterances']} utterances ({overall['total_hours']:.4f}h) | "
        f"WER: {overall['wer']:.2f}% | CER: {overall['cer']:.2f}% | "
        f"S/D/I: {overall['sub_rate']:.2f}/{overall['del_rate']:.2f}/{overall['ins_rate']:.2f}%"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Afaan Oromo ASR predictions JSONL."
    )
    parser.add_argument("--preds", type=Path, required=True, help="Input predictions JSONL")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--drop-digits",
        action="store_true",
        help="Drop numeric digits during normalization (default keeps digits).",
    )
    parser.add_argument(
        "--normalizer",
        choices=sorted(NORMALIZERS),
        default="headline",
        help="Normalizer to apply before scoring (default: headline).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest JSONL to filter scored IDs and record manifest_sha256.",
    )
    args = parser.parse_args()
    evaluate(
        args.preds,
        args.out,
        keep_digits=not args.drop_digits,
        normalizer_name=args.normalizer,
        manifest_path=args.manifest,
    )


if __name__ == "__main__":
    main()
