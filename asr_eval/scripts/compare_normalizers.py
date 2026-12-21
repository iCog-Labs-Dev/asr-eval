"""Compare headline vs. hudhaa_blind normalizers across prediction JSONL files."""

import argparse
from pathlib import Path

import jiwer

from eval.eval import load_and_validate_predictions
from eval.normalizer import NORMALIZER_VERSION, NORMALIZERS


def _apostrophe_word_share(texts: list[str]) -> float:
    words = [w for t in texts for w in t.split()]
    if not words:
        return 0.0
    with_apos = sum(1 for w in words if "'" in w)
    return round((with_apos / len(words)) * 100.0, 2)


def _score_under(records: list[dict], norm_name: str, keep_digits: bool = True) -> dict:
    norm_fn = NORMALIZERS[norm_name]
    refs: list[str] = []
    hyps: list[str] = []
    for rec in records:
        ref_n = norm_fn(rec["reference"], keep_digits)
        if not ref_n:
            continue
        refs.append(ref_n)
        hyps.append(norm_fn(rec["hypothesis"], keep_digits))

    if not refs:
        raise ValueError("No scorable utterances found")

    wer = round(jiwer.process_words(refs, hyps).wer * 100.0, 2)
    cer = round(jiwer.process_characters(refs, hyps).cer * 100.0, 2)
    return {
        "n_utterances": len(refs),
        "wer": wer,
        "cer": cer,
        "ref_apos_share": _apostrophe_word_share(refs),
        "hyp_apos_share": _apostrophe_word_share(hyps),
    }


def _infer_label(pred_path: Path) -> tuple[str, str]:
    # Expected layout: results/phase_a/<dataset>/<model>/predictions.jsonl
    parts = pred_path.parts
    if len(parts) >= 3:
        return parts[-3], parts[-2]
    return "unknown", pred_path.stem


def compare_predictions(
    pred_paths: list[Path], out_path: Path, keep_digits: bool = True
) -> str:
    """Rescore prediction files under headline and hudhaa_blind and write Markdown."""
    rows: list[str] = [
        "# Normalizer Effect: Headline (`v" + NORMALIZER_VERSION + "`) vs. Hudhaa-Blind",
        "",
        "| Dataset | Model | n | Headline WER (%) | Hudhaa-Blind WER (%) | Δ WER | Headline CER (%) | Hudhaa-Blind CER (%) | Δ CER | Ref Words w/ `'` (%) | Hyp Words w/ `'` (%) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for pred_path in pred_paths:
        records = load_and_validate_predictions(pred_path)
        head = _score_under(records, "headline", keep_digits=keep_digits)
        blind = _score_under(records, "hudhaa_blind", keep_digits=keep_digits)
        dataset, model = _infer_label(pred_path)
        d_wer = round(blind["wer"] - head["wer"], 2)
        d_cer = round(blind["cer"] - head["cer"], 2)

        rows.append(
            f"| `{dataset}` | `{model}` | {head['n_utterances']} | "
            f"{head['wer']:.2f} | {blind['wer']:.2f} | {d_wer:+.2f} | "
            f"{head['cer']:.2f} | {blind['cer']:.2f} | {d_cer:+.2f} | "
            f"{head['ref_apos_share']:.2f} | {head['hyp_apos_share']:.2f} |"
        )

    content = "\n".join(rows) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    print(f"Wrote normalizer comparison to {out_path}")
    return content


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare headline vs. hudhaa_blind normalizers on predictions."
    )
    parser.add_argument(
        "--preds",
        type=Path,
        nargs="+",
        required=True,
        help="One or more predictions.jsonl files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/phase_a/NORMALIZER_EFFECT.md"),
        help="Output Markdown path.",
    )
    parser.add_argument("--drop-digits", action="store_true")
    args = parser.parse_args()
    compare_predictions(args.preds, args.out, keep_digits=not args.drop_digits)


if __name__ == "__main__":
    main()
