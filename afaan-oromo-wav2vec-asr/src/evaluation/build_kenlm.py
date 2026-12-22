"""Optional Stage 5 helper: export combined_train transcripts for 5-gram KenLM.

Strictly reads ONLY ``combined_train`` (never validation or test text) and prints
the exact ``lmplz`` / ``build_binary`` commands to build the KenLM binary.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export normalized combined_train transcripts for KenLM."
    )
    parser.add_argument(
        "--train-dataset",
        default=None,
        help="Path to combined_train Arrow dataset.",
    )
    parser.add_argument(
        "--output-txt",
        default=None,
        help="Path for exported plain-text corpus (one utterance per line).",
    )
    parser.add_argument("--order", type=int, default=5, help="KenLM n-gram order.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from datasets import load_from_disk

    args = parse_args(argv)
    workspace = Path(os.environ.get("OROMO_WORKSPACE", "./workspace")).expanduser().resolve()
    train_path = (
        Path(args.train_dataset).expanduser().resolve()
        if args.train_dataset
        else workspace / "processed_arrow" / "combined_train"
    )
    out_txt = (
        Path(args.output_txt).expanduser().resolve()
        if args.output_txt
        else workspace / "lm" / "oromo_train_corpus.txt"
    )
    out_txt.parent.mkdir(parents=True, exist_ok=True)

    ds = load_from_disk(str(train_path))
    count = 0
    with out_txt.open("w", encoding="utf-8") as fh:
        for text in ds["norm_text"]:
            cleaned = str(text or "").strip()
            if cleaned:
                fh.write(cleaned + "\n")
                count += 1

    arpa_path = out_txt.with_suffix(f".{args.order}gram.arpa")
    bin_path = out_txt.with_suffix(f".{args.order}gram.bin")
    print(f"[kenlm] Exported {count} combined_train lines to {out_txt}")
    print("\nRun these commands to build your 5-gram KenLM (requires kenlm CLI tools):")
    print(f"  lmplz -o {args.order} --discount_fallback < '{out_txt}' > '{arpa_path}'")
    print(f"  build_binary '{arpa_path}' '{bin_path}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
