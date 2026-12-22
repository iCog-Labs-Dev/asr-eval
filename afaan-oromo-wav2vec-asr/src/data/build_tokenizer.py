"""Build the shared Qubee Wav2Vec2CTCTokenizer strictly from combined_train.

Usage:
    python -m src.data.build_tokenizer --config configs/data_harmonize.yaml
    python -m src.data.build_tokenizer \
        --train-dataset ./workspace/processed_arrow/combined_train \
        --output-dir ./workspace/processed_arrow/tokenizer
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from typing import Any

import yaml

try:
    from .vocab import (
        PAD_TOKEN,
        UNK_TOKEN,
        WORD_DELIMITER_TOKEN,
        build_ctc_vocab,
        validate_allowed_chars,
    )
except ImportError:  # pragma: no cover
    from vocab import (
        PAD_TOKEN,
        UNK_TOKEN,
        WORD_DELIMITER_TOKEN,
        build_ctc_vocab,
        validate_allowed_chars,
    )

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data_harmonize.yaml"


def _resolve_workspace(config_path: str | Path) -> Path:
    with Path(config_path).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    env_ws = os.environ.get("OROMO_WORKSPACE")
    if env_ws:
        return Path(env_ws).expanduser().resolve()
    raw = str(cfg.get("storage_root", "./workspace"))
    if raw.startswith("${"):
        return Path("./workspace").resolve()
    return Path(raw).expanduser().resolve()


def collect_char_counts(train_ds) -> Counter[str]:
    """Scan norm_text in combined_train and count every character."""
    counts: Counter[str] = Counter()
    for text in train_ds["norm_text"]:
        if text:
            counts.update(str(text))
    return counts


def build_and_save_tokenizer(
    train_dataset_path: Path,
    output_dir: Path,
    *,
    allow_extra_chars: bool = False,
) -> dict[str, Any]:
    """Scan combined_train, validate Qubee chars, and save Wav2Vec2CTCTokenizer."""
    from datasets import load_from_disk
    from transformers import Wav2Vec2CTCTokenizer

    if not train_dataset_path.exists():
        raise FileNotFoundError(
            f"combined_train dataset not found at {train_dataset_path}. "
            "Run src/data/ingest.py first."
        )

    train_ds = load_from_disk(str(train_dataset_path))
    if "norm_text" not in train_ds.column_names:
        raise ValueError(
            f"Expected 'norm_text' column in {train_dataset_path}; "
            f"found {train_ds.column_names}"
        )

    counts = collect_char_counts(train_ds)
    observed_chars = sorted(counts.keys())
    unexpected = validate_allowed_chars(observed_chars)
    if unexpected and not allow_extra_chars:
        details = ", ".join(
            f"{ch!r} (U+{ord(ch):04X}, count={counts[ch]})" for ch in unexpected
        )
        raise ValueError(
            f"Unexpected Unicode characters in combined_train norm_text: {details}. "
            "Update normalize_oromo.py before building the CTC tokenizer."
        )

    vocab = build_ctc_vocab(observed_chars, strict=not allow_extra_chars)
    assert vocab[PAD_TOKEN] == 0, f"{PAD_TOKEN} must have index 0, got {vocab[PAD_TOKEN]}"

    output_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = output_dir / "vocab.json"
    with vocab_path.open("w", encoding="utf-8") as fh:
        json.dump(vocab, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    tokenizer = Wav2Vec2CTCTokenizer(
        vocab_file=str(vocab_path),
        unk_token=UNK_TOKEN,
        pad_token=PAD_TOKEN,
        word_delimiter_token=WORD_DELIMITER_TOKEN,
        do_lower_case=False,
    )
    tokenizer.save_pretrained(str(output_dir))

    meta = {
        "train_dataset": str(train_dataset_path),
        "train_utterances": len(train_ds),
        "vocab_size": len(vocab),
        "pad_token": PAD_TOKEN,
        "pad_token_id": vocab[PAD_TOKEN],
        "word_delimiter_token": WORD_DELIMITER_TOKEN,
        "word_delimiter_id": vocab[WORD_DELIMITER_TOKEN],
        "unk_token": UNK_TOKEN,
        "unk_token_id": vocab[UNK_TOKEN],
        "unexpected_chars": unexpected,
        "char_counts": dict(sorted(counts.items())),
    }
    meta_path = output_dir / "tokenizer_stats.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(
        f"[tokenizer] Built Wav2Vec2CTCTokenizer with {len(vocab)} tokens "
        f"({PAD_TOKEN}={vocab[PAD_TOKEN]}, {WORD_DELIMITER_TOKEN}={vocab[WORD_DELIMITER_TOKEN]}, "
        f"{UNK_TOKEN}={vocab[UNK_TOKEN]}) from {len(train_ds)} train utterances -> {output_dir}"
    )
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build shared Qubee Wav2Vec2CTCTokenizer from combined_train."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Path to data_harmonize.yaml (used to resolve OROMO_WORKSPACE).",
    )
    parser.add_argument(
        "--train-dataset",
        default=None,
        help="Override path to combined_train Arrow dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory for tokenizer and vocab.json.",
    )
    parser.add_argument(
        "--allow-extra-chars",
        action="store_true",
        help="Allow unexpected characters instead of asserting strictly Qubee.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    workspace = _resolve_workspace(args.config)
    train_path = (
        Path(args.train_dataset).expanduser().resolve()
        if args.train_dataset
        else workspace / "processed_arrow" / "combined_train"
    )
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else workspace / "processed_arrow" / "tokenizer"
    )
    build_and_save_tokenizer(
        train_path,
        out_dir,
        allow_extra_chars=args.allow_extra_chars,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
