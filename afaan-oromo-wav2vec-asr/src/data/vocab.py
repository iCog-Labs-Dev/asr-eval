"""Shared Qubee CTC vocabulary construction for Track A and Track B."""

from __future__ import annotations

from collections.abc import Iterable
import re

# Standard Afaan Oromo Qubee Latin letters plus the hudhaa apostrophe.
QUBEE_CHARACTERS = "abcdefghijklmnopqrstuvwxyz'"
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
WORD_DELIMITER_TOKEN = "|"

ALLOWED_CHAR_RE = re.compile(r"^[a-z0-9' ]$")


def validate_allowed_chars(chars: Iterable[str]) -> list[str]:
    """Return a sorted list of any unexpected Unicode characters."""
    unexpected = sorted({ch for ch in chars if not ALLOWED_CHAR_RE.match(ch)})
    return unexpected


def build_ctc_vocab(
    observed_chars: Iterable[str] | None = None,
    *,
    strict: bool = False,
) -> dict[str, int]:
    """Build one deterministic CTC token->id vocabulary.

    Layout:
      - Index ``0`` is always ``[PAD]`` (the CTC blank token).
      - ``|`` is the word delimiter (mapped from whitespace).
      - ``[UNK]`` is the unknown token.
      - Remaining tokens are the sorted Qubee characters (plus any observed
        allowed characters such as digits if kept by ``numeral_policy``).

    Whitespace is never a vocabulary token.
    """
    chars = set(QUBEE_CHARACTERS)
    if observed_chars:
        observed_list = [ch for ch in observed_chars if not ch.isspace()]
        if strict:
            unexpected = validate_allowed_chars(observed_list)
            if unexpected:
                formatted = ", ".join(f"{ch!r} (U+{ord(ch):04X})" for ch in unexpected)
                raise ValueError(
                    f"Unexpected characters found in training transcripts: {formatted}"
                )
        chars.update(observed_list)

    vocab: dict[str, int] = {PAD_TOKEN: 0}
    for ch in sorted(chars):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    vocab[WORD_DELIMITER_TOKEN] = len(vocab)
    vocab[UNK_TOKEN] = len(vocab)
    return vocab
