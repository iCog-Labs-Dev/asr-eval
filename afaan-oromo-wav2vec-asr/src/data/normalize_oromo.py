"""Qubee-safe text normalization for CTC training on Afaan Oromo ASR data.

The normalizer is pure Python and shared by both training tracks so that the
canonical Arrow dataset and CTC vocabulary are built from identical text.
It mirrors ``asr_eval/src/eval/normalizer.py`` on apostrophe variants, NFKD
diacritic folding, and strict character allowlisting so that no unexpected
Unicode symbol ever crashes CTC vocabulary construction on full datasets.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Any
import unicodedata

# Typographic apostrophes / glottal-stop variants -> ASCII apostrophe (hudhaa).
# Aligned with asr_eval/src/eval/normalizer.py.
APOSTROPHE_RE = re.compile(r"[’‘‛ʼʻʽ′`´ʹ]")

# Disallowed character allowlists (replaced with spaces so words never fuse).
DISALLOWED_WITH_DIGITS_RE = re.compile(r"[^a-z0-9'\s]")
DISALLOWED_ALPHA_RE = re.compile(r"[^a-z'\s]")

MULTI_APOSTROPHE_RE = re.compile(r"'{2,}")
WHITESPACE_RE = re.compile(r"\s+")
DIGIT_RE = re.compile(r"[0-9]")

# Afaan Oromo number words for expanding single digits under
# numeral_policy="expand".
OROMO_DIGIT_WORDS = {
    "0": "zeeroo",
    "1": "tokko",
    "2": "lama",
    "3": "sadii",
    "4": "afur",
    "5": "shan",
    "6": "ja'a",
    "7": "torba",
    "8": "saddeet",
    "9": "sagal",
}

VALID_NUMERAL_POLICIES = {"drop_or_log", "keep_log", "drop", "expand"}


def _expand_digits(text: str) -> str:
    """Expand every digit character into its Afaan Oromo word."""
    return "".join(
        OROMO_DIGIT_WORDS.get(ch, ch) + " " if ch.isdigit() else ch
        for ch in text
    )


def _fold_and_lower(text: str) -> tuple[str, int]:
    """Unify apostrophe variants, fold combining diacritics via NFKD, lowercase."""
    apostrophes_normalized = len(APOSTROPHE_RE.findall(text))
    # Map apostrophe variants BEFORE NFKD so acute accent (U+00B4) does not
    # decompose into space + combining mark.
    cleaned = APOSTROPHE_RE.sub("'", text)
    cleaned = unicodedata.normalize("NFKD", cleaned)
    cleaned = "".join(ch for ch in cleaned if not unicodedata.combining(ch))
    return cleaned.lower(), apostrophes_normalized


def normalize_for_ctc(
    text: str,
    numeral_policy: str = "drop_or_log",
) -> tuple[str | None, dict[str, Any]]:
    """Normalize Afaan Oromo transcript text for CTC training.

    Rules:
      1. Map curly/typographic apostrophes (’, ‘, ʼ, ʻ, `, ´, etc.) to ASCII ``'``.
      2. NFKD-fold combining diacritics (e.g. ``café`` -> ``cafe``) and lowercase.
      3. Detect digits (0-9) and record them in stats.
      4. Apply ``numeral_policy``:
         - ``keep_log``: leave digits in place and log them.
         - ``drop``: return ``None`` to drop the utterance.
         - ``drop_or_log``: remove digit characters and log them.
         - ``expand``: expand digits to Afaan Oromo number words and log.
      5. Replace all disallowed non-Qubee characters (punctuation, symbols,
         hyphens, underscores, non-Latin scripts) with whitespace.
      6. Collapse consecutive apostrophes (``''`` -> ``'``), remove leading /
         trailing apostrophes from each token while preserving word-internal
         apostrophes (hudhaa).
      7. Collapse repeated whitespace and trim.
      8. Preserve doubled vowels and consonants (phonemic in Qubee).

    Returns:
        ``(normalized_text, stats)``; normalized_text is ``None`` only when
        the utterance is dropped by the numeral policy.
    """
    if numeral_policy not in VALID_NUMERAL_POLICIES:
        raise ValueError(
            f"Unknown numeral_policy {numeral_policy!r}; "
            f"expected one of {sorted(VALID_NUMERAL_POLICIES)}"
        )

    raw = "" if text is None else str(text)
    lowered, apostrophes_normalized = _fold_and_lower(raw)

    digit_matches = DIGIT_RE.findall(lowered)
    digit_count = len(digit_matches)
    digits_detected = digit_count > 0

    stats: dict[str, Any] = {
        "numeral_policy": numeral_policy,
        "digits_detected": digits_detected,
        "digit_count": digit_count,
        "digit_action": "none",
        "dropped": False,
        "apostrophes_normalized": apostrophes_normalized,
        "removed_punctuation_count": 0,
    }

    if digits_detected:
        if numeral_policy == "drop":
            stats["digit_action"] = "dropped_utterance"
            stats["dropped"] = True
            return None, stats
        if numeral_policy == "keep_log":
            stats["digit_action"] = "kept"
        elif numeral_policy == "expand":
            lowered = _expand_digits(lowered)
            stats["digit_action"] = "expanded"
        else:  # drop_or_log
            lowered = DIGIT_RE.sub(" ", lowered)
            stats["digit_action"] = "dropped_digits"

    allow_re = (
        DISALLOWED_WITH_DIGITS_RE if numeral_policy == "keep_log" else DISALLOWED_ALPHA_RE
    )
    stats["removed_punctuation_count"] = len(allow_re.findall(lowered))
    cleaned = allow_re.sub(" ", lowered)
    cleaned = MULTI_APOSTROPHE_RE.sub("'", cleaned)

    tokens: list[str] = []
    for token in WHITESPACE_RE.split(cleaned):
        token = token.strip("'")
        if token:
            tokens.append(token)

    normalized = " ".join(tokens)
    stats["normalized_length"] = len(normalized)
    stats["empty"] = normalized == ""
    return normalized, stats


def character_histogram(texts: list[str]) -> dict[str, int]:
    """Return a sorted character histogram over normalized transcript strings."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(text)
    return dict(sorted(counts.items()))
