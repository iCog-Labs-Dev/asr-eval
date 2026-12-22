"""Qubee-safe text normalization for CTC training on Afaan Oromo ASR data.

The normalizer is pure Python and shared by both training tracks so that the
canonical Arrow dataset and CTC vocabulary are built from identical text.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Any

# Typographic apostrophes / backtick -> ASCII apostrophe (hudhaa marker).
APOSTROPHE_VARIANTS = str.maketrans({
    "\u2019": "'",  # ’
    "\u2018": "'",  # ‘
    "`": "'",
})

# Non-phonemic punctuation stripped from transcripts. Replaced by whitespace so
# punctuation between words never fuses them.
PUNCTUATION = '.,?!;:"()[]-\u2014/\\'
PUNCTUATION_TABLE = str.maketrans({ch: " " for ch in PUNCTUATION})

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


def normalize_for_ctc(
    text: str,
    numeral_policy: str = "drop_or_log",
) -> tuple[str | None, dict[str, Any]]:
    """Normalize Afaan Oromo transcript text for CTC training.

    Rules:
      1. Map curly apostrophes (’, ‘, `) to straight ASCII ``'``.
      2. Lowercase the text.
      3. Detect digits (0-9) and record them in stats.
      4. Apply ``numeral_policy``:
         - ``keep_log``: leave digits in place and log them.
         - ``drop``: return ``None`` to drop the utterance.
         - ``drop_or_log``: remove digit characters and log them.
         - ``expand``: expand digits to Afaan Oromo number words and log.
      5. Replace non-phonemic punctuation with whitespace.
      6. Remove leading/trailing apostrophes from each token while preserving
         word-internal apostrophes (hudhaa).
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
    apostrophes_normalized = sum(
        raw.count(ch) for ch in ("\u2019", "\u2018", "`")
    )
    lowered = raw.translate(APOSTROPHE_VARIANTS).lower()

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

    stats["removed_punctuation_count"] = sum(
        1 for ch in lowered if ch in PUNCTUATION
    )
    cleaned = lowered.translate(PUNCTUATION_TABLE)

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
