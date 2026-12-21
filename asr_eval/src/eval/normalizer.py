"""Qubee-safe text normalization for Afaan Oromo ASR evaluation."""

from collections import Counter
from collections.abc import Callable
import re
import unicodedata

NORMALIZER_VERSION = "1.1"

# Map typographic apostrophe / glottal stop variants to ASCII '
APOSTROPHE_VARIANTS = re.compile(r"[’‘‛ʼʻʽ′`´ʹ]")
# Allowlists: keep digits by default (see normalize_oromo docstring)
DISALLOWED_DIGITS = re.compile(r"[^a-z0-9'\s]")
DISALLOWED_ALPHA = re.compile(r"[^a-z'\s]")
# Collapse doubled apostrophes (e.g. typo in har''a -> har'a) before edge stripping
MULTI_APOSTROPHE = re.compile(r"'{2,}")
# Strip apostrophes not flanked by ASCII alphanumeric characters (boundary quotes)
BOUNDARY_QUOTES = re.compile(r"(?<![a-z0-9])'|'(?![a-z0-9])")
MULTI_SPACE = re.compile(r"\s+")



def _base_clean(text: str) -> str:
    """Unify apostrophes, strip combining diacritics via NFKD, and lowercase."""
    # Map apostrophe variants before NFKD so acute accent (U+00B4) does not
    # compatibility-decompose into a space + combining mark.
    text = APOSTROPHE_VARIANTS.sub("'", text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower()



def _pre_quote_strip(text: str, keep_digits: bool) -> str:
    """Clean text up to the boundary-quote stripping step."""
    cleaned = _base_clean(text)
    pattern = DISALLOWED_DIGITS if keep_digits else DISALLOWED_ALPHA
    cleaned = pattern.sub(" ", cleaned)
    return MULTI_APOSTROPHE.sub("'", cleaned)


def normalize_oromo(text: str | None, keep_digits: bool = True) -> str:
    """Normalize Afaan Oromo Qubee text for fair ASR WER/CER evaluation.

    Rules applied in order:
    1. Return ``""`` for ``None`` or empty input.
    2. Map typographic apostrophe / hudhaa variants to ASCII ``'``.
    3. Apply Unicode NFKD decomposition, strip combining marks (so accented
       loanwords like ``café`` become ``cafe`` instead of splitting), and lowercase.
    4. Replace disallowed characters (punctuation, hyphens, underscores,
       non-Latin scripts) with spaces so adjacent words never fuse. Digits
       ``0-9`` are preserved by default (``keep_digits=True``) so numeric tokens
       are scored consistently across models; set ``keep_digits=False`` to drop
       digits.
    5. Collapse consecutive apostrophes (``''`` -> ``'``) so internal typos
       keep hudhaa while doubled edge quotes still strip cleanly.
    6. Strip boundary single quotes while preserving word-internal hudhaa (``'``).
    7. Collapse repeated whitespace to single spaces and strip ends.

    Repeated vowels and consonants (e.g. ``laafaa`` vs. ``lafa``) are never
    deduplicated because length is phonemic in Afaan Oromo.
    """
    if not text:
        return ""

    text = _pre_quote_strip(text, keep_digits)
    text = BOUNDARY_QUOTES.sub("", text)
    return MULTI_SPACE.sub(" ", text).strip()


def removed_chars(text: str | None, keep_digits: bool = True) -> Counter[str]:
    """Audit helper: count disallowed characters replaced by normalization."""
    if not text:
        return Counter()
    cleaned = _base_clean(text)
    pattern = DISALLOWED_DIGITS if keep_digits else DISALLOWED_ALPHA
    return Counter(pattern.findall(cleaned))


def stripped_diacritics(text: str | None) -> Counter[str]:
    """Audit helper: count characters whose combining marks are stripped by NFKD."""
    if not text:
        return Counter()
    cleaned = APOSTROPHE_VARIANTS.sub("'", text)
    counts: Counter[str] = Counter()
    for ch in cleaned:
        if unicodedata.combining(ch) or any(
            unicodedata.combining(d) for d in unicodedata.normalize("NFKD", ch)
        ):
            counts[ch] += 1
    return counts


def boundary_apostrophe_tokens(text: str | None, keep_digits: bool = True) -> list[str]:
    """Audit helper: return tokens containing apostrophes that BOUNDARY_QUOTES strips."""
    if not text:
        return []
    pre = _pre_quote_strip(text, keep_digits)
    return [
        tok
        for tok in MULTI_SPACE.sub(" ", pre).strip().split()
        if BOUNDARY_QUOTES.search(tok)
    ]


def normalize_hudhaa_blind(text: str | None, keep_digits: bool = True) -> str:
    """Apply headline normalization, then strip all remaining apostrophes (hudhaa)."""
    return normalize_oromo(text, keep_digits=keep_digits).replace("'", "")


NORMALIZERS: dict[str, Callable[[str | None, bool], str]] = {
    "headline": normalize_oromo,
    "hudhaa_blind": normalize_hudhaa_blind,
}
