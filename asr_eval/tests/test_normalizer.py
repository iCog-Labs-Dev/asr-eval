"""Unit tests for the Qubee-safe Afaan Oromo normalizer."""

import re

import pytest

from eval.normalizer import (
    NORMALIZER_VERSION,
    NORMALIZERS,
    boundary_apostrophe_tokens,
    normalize_hudhaa_blind,
    normalize_oromo,
    removed_chars,
    stripped_diacritics,
)


def test_normalizer_version_defined():
    assert NORMALIZER_VERSION == "1.1"


def test_glottal_stop_preservation():
    assert normalize_oromo("Har'a") == "har'a"
    assert normalize_oromo("mirkanaa’u") == "mirkanaa'u"
    assert normalize_oromo("Har'a, roobni jira.") == "har'a roobni jira"


def test_quote_stripping_preserves_internal_hudhaa():
    assert normalize_oromo("'Ulfinni' jedhe.") == "ulfinni jedhe"
    assert normalize_oromo("'Ulfinni namaa hojii isaatiin mirkanaa'a,' jedhe.") == (
        "ulfinni namaa hojii isaatiin mirkanaa'a jedhe"
    )
    assert normalize_oromo("'qabdi'") == "qabdi"
    assert normalize_oromo("qabdi'") == "qabdi"


def test_punctuation_splits_without_fusing_words():
    assert normalize_oromo("roobni,jira") == "roobni jira"
    assert normalize_oromo("jedhe.'Ulfinni") == "jedhe ulfinni"
    assert normalize_oromo("Afaan_Oromoo") == "afaan oromoo"


def test_vowel_and_consonant_length_preservation():
    assert normalize_oromo("Laafaa fi lafa") == "laafaa fi lafa"
    assert normalize_oromo("Bishaan qulqulluu") == "bishaan qulqulluu"


def test_hyphen_and_dash_splitting():
    assert normalize_oromo("Afaan-Oromoo") == "afaan oromoo"
    assert normalize_oromo("Finfinnee–Adaamaa/Bishooftuu") == "finfinnee adaamaa bishooftuu"


def test_diacritic_stripping_via_nfkd():
    assert normalize_oromo("café") == "cafe"


@pytest.mark.parametrize("raw", ["", "   ", "\t\n", None])
def test_empty_and_none_input(raw):
    assert normalize_oromo(raw) == ""


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("har’a", "har'a"),
        ("har‘a", "har'a"),
        ("har‛a", "har'a"),
        ("harʼa", "har'a"),
        ("harʻa", "har'a"),
        ("harʽa", "har'a"),
        ("har′a", "har'a"),
        ("Israaʼel", "israa'el"),
        ("du`a", "du'a"),
        ("du´a", "du'a"),
        ("duʹa", "du'a"),
    ],
)
def test_typographic_apostrophe_variants_inside_words(raw, expected):
    assert normalize_oromo(raw) == expected


def test_whitespace_collapse_spaces_tabs_newlines():
    raw = "  Har'a   roobni\t\tcimaan\n\nni   rooba.  "
    assert normalize_oromo(raw) == "har'a roobni cimaan ni rooba"


def test_doubled_apostrophes():
    assert normalize_oromo("''Ulfinni''") == "ulfinni"
    assert normalize_oromo("''har'a''") == "har'a"
    assert normalize_oromo("har''a") == "har'a"
    assert normalize_oromo("'''") == ""


@pytest.mark.parametrize(
    "sample",
    [
        "Har'a, roobni cimaan Finfinnee keessatti ni rooba!",
        "'Ulfinni' jedhe jaarsi biyyaa — bara 2026.",
        "Laafaa fi lafa; mirkanaa’u, Afaan-Oromoo_2.",
        "jedhe.'Ulfinni, roobni,jira café",
        "   ",
        "",
    ],
)
def test_output_invariants(sample):
    out = normalize_oromo(sample)
    # Idempotency
    assert normalize_oromo(out) == out
    # Output only contains allowed Qubee characters, digits, apostrophe, and spaces
    assert re.fullmatch(r"[a-z0-9' ]*", out) is not None
    # No apostrophe at a word edge
    for token in out.split():
        assert not token.startswith("'")
        assert not token.endswith("'")


def test_digits_policy():
    assert normalize_oromo("Bara 2026 keessa.") == "bara 2026 keessa"
    assert normalize_oromo("Bara 2026 keessa.", keep_digits=False) == "bara keessa"


def test_removed_chars_audit_helper():
    counts = removed_chars("Har'a, አማርኛ! café")
    assert counts[","] == 1
    assert counts["!"] == 1
    assert counts["አ"] == 1
    assert "é" not in counts
    assert removed_chars(None) == {}


def test_stripped_diacritics_audit_helper():
    counts = stripped_diacritics("café du´a naive\u0308")
    assert counts == {"é": 1, "\u0308": 1}
    assert stripped_diacritics(None) == {}


def test_boundary_apostrophe_tokens_audit_helper():
    tokens = boundary_apostrophe_tokens("'Ulfinni namaa' har'a qabdi' jedhe.")
    assert tokens == ["'ulfinni", "namaa'", "qabdi'"]
    assert boundary_apostrophe_tokens(None) == []


def test_hudhaa_blind_normalizer_and_registry():
    assert NORMALIZERS["headline"] is normalize_oromo
    assert NORMALIZERS["hudhaa_blind"] is normalize_hudhaa_blind
    assert normalize_hudhaa_blind("Har'a, mirkanaa’u.") == "hara mirkanaau"


@pytest.mark.parametrize(
    "text",
    [
        "Lafa laafaa fi bishaan qulqulluu.",
        "Afaan-Oromoo, Finfinnee; bara 2026!",
        "café",
        "",
        None,
    ],
)
def test_normalizers_agree_without_apostrophes(text):
    assert normalize_hudhaa_blind(text) == normalize_oromo(text)
