"""Unit tests for Qubee-safe CTC text normalization."""

from __future__ import annotations

import pytest

from src.data.normalize_oromo import normalize_for_ctc


def test_lowercases_sagalee_uppercase_text():
    text, stats = normalize_for_ctc("DHAAGAA TOKKO")
    assert text == "dhaagaa tokko"
    assert stats["digits_detected"] is False
    assert stats["digit_count"] == 0
    assert stats["numeral_policy"] == "drop_or_log"


def test_maps_curly_apostrophes_and_backtick_to_ascii():
    text, _ = normalize_for_ctc("har’a har‘a har`a")
    assert text == "har'a har'a har'a"


def test_preserves_internal_apostrophe_and_trims_edge_apostrophes():
    text, _ = normalize_for_ctc("'har'a' ''bari'' 'dha'")
    assert text == "har'a bari dha"


def test_preserves_doubled_vowels_and_consonants():
    text, _ = normalize_for_ctc("laafaa badda gurraacha")
    assert text == "laafaa badda gurraacha"


def test_strips_non_phonemic_punctuation():
    raw = 'Hello, world! (test) [x] - foo/bar\\baz; a:b? "q" — dash.'
    text, stats = normalize_for_ctc(raw)
    assert text == "hello world test x foo bar baz a b q dash"
    assert stats["removed_punctuation_count"] > 0


def test_collapses_whitespace_and_trimming():
    text, _ = normalize_for_ctc("  bara\t\tgaarii\n\rdha  ")
    assert text == "bara gaarii dha"


def test_keep_log_policy_keeps_digits_and_flags_stats():
    text, stats = normalize_for_ctc("bara 2024", numeral_policy="keep_log")
    assert text == "bara 2024"
    assert stats["digits_detected"] is True
    assert stats["digit_count"] == 4
    assert stats["digit_action"] == "kept"
    assert stats["dropped"] is False


def test_drop_policy_returns_none_and_flags_stats():
    text, stats = normalize_for_ctc("bara 2", numeral_policy="drop")
    assert text is None
    assert stats["digits_detected"] is True
    assert stats["digit_count"] == 1
    assert stats["digit_action"] == "dropped_utterance"
    assert stats["dropped"] is True


def test_drop_or_log_policy_removes_digits_and_logs():
    text, stats = normalize_for_ctc("bara 2024", numeral_policy="drop_or_log")
    assert text == "bara"
    assert stats["digits_detected"] is True
    assert stats["digit_count"] == 4
    assert stats["digit_action"] == "dropped_digits"
    assert stats["dropped"] is False


def test_expand_policy_expands_digits_to_oromo_words():
    text, stats = normalize_for_ctc("bara 2 fi 6", numeral_policy="expand")
    assert text == "bara lama fi ja'a"
    assert stats["digit_action"] == "expanded"
    assert stats["digit_count"] == 2


def test_invalid_numeral_policy_raises():
    with pytest.raises(ValueError):
        normalize_for_ctc("bara", numeral_policy="unknown")


def test_empty_and_punctuation_only_text():
    text, stats = normalize_for_ctc(".,!? —")
    assert text == ""
    assert stats["empty"] is True
    assert stats["digits_detected"] is False

    text2, stats2 = normalize_for_ctc("")
    assert text2 == ""
    assert stats2["empty"] is True
