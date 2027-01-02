import pytest
from audit_validation import split_indices, score


def test_saved_subset_counts():
    with pytest.raises(ValueError):
        split_indices({"source": ["waxal", "sagalee"]})
    groups = split_indices({"source": ["waxal", "sagalee"] * 1000})
    assert groups["sagalee"] == list(range(1, 2000, 2))


def test_padding_and_reference_effects_are_separate(tmp_path):
    rows = [dict(id="a", reference="Afaan 2", training_reference="afaan",
                 hypothesis="afaan", all_frames="afaan x", duration_sec=1.0)]
    t = score(rows, tmp_path / "trainer", True)
    a = score(rows, tmp_path / "asr_eval", False)
    assert t["changed"] == a["changed"] == 1
    assert t["all_frames"]["wer"] == 100
    assert t["hypothesis"]["wer"] == 0
    assert t["headline_masked"]["wer"] == a["hypothesis"]["wer"] == 50
