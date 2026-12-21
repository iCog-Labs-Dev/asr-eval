"""Tests for the Stage 2 ASR evaluation harness."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from eval.eval import evaluate, load_and_validate_predictions
from eval.normalizer import NORMALIZER_VERSION


def _write_jsonl(path: Path, rows: list[dict | str]) -> Path:
    lines = [
        row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)
        for row in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _sample_fixture() -> list[dict]:
    """10-record hand-verifiable fixture totaling 20 reference words and 36.0s (0.01h)."""
    return [
        {
            "id": "u01",
            "reference": "Har'a, roobni jira.",
            "hypothesis": "har'a roobni jira",
            "dialect": "macca",
            "condition": "clean",
            "duration_sec": 3.6,
        },
        {
            "id": "u02",
            "reference": "Lafa laafaa",
            "hypothesis": "LAFA LAAFAA!",
            "dialect": "macca",
            "condition": "clean",
            "duration_sec": 3.6,
        },
        {
            "id": "u03",
            "reference": "har'a",
            "hypothesis": "hara",
            "dialect": "tuulama",
            "condition": "clean",
            "duration_sec": 3.6,
        },
        {
            "id": "u04",
            "reference": "bishaan qulqulluu",
            "hypothesis": "",
            "dialect": "tuulama",
            "condition": "noisy",
            "duration_sec": 3.6,
        },
        {
            "id": "u05",
            "reference": "afaan oromoo",
            "hypothesis": "afaan bareedaa oromoo",
            "dialect": "arsii",
            "condition": "noisy",
            "duration_sec": 3.6,
        },
        {
            "id": "u06",
            "reference": "finfinnee",
            "hypothesis": "finfine",
            "dialect": "arsii",
            "condition": "clean",
            "duration_sec": 3.6,
        },
        {
            "id": "u07",
            "reference": "mirkanaa’u",
            "hypothesis": "mirkanaa'u",
            "dialect": None,
            "condition": None,
            "duration_sec": 3.6,
        },
        {
            "id": "u08",
            "reference": "'Ulfinni' namaa jedhe.",
            "hypothesis": "ulfinni namaa jedhe",
            "dialect": "harargee",
            "condition": "telephony",
            "duration_sec": 3.6,
        },
        {
            "id": "u09",
            "reference": "karaa dheeraa",
            "hypothesis": "አማርኛ",
            "dialect": "boorana",
            "condition": "noisy",
            "duration_sec": 3.6,
        },
        {
            "id": "u10",
            "reference": "mana barumsaa guddaa",
            "hypothesis": "mana barumsaa guddaa",
            "dialect": "macca",
            "condition": "clean",
            "duration_sec": 3.6,
        },
    ]


def test_evaluate_hand_verifiable_corpus_metrics_and_outputs(tmp_path: Path):
    preds_path = _write_jsonl(tmp_path / "preds.jsonl", _sample_fixture())
    out_dir = tmp_path / "out"

    report = evaluate(preds_path, out_dir)

    assert report["normalizer_version"] == NORMALIZER_VERSION
    assert report["n_skipped_empty_ref"] == 0

    # Corpus-level metrics: 20 ref words -> S=2 (10%), D=4 (20%), I=1 (5%) => WER=35.0%
    overall = report["overall"]
    assert overall["n_utterances"] == 10
    assert overall["total_hours"] == 0.01
    assert overall["sub_rate"] == 10.0
    assert overall["del_rate"] == 20.0
    assert overall["ins_rate"] == 5.0
    assert overall["wer"] == 35.0
    assert overall["cer"] > 0.0

    # Wrong-script / punctuation removed rate is tracked
    assert report["hyp_removed_char_rate"] > 0.0
    assert "አ" in report["top_removed_hyp_chars"]

    # Slice accounting covers all 10 utterances, including null -> "unknown"
    dialect_slices = report["slices"]["dialect"]
    assert sum(s["n_utterances"] for s in dialect_slices.values()) == 10
    assert dialect_slices["unknown"]["n_utterances"] == 1
    assert dialect_slices["macca"]["wer"] == 0.0
    assert dialect_slices["tuulama"]["n_utterances"] == 2

    cond_slices = report["slices"]["condition"]
    assert sum(s["n_utterances"] for s in cond_slices.values()) == 10
    assert cond_slices["unknown"]["n_utterances"] == 1

    # Top worst includes empty hypothesis (u04), wrong-script (u09), and minimal pair (u03)
    worst_ids = [item["id"] for item in report["top_15_worst"]]
    assert set(worst_ids[:4]) == {"u03", "u04", "u06", "u09"}
    u03_entry = next(item for item in report["top_15_worst"] if item["id"] == "u03")
    assert u03_entry["ref_norm"] == "har'a"
    assert u03_entry["hyp_norm"] == "hara"
    assert u03_entry["wer"] == 100.0

    # Both output artifacts exist and are valid
    metrics_json = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_json["overall"] == overall

    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "## Overall Metrics" in report_md
    assert "## By Dialect" in report_md
    assert "## By Condition" in report_md
    assert "## Top-15 Worst Utterances" in report_md
    assert "u04" in report_md


def test_evaluate_skips_empty_reference(tmp_path: Path):
    rows = [
        {"id": "ok", "reference": "har'a", "hypothesis": "har'a", "duration_sec": 1.0},
        {"id": "empty", "reference": "   ...", "hypothesis": "x", "duration_sec": 1.0},
    ]
    preds_path = _write_jsonl(tmp_path / "preds.jsonl", rows)
    report = evaluate(preds_path, tmp_path / "out")

    assert report["overall"]["n_utterances"] == 1
    assert report["n_skipped_empty_ref"] == 1
    assert report["overall"]["wer"] == 0.0


@pytest.mark.parametrize(
    "bad_rows,msg_fragment",
    [
        (["{not valid json"], "invalid JSON"),
        ([{"id": "u1", "reference": "a"}], "missing required keys"),
        ([{"id": "u1", "reference": 123, "hypothesis": "a"}], "must be a string"),
        (
            [
                {"id": "u1", "reference": "a", "hypothesis": "a"},
                {"id": "u1", "reference": "b", "hypothesis": "b"},
            ],
            "duplicate utterance id",
        ),
        ([{"id": "u1", "reference": "a", "hypothesis": "a", "duration_sec": -1}], "duration_sec"),
        ([{"id": "u1", "reference": "a", "hypothesis": "a", "duration_sec": float("nan")}], "duration_sec"),
        ([{"id": "u1", "reference": "a", "hypothesis": "a", "duration_sec": float("inf")}], "duration_sec"),
    ],
)
def test_schema_validation_fails_loudly(tmp_path: Path, bad_rows, msg_fragment: str):
    preds_path = _write_jsonl(tmp_path / "bad.jsonl", bad_rows)
    with pytest.raises(ValueError, match=msg_fragment):
        load_and_validate_predictions(preds_path)


def test_cli_entrypoint_creates_outputs(tmp_path: Path):
    preds_path = _write_jsonl(tmp_path / "preds.jsonl", _sample_fixture())
    out_dir = tmp_path / "cli_out"

    proc = subprocess.run(
        [sys.executable, "src/eval/eval.py", "--preds", str(preds_path), "--out", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "WER: 35.00%" in proc.stdout
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "report.md").exists()


def test_stripped_id_missing_duration_warning_and_error_count_sorting(tmp_path: Path):
    rows = [
        {"id": "  u_short  ", "reference": "har'a", "hypothesis": "hara", "duration_sec": 1.0},
        {
            "id": "u_long",
            "reference": "har'a roobni cimaan jira",
            "hypothesis": "hara roobni cimaan dhabame",
        },
    ]
    preds_path = _write_jsonl(tmp_path / "preds.jsonl", rows)
    out_dir = tmp_path / "out"
    report = evaluate(preds_path, out_dir)

    assert report["n_missing_duration"] == 1
    assert report["top_15_worst"][0]["id"] == "u_long"
    assert report["top_15_worst"][0]["word_errors"] == 2
    assert report["top_15_worst"][1]["id"] == "u_short"
    assert report["top_15_worst"][1]["word_errors"] == 1

    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "missing/zero duration" in report_md


def test_evaluate_with_hudhaa_blind_normalizer(tmp_path: Path):
    rows = [{"id": "u1", "reference": "har'a", "hypothesis": "hara", "duration_sec": 1.0}]
    preds_path = _write_jsonl(tmp_path / "preds.jsonl", rows)
    out_dir = tmp_path / "out"

    report = evaluate(preds_path, out_dir, normalizer_name="hudhaa_blind")
    assert report["normalizer"] == "hudhaa_blind"
    assert report["overall"]["wer"] == 0.0
    assert "`hudhaa_blind`" in (out_dir / "report.md").read_text(encoding="utf-8")
