"""Tests for v2 manifests (9 WAXAL + 1 Sagalee excluded), --manifest scoring, and exclusions."""

import csv
import json
from pathlib import Path

import pytest

from build_manifest import build_v2_manifest


def _read_ids(path: Path) -> list[str]:
    return [
        json.loads(line)["id"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_csv_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return [r["id"].strip() for r in csv.DictReader(fh)]


def test_waxal_v2_manifest_has_3773_rows_and_excludes_9_ids():
    v1_ids = _read_ids(Path("data/manifests/waxal_test_manifest.jsonl"))
    v2_ids = _read_ids(Path("data/manifests/waxal_test_manifest_v2.jsonl"))
    excl_ids = _read_csv_ids(Path("data/exclusions/waxal_test_exclusions.csv"))

    assert len(v1_ids) == 3782
    assert len(excl_ids) == 9
    assert len(v2_ids) == 3773
    assert set(v2_ids).isdisjoint(set(excl_ids))
    assert v2_ids == [i for i in v1_ids if i not in set(excl_ids)]


def test_sagalee_v2_manifest_has_1177_rows_and_excludes_1_id():
    v1_ids = _read_ids(Path("data/manifests/sagalee_test_manifest.jsonl"))
    v2_ids = _read_ids(Path("data/manifests/sagalee_test_manifest_v2.jsonl"))
    excl_ids = _read_csv_ids(Path("data/exclusions/sagalee_test_exclusions.csv"))

    assert len(v1_ids) == 1178
    assert len(excl_ids) == 1
    assert len(v2_ids) == 1177
    assert set(v2_ids).isdisjoint(set(excl_ids))
    assert v2_ids == [i for i in v1_ids if i not in set(excl_ids)]


def test_build_v2_manifest_fails_on_unknown_excluded_id(tmp_path: Path):
    v1_path = tmp_path / "v1.jsonl"
    v1_path.write_text(
        json.dumps({"id": "u1", "audio_path": "a.wav", "reference": "har'a", "duration_sec": 1.0}) + "\n",
        encoding="utf-8",
    )
    excl_path = tmp_path / "excl.csv"
    excl_path.write_text("id,problem_type,note\nmissing_id,1_unrelated,hand-reviewed\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing_id"):
        build_v2_manifest(v1_path, tmp_path / "v2.jsonl", exclusions_path=excl_path)
