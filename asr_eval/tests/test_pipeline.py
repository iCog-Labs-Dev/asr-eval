"""Unit tests for scripts/run_pipeline.py (skip/resume, fresh backup, failure isolation)."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_pipeline as rp


def _make_job(tmp_path: Path, model: str = "mms", dataset: str = "sagalee") -> rp.Job:
    manifest = tmp_path / "data" / "manifests" / f"{dataset}_test_manifest.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps({"id": "u1", "audio_path": "a.wav", "reference": "har'a", "duration_sec": 1.0}) + "\n",
        encoding="utf-8",
    )
    return rp.Job(model=model, dataset=dataset)


def test_infer_skips_complete_jobs(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(rp, "ROOT", tmp_path)
    monkeypatch.setattr(rp, "MANIFEST_DIR", tmp_path / "data" / "manifests")
    monkeypatch.setattr(rp, "RESULTS_ROOT", tmp_path / "results" / "phase_a")

    job = _make_job(tmp_path)
    job.out_dir.mkdir(parents=True, exist_ok=True)
    job.predictions.write_text(
        json.dumps({"id": "u1", "reference": "har'a", "hypothesis": "har'a"}) + "\n",
        encoding="utf-8",
    )

    with patch("run_pipeline.subprocess.run") as mock_run:
        errors = rp.infer([job], devices=["cuda:0"], batch_size=2, force=False)

    assert errors == []
    mock_run.assert_not_called()


def test_fresh_backs_up_existing_results(tmp_path: Path):
    results_root = tmp_path / "results" / "phase_a"
    results_root.mkdir(parents=True, exist_ok=True)
    (results_root / "MANIFESTS.sha256").write_text("abc  data/manifests/sagalee_test_manifest.jsonl\n")
    (results_root / "SUMMARY.md").write_text("old summary")

    backup = rp.backup_results(results_root)
    assert backup is not None
    assert backup.exists()
    assert (backup / "SUMMARY.md").read_text() == "old summary"
    assert (results_root / "MANIFESTS.sha256").exists()
    assert not (results_root / "SUMMARY.md").exists()


def test_infer_failure_isolation_continues_other_jobs(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(rp, "ROOT", tmp_path)
    monkeypatch.setattr(rp, "MANIFEST_DIR", tmp_path / "data" / "manifests")
    monkeypatch.setattr(rp, "RESULTS_ROOT", tmp_path / "results" / "phase_a")

    j_ok = _make_job(tmp_path, model="mms", dataset="sagalee")
    j_fail = _make_job(tmp_path, model="ethio-asr", dataset="sagalee")

    def fake_run(cmd, cwd, stdout, stderr):
        model = cmd[cmd.index("--model") + 1]
        out_path = Path(cmd[cmd.index("--out") + 1])
        if model == "mms":
            out_path.write_text(
                json.dumps({"id": "u1", "reference": "har'a", "hypothesis": "har'a"}) + "\n",
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=1)

    with patch("run_pipeline.subprocess.run", side_effect=fake_run):
        errors = rp.infer([j_ok, j_fail], devices=["cuda:0", "cuda:1"], batch_size=2, force=False)

    assert len(errors) == 1
    assert "ethio_asr" in errors[0]
    assert j_ok.predictions.exists()
    assert not j_fail.predictions.exists()
