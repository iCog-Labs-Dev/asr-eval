import json
from types import SimpleNamespace

import pytest

import run_finetuned_eval as runner


def test_interrupted_resume(tmp_path):
    path = tmp_path / "predictions.jsonl"
    row = dict(id="a", reference="abc", hypothesis="ab")
    expected = {"a": row}
    line = json.dumps(row)
    path.write_text(line + '\n{"id":')
    assert runner.coverage(path, expected, resume=True) == 1
    assert path.read_text() == line + "\n"
    path.write_text(line + "\n" + line)
    with pytest.raises(ValueError, match="Duplicate"):
        runner.coverage(path, expected)


def test_smoke_resume_and_score(tmp_path, monkeypatch):
    class Adapter:
        def __init__(self, *args):
            pass

        def transcribe_with_metadata(self, audio):
            return [{"hypothesis": "oromoo"} for _ in audio]

    monkeypatch.setattr(runner, "FineTunedCTCAdapter", Adapter)
    monkeypatch.setattr("run_baseline.load_audio", lambda *a, **kw: [])
    alias = "mms-ft"
    checkpoint = runner.checkpoint_path(tmp_path, alias)
    checkpoint.mkdir(parents=True)
    weights = checkpoint / "model.safetensors"
    weights.write_bytes(b"stub")
    root = tmp_path / "smoke" / "2"
    datasets = {"waxal": runner.prepare("waxal", root, 2, False)}
    args = SimpleNamespace(workspace=tmp_path, stages="infer,score", batch_size=2, device="cpu")
    runner.evaluate_track(alias, datasets, root, args)
    folder = root / "waxal" / "mms_ft"
    assert (folder / "norm_hudhaa_blind" / "metrics.json").exists()
    assert json.loads((folder / "metrics.json").read_text())["overall"]["n_utterances"] == 2
    monkeypatch.setattr(runner, "FineTunedCTCAdapter", None)
    runner.evaluate_track(alias, datasets, root, args)
    weights.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="metadata mismatch"):
        runner.evaluate_track(alias, datasets, root, args)
