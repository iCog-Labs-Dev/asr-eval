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


def test_compare_all_models(tmp_path):
    from compare_models import DATASETS, MODELS, NORMALIZERS, TUNED, report, NORMALIZER_VERSION
    roots = dict.fromkeys([*MODELS, *TUNED], tmp_path)
    for ds in DATASETS:
        manifest, rows = runner.checked_manifest(ds)
        meta = json.loads(manifest.with_suffix(".meta.json").read_text())
        for model in roots:
            for norm in NORMALIZERS:
                folder = tmp_path / ds / model
                if norm != "headline":
                    folder /= f"norm_{norm}"
                folder.mkdir(parents=True, exist_ok=True)
                metrics = dict(normalizer=norm, normalizer_version=NORMALIZER_VERSION,
                               keep_digits=True, manifest_sha256=meta["sha256"], slices={},
                               overall=dict(n_utterances=len(rows), wer=10 if model in TUNED else 20, cer=5))
                path = folder / "metrics.json"
                path.write_text(json.dumps(metrics))
    out = tmp_path / "comparison.md"
    report(roots, DATASETS, out)
    assert "10.00 | 50.00" in out.read_text()
    metrics["keep_digits"] = False
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="Incompatible"):
        report(roots, DATASETS, out)
