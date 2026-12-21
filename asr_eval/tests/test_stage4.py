"""Unit tests for Stage 4 baseline runner (resume, metadata, adapter interface)."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from models import MODEL_REGISTRY, VALID_GROUPS
from models.base import BaseASRAdapter
from run_baseline import load_completed_ids, run_inference


class _DummyAdapter(BaseASRAdapter):
    def __init__(self) -> None:
        self.calls: list[int] = []

    def transcribe(self, batch_audio: list[np.ndarray]) -> list[str]:
        self.calls.append(len(batch_audio))
        return [f"hyp_{i}" for i in range(len(batch_audio))]


def _make_manifest(tmp_path: Path, n: int = 4) -> Path:
    rows = []
    for i in range(n):
        wav_path = tmp_path / f"u{i}.wav"
        sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)
        rows.append(
            json.dumps(
                {
                    "id": f"u{i}",
                    "audio_path": str(wav_path),
                    "reference": f"Har'a {i}",
                    "duration_sec": 1.0,
                    "dialect": "macca",
                    "condition": "read_speech",
                    "source": "sagalee",
                }
            )
        )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return manifest


def test_run_inference_writes_metadata_and_resumes(tmp_path: Path):
    manifest = _make_manifest(tmp_path, n=4)
    out_path = tmp_path / "preds.jsonl"

    # Pre-populate 1 completed record to test resume
    out_path.write_text(
        json.dumps({"id": "u0", "reference": "Har'a 0", "hypothesis": "cached"}) + "\n",
        encoding="utf-8",
    )

    adapter = _DummyAdapter()
    written = run_inference(adapter, manifest, out_path, batch_size=2)
    assert written == 3
    assert adapter.calls == [2, 1]

    lines = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["id"] for r in lines] == ["u0", "u1", "u2", "u3"]
    assert lines[0]["hypothesis"] == "cached"
    assert lines[1]["dialect"] == "macca"
    assert lines[1]["condition"] == "read_speech"
    assert lines[1]["duration_sec"] == 1.0


def test_load_completed_ids_skips_corrupt_final_line(tmp_path: Path):
    out_path = tmp_path / "partial.jsonl"
    out_path.write_text(
        json.dumps({"id": "u0", "hypothesis": "ok"}) + '\n{"id": "u1", "hyp\n',
        encoding="utf-8",
    )
    assert load_completed_ids(out_path) == {"u0"}


def test_model_registry_groups():
    assert MODEL_REGISTRY["ethio-asr"][2] == "supervised_waxal"
    assert MODEL_REGISTRY["mms"][2] == "general"
    for _cls, _kwargs, group in MODEL_REGISTRY.values():
        assert group in VALID_GROUPS

