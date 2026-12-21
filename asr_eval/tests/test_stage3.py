"""Unit tests for Stage 3 audio loading and manifest building/validation."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from data.audio import load_audio
from data.manifest import (
    build_and_validate,
    compute_sha256,
    validate_manifest,
    write_checksums,
)


def _write_sine_wav(path: Path, sr: int = 16000, duration_sec: float = 1.0, channels: int = 1) -> Path:
    n_samples = int(sr * duration_sec)
    t = np.linspace(0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
    wave = 0.1 * np.sin(2 * np.pi * 440.0 * t)
    if channels > 1:
        wave = np.stack([wave] * channels, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wave, sr, subtype="PCM_16")
    return path


def test_load_audio_resamples_stereo_to_16k_mono_float32(tmp_path: Path):
    wav_path = _write_sine_wav(tmp_path / "stereo_48k.wav", sr=48000, duration_sec=1.0, channels=2)
    audio = load_audio(wav_path, target_sr=16000)

    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert abs(len(audio) - 16000) <= 16


def test_build_and_validate_manifest_and_audit(tmp_path: Path):
    wav_ok = _write_sine_wav(tmp_path / "audio" / "u1.wav", sr=48000, duration_sec=1.2)
    wav_short = _write_sine_wav(tmp_path / "audio" / "u2.wav", sr=16000, duration_sec=0.2)

    raw_items = [
        {
            "id": "u1",
            "audio_path": wav_ok,
            "reference": "'Ulfinni' har'a 2026, café!",
            "duration_sec": 1.2,
            "source": "sagalee",
            "dialect": "macca",
        },
        {
            "id": "u2_short",
            "audio_path": wav_short,
            "reference": "kuni gabaabaa dha",
            "duration_sec": 0.2,
        },
    ]

    manifest_path = tmp_path / "test_manifest.jsonl"
    written = build_and_validate(raw_items, manifest_path, repo_root=tmp_path)
    assert written == 1

    rec = json.loads(manifest_path.read_text(encoding="utf-8").strip())
    assert rec["audio_path"] == "audio/u1.wav"
    assert rec["sample_rate"] == 48000
    assert rec["condition"] == "unknown"
    assert rec["dialect"] == "macca"

    summary = validate_manifest(manifest_path, repo_root=tmp_path)
    assert summary["n_utterances"] == 1
    assert summary["n_refs_with_digits"] == 1
    assert summary["boundary_apostrophe_count"] == 1
    assert summary["boundary_apostrophe_samples"] == ["'ulfinni'"]
    assert "," in summary["removed_chars_top20"]
    assert "é" in summary["stripped_diacritics"]

    sha_path = tmp_path / "MANIFESTS.sha256"
    write_checksums([manifest_path], sha_path)
    assert compute_sha256(manifest_path) in sha_path.read_text(encoding="utf-8")


def test_validate_manifest_rejects_duplicate_ids(tmp_path: Path):
    wav = _write_sine_wav(tmp_path / "a.wav", sr=16000, duration_sec=1.0)
    manifest = tmp_path / "dup.jsonl"
    line = json.dumps({"id": "dup", "audio_path": str(wav), "reference": "har'a", "duration_sec": 1.0})
    manifest.write_text(f"{line}\n{line}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate"):
        validate_manifest(manifest, repo_root=tmp_path)
