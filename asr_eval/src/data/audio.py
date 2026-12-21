"""Standardized 16 kHz mono float32 audio loading."""

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_audio(path: Path | str, target_sr: int = 16000) -> np.ndarray:
    """Load an audio file, convert to mono, resample to target_sr, and return float32."""
    audio_path = Path(path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        audio = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
        if sr != target_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    except sf.LibsndfileError:
        audio, _ = librosa.load(str(audio_path), sr=target_sr, mono=True)

    return np.ascontiguousarray(audio, dtype=np.float32)
