"""Base interface for ASR model adapters."""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseASRAdapter(ABC):
    """Shared interface for Phase A zero-shot ASR baseline models."""

    @abstractmethod
    def transcribe(self, batch_audio: list[np.ndarray]) -> list[str]:
        """Transcribe a batch of 16 kHz mono float32 audio arrays."""

    def transcribe_with_metadata(
        self, batch_audio: list[np.ndarray]
    ) -> list[dict[str, Any]]:
        """Return hypothesis strings plus optional per-utterance metadata."""
        return [{"hypothesis": hyp} for hyp in self.transcribe(batch_audio)]
