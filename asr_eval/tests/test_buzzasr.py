"""Mocked unit tests for Stage 2 BuzzASR adapter (no model downloads)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from models import MODEL_REGISTRY, build_adapter


def test_buzzasr_registry_group():
    assert MODEL_REGISTRY["buzzasr"][2] == "general"
    assert MODEL_REGISTRY["BuzzASR/oromo"][2] == "general"


def test_buzzasr_loads_same_repo_and_generates_without_language_or_task():
    mock_processor = MagicMock()
    mock_processor.return_value = SimpleNamespace(
        input_features=torch.zeros((2, 80, 3000), dtype=torch.float32)
    )
    mock_processor.batch_decode.return_value = [" har'a ", " roobni "]

    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_model.generate.return_value = torch.tensor([[1, 2], [1, 3]])

    with (
        patch("models.buzzasr.WhisperProcessor.from_pretrained", return_value=mock_processor) as proc_fp,
        patch(
            "models.buzzasr.WhisperForConditionalGeneration.from_pretrained",
            return_value=mock_model,
        ) as model_fp,
    ):
        adapter = build_adapter("buzzasr", device="cpu")
        out = adapter.transcribe([np.zeros(16000, dtype=np.float32)] * 2)

    proc_fp.assert_called_once_with("BuzzASR/oromo")
    model_fp.assert_called_once_with("BuzzASR/oromo", torch_dtype=torch.float32)

    mock_model.generate.assert_called_once()
    _args, kwargs = mock_model.generate.call_args
    assert "language" not in kwargs
    assert "task" not in kwargs
    assert kwargs["num_beams"] == 1
    assert kwargs["max_new_tokens"] == 225
    assert out == ["har'a", "roobni"]
