"""Mocked unit tests for Stage 3 Sunbird Whisper-51 adapter."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from models import MODEL_REGISTRY, build_adapter


def test_sunbird_registry_group():
    assert MODEL_REGISTRY["sunbird-whisper"][2] == "supervised_waxal"
    assert (
        MODEL_REGISTRY["Sunbird/asr-whisper-51-african-languages"][2]
        == "supervised_waxal"
    )


def test_sunbird_builds_explicit_oromo_prefix_and_uses_greedy_decoding():
    token_map = {
        "<|startoftranscript|>": 50258,
        "<|transcribe|>": 50360,
        "<|notimestamps|>": 50364,
    }
    mock_tokenizer = MagicMock()
    mock_tokenizer.convert_tokens_to_ids.side_effect = token_map.__getitem__

    mock_processor = MagicMock()
    mock_processor.tokenizer = mock_tokenizer
    mock_processor.return_value = SimpleNamespace(
        input_features=torch.zeros((2, 80, 3000), dtype=torch.float32)
    )
    mock_processor.batch_decode.return_value = [" har'a ", " roobni "]

    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_model.generate.return_value = torch.tensor([[50258, 50321, 50360, 50364, 10]])

    with (
        patch(
            "models.sunbird_whisper.WhisperProcessor.from_pretrained",
            return_value=mock_processor,
        ) as proc_fp,
        patch(
            "models.sunbird_whisper.WhisperForConditionalGeneration.from_pretrained",
            return_value=mock_model,
        ) as model_fp,
    ):
        adapter = build_adapter("sunbird-whisper", device="cpu")
        out = adapter.transcribe([np.zeros(16000, dtype=np.float32)] * 2)

    proc_fp.assert_called_once_with("Sunbird/asr-whisper-51-african-languages")
    model_fp.assert_called_once_with(
        "Sunbird/asr-whisper-51-african-languages", torch_dtype=torch.float32
    )

    mock_model.generate.assert_called_once()
    _args, kwargs = mock_model.generate.call_args
    assert "language" not in kwargs
    assert "task" not in kwargs
    assert kwargs["num_beams"] == 1
    assert kwargs["do_sample"] is False
    assert kwargs["max_new_tokens"] == 225
    assert kwargs["decoder_input_ids"].tolist() == [
        [50258, 50321, 50360, 50364],
        [50258, 50321, 50360, 50364],
    ]
    assert out == ["har'a", "roobni"]
