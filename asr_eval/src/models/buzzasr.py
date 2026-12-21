"""BuzzASR Whisper-based adapter for BuzzASR/oromo."""

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from models.base import BaseASRAdapter


class BuzzASRAdapter(BaseASRAdapter):
    """BuzzASR/oromo adapter using its custom tokenizer and baked generation config."""

    def __init__(
        self,
        model_id: str = "BuzzASR/oromo",
        device: str = "cpu",
        max_new_tokens: int = 225,
    ) -> None:
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=self.dtype
        # pyrefly: ignore[bad-argument-type]
        ).to(device)
        self.model.eval()

    def transcribe(self, batch_audio: list[np.ndarray]) -> list[str]:
        inputs = self.processor(
            batch_audio,
            sampling_rate=16000,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(self.device, dtype=self.dtype)

        with torch.inference_mode():
            # Do not pass language= or task=; BuzzASR/oromo bakes the prompt into generation_config.
            generated_ids = self.model.generate(
                input_features,
                num_beams=1,
                max_new_tokens=self.max_new_tokens,
            )

        texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        return [t.strip() for t in texts]
