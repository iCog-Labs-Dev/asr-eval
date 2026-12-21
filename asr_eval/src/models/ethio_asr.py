"""Wav2Vec2-BERT CTC adapter for badrex/Ethio-ASR-oromo."""

import numpy as np
import torch
from transformers import AutoModelForCTC, AutoProcessor

from models.base import BaseASRAdapter


class EthioASRAdapter(BaseASRAdapter):
    """Wav2Vec2-BERT CTC adapter for badrex/Ethio-ASR-oromo."""

    def __init__(self, model_id: str, device: str) -> None:
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForCTC.from_pretrained(model_id).to(device)
        self.model.eval()

    def transcribe(self, batch_audio: list[np.ndarray]) -> list[str]:
        inputs = self.processor(
            batch_audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            logits = self.model(**inputs).logits

        pred_ids = torch.argmax(logits, dim=-1)
        texts = self.processor.batch_decode(pred_ids)
        return [t.strip() for t in texts]
