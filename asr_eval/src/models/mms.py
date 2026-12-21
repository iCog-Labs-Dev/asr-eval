"""Meta MMS-1B CTC adapter with explicit Oromo (orm) language adapter."""

import numpy as np
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

from models.base import BaseASRAdapter


class MMSAdapter(BaseASRAdapter):
    """Meta MMS-1B CTC adapter with explicit Oromo (orm) language adapter."""

    def __init__(self, model_id: str, device: str, target_lang: str = "orm") -> None:
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.set_target_lang(target_lang)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id)
        self.model.load_adapter(target_lang)  # pyrefly: ignore[bad-argument-type]
        # pyrefly: ignore[bad-argument-type]
        self.model.to(device)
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
