"""Sunbird Whisper-51 African Languages adapter (Sunbird/asr-whisper-51-african-languages)."""

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from models.base import BaseASRAdapter

# Documented in Sunbird/asr-whisper-51-african-languages README.md
LANGUAGE_TOKENS_WHISPER: dict[str, int] = {
    "orm": 50321,
}


class SunbirdWhisperAdapter(BaseASRAdapter):
    """Adapter for Sunbird/asr-whisper-51-african-languages using explicit decoder prefix."""

    def __init__(
        self,
        model_id: str = "Sunbird/asr-whisper-51-african-languages",
        device: str = "cpu",
        lang_code: str = "orm",
        max_new_tokens: int = 225,
    ) -> None:
        if lang_code not in LANGUAGE_TOKENS_WHISPER:
            raise ValueError(
                f"Unsupported lang_code {lang_code!r}; expected one of {sorted(LANGUAGE_TOKENS_WHISPER)}"
            )
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=self.dtype
        # pyrefly: ignore[bad-argument-type]
        ).to(device)
        self.model.eval()

        tok = self.processor.tokenizer
        sot_tok = tok.convert_tokens_to_ids("<|startoftranscript|>")
        lang_tok = LANGUAGE_TOKENS_WHISPER[lang_code]
        transcribe_tok = tok.convert_tokens_to_ids("<|transcribe|>")
        notimestamps_tok = tok.convert_tokens_to_ids("<|notimestamps|>")
        self.prefix_ids = [sot_tok, lang_tok, transcribe_tok, notimestamps_tok]

    def transcribe(self, batch_audio: list[np.ndarray]) -> list[str]:
        inputs = self.processor(
            batch_audio,
            sampling_rate=16000,
            do_normalize=True,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(self.device, dtype=self.dtype)
        decoder_input_ids = torch.tensor(
            [self.prefix_ids] * len(batch_audio),
            dtype=torch.long,
            device=self.device,
        )

        with torch.inference_mode():
            generated_ids = self.model.generate(
                input_features,
                decoder_input_ids=decoder_input_ids,
                num_beams=1,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
            )

        texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        return [t.strip() for t in texts]
