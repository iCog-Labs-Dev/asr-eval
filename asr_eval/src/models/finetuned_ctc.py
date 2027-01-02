"""Local Phase B exports. Keep these out of Phase A's automatic model list."""
from pathlib import Path

import numpy as np
import torch

from models.base import BaseASRAdapter

ORIGINAL_TRACKS = ("mms-ft", "w2vbert-ft")
EXTENDED = "w2vbert-ft-ext"
TRACKS = {
    "mms-ft": "track_a_mms1b",
    "w2vbert-ft": "track_b_w2vbert2",
    EXTENDED: "track_b2_w2vbert2_extended",
}


def checkpoint_path(workspace: Path, alias: str) -> Path:
    return workspace / "checkpoints" / TRACKS[alias] / "best_model"


def architecture(alias: str) -> str:
    return "w2vbert-ft" if alias == EXTENDED else alias


def load_processor(alias: str, path: Path):
    from transformers import Wav2Vec2BertProcessor, Wav2Vec2Processor

    cls = {"mms-ft": Wav2Vec2Processor, "w2vbert-ft": Wav2Vec2BertProcessor}[architecture(alias)]
    return cls.from_pretrained(path, local_files_only=True)


class FineTunedCTCAdapter(BaseASRAdapter):
    def __init__(self, alias: str, path: Path, device: str):
        from transformers import Wav2Vec2BertForCTC, Wav2Vec2ForCTC

        self.processor = load_processor(alias, path)
        cls = {"mms-ft": Wav2Vec2ForCTC, "w2vbert-ft": Wav2Vec2BertForCTC}[architecture(alias)]
        self.model = cls.from_pretrained(path, local_files_only=True, use_safetensors=True)
        tokenizer = self.processor.tokenizer
        if (self.model.config.vocab_size != len(tokenizer)
                or self.model.config.pad_token_id != tokenizer.pad_token_id):
            raise ValueError(f"Incompatible CTC vocabulary or blank token in {path}")
        self.device = device
        self.model.to(device).eval()

    def transcribe(self, batch_audio: list[np.ndarray]) -> list[str]:
        if not batch_audio:
            return []
        return self.decode_batch(self.prepare_batch(batch_audio))[0]

    def prepare_batch(self, batch_audio):
        return self.processor(
            audio=batch_audio, sampling_rate=16000, padding=True,
            return_attention_mask=True, return_tensors="pt",
        ).to(self.device)

    @torch.inference_mode()
    def decode_batch(self, inputs, *, audit=False):
        """Optionally decode all frames before masking, using the same forward pass."""
        ids = self.model(**inputs).logits.argmax(dim=-1)
        # The two encoders downsample at different rates. Exclude padded logits.
        lengths = self.model._get_feat_extract_output_lengths(inputs.attention_mask.sum(-1))
        unmasked = self.processor.batch_decode(ids.cpu().tolist()) if audit else None
        ids.masked_fill_(
            torch.arange(ids.shape[1], device=ids.device) >= lengths[:, None],
            self.processor.tokenizer.pad_token_id,
        )
        # Keep blanks until CTC grouping so adjacent doubled letters survive.
        return self.processor.batch_decode(ids.cpu().tolist()), unmasked
