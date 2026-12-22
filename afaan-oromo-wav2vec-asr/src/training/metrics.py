"""WER / CER metric helpers using jiwer."""

from __future__ import annotations

from typing import Any, Callable

import jiwer
import numpy as np


def compute_wer_cer(references: list[str], predictions: list[str]) -> dict[str, float]:
    """Compute WER and CER safely (returns 0.0 if all references are empty)."""
    valid_refs: list[str] = []
    valid_preds: list[str] = []
    for ref, pred in zip(references, predictions):
        ref_clean = (ref or "").strip()
        if ref_clean:
            valid_refs.append(ref_clean)
            valid_preds.append((pred or "").strip())
    if not valid_refs:
        return {"wer": 0.0, "cer": 0.0}
    return {
        "wer": float(jiwer.wer(valid_refs, valid_preds)),
        "cer": float(jiwer.cer(valid_refs, valid_preds)),
    }


def build_compute_metrics(processor: Any) -> Callable[[Any], dict[str, float]]:
    """Return a Hugging Face Trainer ``compute_metrics`` function."""

    def compute_metrics(pred: Any) -> dict[str, float]:
        pred_logits = pred.predictions
        if isinstance(pred_logits, tuple):
            pred_logits = pred_logits[0]
        pred_ids = np.argmax(pred_logits, axis=-1)

        label_ids = np.array(pred.label_ids, copy=True)
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.batch_decode(pred_ids)
        label_str = processor.batch_decode(label_ids, group_tokens=False)
        return compute_wer_cer(label_str, pred_str)

    return compute_metrics
