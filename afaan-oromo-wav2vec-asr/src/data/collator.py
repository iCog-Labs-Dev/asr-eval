"""Polymorphic CTC data collator shared by Track A (wav2vec2) and Track B (w2v-bert).

Reads ``processor.feature_extractor.model_input_names[0]`` so it automatically
pads ``input_values`` for ``Wav2Vec2Processor`` and ``input_features`` for
``Wav2Vec2BertProcessor``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class DataCollatorCTCWithPadding:
    """Pad audio inputs, optional attention masks, and CTC label sequences."""

    processor: Any
    padding: bool | str = True
    pad_to_multiple_of: int | None = None
    pad_to_multiple_of_labels: int | None = None

    @property
    def input_key(self) -> str:
        """Return ``input_values`` (Track A) or ``input_features`` (Track B)."""
        names = getattr(self.processor.feature_extractor, "model_input_names", None)
        if names:
            return str(names[0])
        return "input_values"

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_key = self.input_key
        input_features: list[dict[str, Any]] = []
        label_features: list[dict[str, Any]] = []

        for feature in features:
            item: dict[str, Any] = {input_key: feature[input_key]}
            if "attention_mask" in feature and feature["attention_mask"] is not None:
                item["attention_mask"] = feature["attention_mask"]
            input_features.append(item)
            label_features.append({"input_ids": feature["labels"]})

        batch = self.processor.feature_extractor.pad(
            input_features,
            padding=self.padding,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        # Keep attention_mask as int64/long when present; drop if all ones only
        # when the underlying feature extractor did not produce one.
        if "attention_mask" in batch:
            batch["attention_mask"] = batch["attention_mask"].to(dtype=torch.long)

        labels_batch = self.processor.tokenizer.pad(
            label_features,
            padding=self.padding,
            pad_to_multiple_of=self.pad_to_multiple_of_labels,
            return_tensors="pt",
        )

        # Mask padding positions with -100 so PyTorch CTCLoss ignores them.
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1), -100
        )
        batch["labels"] = labels
        return batch
