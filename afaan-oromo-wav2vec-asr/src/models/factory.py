"""Model and processor factory for Track A (wav2vec2) and Track B (w2v-bert)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def detect_gpu_vram_gb() -> float:
    """Return the minimum per-GPU VRAM in GiB across visible CUDA devices (0 if CPU)."""
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return 0.0
    vrams = [
        torch.cuda.get_device_properties(i).total_memory / (1024**3)
        for i in range(torch.cuda.device_count())
    ]
    return float(min(vrams))


def resolve_tuning_mode(cfg: dict[str, Any]) -> str:
    """Resolve ``tuning_mode`` (``auto`` | ``full`` | ``adapter``) for Track A."""
    requested = str(cfg.get("tuning_mode", "auto")).lower()
    if requested in ("full", "adapter"):
        return requested
    if requested != "auto":
        raise ValueError(
            f"Unknown tuning_mode {requested!r}; expected 'auto', 'full', or 'adapter'"
        )
    vram_gb = detect_gpu_vram_gb()
    if vram_gb >= 22.0:
        print(f"[factory] Detected {vram_gb:.1f} GiB VRAM (>= 22 GiB) -> tuning_mode='full'")
        return "full"
    print(f"[factory] Detected {vram_gb:.1f} GiB VRAM (< 22 GiB) -> tuning_mode='adapter'")
    return "adapter"


def _set_common_ctc_config(model: Any, tokenizer: Any, cfg: dict[str, Any]) -> None:
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.vocab_size = len(tokenizer)
    model.config.ctc_loss_reduction = "mean"
    model.config.ctc_zero_infinity = bool(cfg.get("ctc_zero_infinity", True))


def build_processor_and_model(
    cfg: dict[str, Any],
    tokenizer_dir: str | Path,
    *,
    checkpoint_dir: str | Path | None = None,
) -> tuple[Any, Any, str]:
    """Instantiate processor + CTC model for Track A or Track B.

    Returns ``(processor, model, resolved_tuning_mode)``.
    When ``checkpoint_dir`` is provided, model weights are loaded from it
    (used for decoding/evaluation) while keeping the same processor setup.
    """
    from transformers import (
        SeamlessM4TFeatureExtractor,
        Wav2Vec2BertForCTC,
        Wav2Vec2BertProcessor,
        Wav2Vec2CTCTokenizer,
        Wav2Vec2FeatureExtractor,
        Wav2Vec2ForCTC,
        Wav2Vec2Processor,
    )

    tokenizer_path = Path(tokenizer_dir).expanduser().resolve()
    tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(str(tokenizer_path))

    model_type = str(cfg["model_type"]).lower()
    model_name = str(cfg["model_name"])
    load_target = str(checkpoint_dir) if checkpoint_dir else model_name

    if model_type == "wav2vec2":
        feature_extractor = Wav2Vec2FeatureExtractor(
            feature_size=1,
            sampling_rate=16000,
            padding_value=0.0,
            do_normalize=True,
            return_attention_mask=True,
        )
        processor = Wav2Vec2Processor(
            feature_extractor=feature_extractor,
            tokenizer=tokenizer,
        )
        resolved_mode = resolve_tuning_mode(cfg)
        model = Wav2Vec2ForCTC.from_pretrained(
            load_target,
            attention_dropout=float(cfg.get("attention_dropout", 0.0)),
            hidden_dropout=float(cfg.get("hidden_dropout", 0.0)),
            feat_proj_dropout=float(cfg.get("feat_proj_dropout", 0.0)),
            mask_time_prob=float(cfg.get("mask_time_prob", 0.05)),
            layerdrop=float(cfg.get("layerdrop", 0.0)),
            ctc_loss_reduction="mean",
            ctc_zero_infinity=bool(cfg.get("ctc_zero_infinity", True)),
            pad_token_id=tokenizer.pad_token_id,
            vocab_size=len(tokenizer),
            ignore_mismatched_sizes=True,
        )
        _set_common_ctc_config(model, tokenizer, cfg)
        if checkpoint_dir is None:
            if resolved_mode == "full":
                model.freeze_feature_encoder()
            else:
                if hasattr(model, "init_adapter_layers"):
                    model.init_adapter_layers()
                if hasattr(model, "freeze_base_model"):
                    model.freeze_base_model()
                elif hasattr(model, "freeze_feature_encoder"):
                    model.freeze_feature_encoder()
                # Ensure adapter + lm_head remain trainable
                for name, param in model.named_parameters():
                    if "adapter" in name or "lm_head" in name:
                        param.requires_grad = True
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        return processor, model, resolved_mode

    if model_type == "w2v_bert":
        fe_source = model_name
        feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(fe_source)
        processor = Wav2Vec2BertProcessor(
            feature_extractor=feature_extractor,
            tokenizer=tokenizer,
        )
        add_adapter = bool(cfg.get("add_adapter", True))
        resolved_mode = "full"
        model = Wav2Vec2BertForCTC.from_pretrained(
            load_target,
            attention_dropout=float(cfg.get("attention_dropout", 0.0)),
            hidden_dropout=float(cfg.get("hidden_dropout", 0.0)),
            feat_proj_dropout=float(cfg.get("feat_proj_dropout", 0.0)),
            mask_time_prob=float(cfg.get("mask_time_prob", 0.05)),
            layerdrop=float(cfg.get("layerdrop", 0.0)),
            ctc_loss_reduction="mean",
            ctc_zero_infinity=bool(cfg.get("ctc_zero_infinity", True)),
            pad_token_id=tokenizer.pad_token_id,
            vocab_size=len(tokenizer),
            add_adapter=add_adapter,
            ignore_mismatched_sizes=True,
        )
        _set_common_ctc_config(model, tokenizer, cfg)
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        return processor, model, resolved_mode

    raise ValueError(
        f"Unsupported model_type {model_type!r}; expected 'wav2vec2' or 'w2v_bert'"
    )
