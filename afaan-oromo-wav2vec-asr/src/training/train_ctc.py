"""Config-driven DDP CTC trainer shared by Track A (MMS-1B) and Track B (w2v-BERT 2.0).

Compatible with both transformers 4.x and 5.x (handles ``eval_strategy``,
``warmup_steps`` vs ``warmup_ratio``, ``group_by_length`` removal in 5.x,
``processing_class``, and ``eval_`` prefixing in ``_determine_best_metric``).
"""

from __future__ import annotations

import argparse
import inspect
import io
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import soundfile as sf
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.collator import DataCollatorCTCWithPadding
from src.models.factory import build_processor_and_model, detect_gpu_vram_gb
from src.training.metrics import build_compute_metrics


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return cfg


def resolve_workspace(cfg: dict[str, Any]) -> Path:
    env_ws = os.environ.get("OROMO_WORKSPACE")
    if env_ws:
        return Path(env_ws).expanduser().resolve()
    raw = str(cfg.get("storage_root", "./workspace"))
    if raw.startswith("${"):
        return Path("./workspace").resolve()
    return Path(raw).expanduser().resolve()


def pick_precision_flags() -> tuple[bool, bool]:
    """Return ``(bf16, fp16)`` based on CUDA compute capability."""
    if not torch.cuda.is_available():
        return False, False
    major, _minor = torch.cuda.get_device_capability(0)
    if major >= 8:  # Ampere+ (A100, A6000, L4, H100, RTX 30xx/40xx)
        return True, False
    return False, True


def infer_per_device_batch_size(cfg: dict[str, Any], tuning_mode: str) -> int:
    """Choose a safe per-device micro-batch size from config or detected VRAM."""
    if "per_device_train_batch_size" in cfg:
        return int(cfg["per_device_train_batch_size"])
    vram_gb = detect_gpu_vram_gb()
    if vram_gb >= 40.0:
        return 16
    if vram_gb >= 22.0:
        return 8
    if vram_gb >= 12.0:
        return 4 if tuning_mode == "full" else 8
    return 2


def _decode_audio_item(audio_item: Any, target_sr: int = 16000) -> np.ndarray:
    """Decode audio dict via array, soundfile bytes, or path (no torchcodec)."""
    if isinstance(audio_item, dict):
        if audio_item.get("array") is not None:
            arr = np.asarray(audio_item["array"], dtype=np.float32)
            sr = int(audio_item.get("sampling_rate") or target_sr)
        else:
            raw_bytes = audio_item.get("bytes")
            path = audio_item.get("path")
            if raw_bytes is None and not path:
                raise ValueError("audio dict has neither array, bytes, nor path")
            src = io.BytesIO(raw_bytes) if raw_bytes is not None else path
            arr, sr = sf.read(src, dtype="float32", always_2d=False)
            arr = np.asarray(arr, dtype=np.float32)
            sr = int(sr)
    else:
        arr = np.asarray(audio_item, dtype=np.float32)
        sr = target_sr

    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != target_sr:
        import librosa

        arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr).astype(np.float32)
    return arr


def make_on_the_fly_transform(processor: Any, *, target_sr: int = 16000):
    """Build a ``dataset.set_transform()`` function (no feature caching to disk)."""
    input_key = processor.feature_extractor.model_input_names[0]

    def transform(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        arrays = [_decode_audio_item(a, target_sr=target_sr) for a in batch["audio"]]
        extracted = processor.feature_extractor(
            arrays,
            sampling_rate=target_sr,
            return_attention_mask=True,
        )
        texts = [str(t) for t in batch["norm_text"]]
        labels = processor.tokenizer(texts).input_ids
        out: dict[str, list[Any]] = {
            input_key: extracted[input_key],
            "labels": labels,
        }
        if "attention_mask" in extracted:
            out["attention_mask"] = extracted["attention_mask"]
        return out

    return transform


def _find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.exists():
        return None
    ckpts = [
        p
        for p in output_dir.iterdir()
        if p.is_dir() and p.name.startswith("checkpoint-")
    ]
    if not ckpts:
        return None

    def step_num(path: Path) -> int:
        try:
            return int(path.name.split("-")[-1])
        except ValueError:
            return -1

    ckpts.sort(key=step_num)
    return str(ckpts[-1])


def _select_subset(ds: Any, count: int, seed: int = 42) -> Any:
    count = min(count, len(ds))
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(ds)), count))
    return ds.select(indices)


def _split_val_by_source(val_ds: Any) -> dict[str, Any]:
    sources = val_ds["source"]
    by_source: dict[str, Any] = {}
    for src in ("waxal", "sagalee"):
        idxs = [i for i, s in enumerate(sources) if str(s).lower() == src]
        if idxs:
            by_source[src] = val_ds.select(idxs)
    return by_source


def _build_training_args(kwargs: dict[str, Any], *, total_steps: int, warmup_ratio: float):
    from transformers import TrainingArguments

    sig = inspect.signature(TrainingArguments.__init__).parameters

    # transformers 4.x vs 5.x eval strategy name
    if "eval_strategy" in sig and "evaluation_strategy" in kwargs:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    elif "evaluation_strategy" in sig and "eval_strategy" in kwargs:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")

    # transformers 5.x replaced warmup_ratio with warmup_steps (int or float)
    if "warmup_ratio" in sig:
        kwargs["warmup_ratio"] = warmup_ratio
    elif "warmup_steps" in sig:
        kwargs["warmup_steps"] = max(1, int(round(total_steps * warmup_ratio)))

    filtered = {k: v for k, v in kwargs.items() if k in sig}
    return TrainingArguments(**filtered)


def build_dual_source_trainer_cls():
    """Return a Trainer subclass that evaluates WAXAL & Sagalee separately.

    Emits ``eval_val_waxal_wer``, ``eval_val_sagalee_wer``, ``eval_val_macro_wer``
    (matching ``metric_for_best_model="val_macro_wer"`` because HF Trainer's
    ``_determine_best_metric`` prepends ``eval_``) plus ``val_waxal_wer``,
    ``val_sagalee_wer``, and ``val_macro_wer`` for readability.
    """
    from transformers import Trainer

    class DualSourceCTCTrainer(Trainer):
        """Logs val_waxal_wer, val_sagalee_wer, and macro val_macro_wer."""

        def __init__(
            self,
            *args,
            eval_by_source: dict[str, Any] | None = None,
            train_lengths: list[int] | None = None,
            use_group_by_length: bool = True,
            **kwargs,
        ):
            super().__init__(*args, **kwargs)
            self.eval_by_source = eval_by_source or {}
            self._train_lengths = train_lengths
            self._use_group_by_length = bool(use_group_by_length)

        def _get_train_sampler(self, train_dataset=None):
            if self._use_group_by_length and self._train_lengths is not None:
                from transformers.trainer_pt_utils import LengthGroupedSampler

                ds = train_dataset or self.train_dataset
                if len(self._train_lengths) == len(ds):
                    return LengthGroupedSampler(
                        self.args.train_batch_size * self.args.gradient_accumulation_steps,
                        dataset=ds,
                        lengths=self._train_lengths,
                    )
            return super()._get_train_sampler(train_dataset)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            if eval_dataset is not None or not self.eval_by_source:
                return super().evaluate(
                    eval_dataset=eval_dataset,
                    ignore_keys=ignore_keys,
                    metric_key_prefix=metric_key_prefix,
                )

            self._memory_tracker.start()
            metrics: dict[str, float] = {}
            source_wers: list[float] = []
            source_cers: list[float] = []
            source_losses: list[float] = []

            for source_name, src_ds in self.eval_by_source.items():
                dataloader = self.get_eval_dataloader(src_ds)
                output = self.evaluation_loop(
                    dataloader,
                    description=f"Eval ({source_name})",
                    prediction_loss_only=None,
                    ignore_keys=ignore_keys,
                    metric_key_prefix=f"val_{source_name}",
                )
                src_m = output.metrics
                wer_k = f"val_{source_name}_wer"
                cer_k = f"val_{source_name}_cer"
                loss_k = f"val_{source_name}_loss"
                if wer_k in src_m:
                    val_w = float(src_m[wer_k])
                    metrics[wer_k] = val_w
                    metrics[f"{metric_key_prefix}_{wer_k}"] = val_w
                    source_wers.append(val_w)
                if cer_k in src_m:
                    val_c = float(src_m[cer_k])
                    metrics[cer_k] = val_c
                    metrics[f"{metric_key_prefix}_{cer_k}"] = val_c
                    source_cers.append(val_c)
                if loss_k in src_m:
                    val_l = float(src_m[loss_k])
                    metrics[loss_k] = val_l
                    source_losses.append(val_l)

            if source_wers:
                macro_wer = float(sum(source_wers) / len(source_wers))
                metrics["val_macro_wer"] = macro_wer
                metrics[f"{metric_key_prefix}_val_macro_wer"] = macro_wer
            if source_cers:
                macro_cer = float(sum(source_cers) / len(source_cers))
                metrics["val_macro_cer"] = macro_cer
                metrics[f"{metric_key_prefix}_val_macro_cer"] = macro_cer
            if source_losses:
                metrics[f"{metric_key_prefix}_loss"] = float(
                    sum(source_losses) / len(source_losses)
                )

            self.log(metrics)
            self.control = self.callback_handler.on_evaluate(
                self.args, self.state, self.control, metrics
            )
            self._memory_tracker.stop_and_update_metrics(metrics)
            return metrics

    return DualSourceCTCTrainer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Track A or Track B CTC model.")
    parser.add_argument("--config", required=True, help="Path to track YAML config.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 100-train / 20-val / 150-step overfit check.",
    )
    parser.add_argument(
        "--pilot-ratio",
        type=float,
        default=None,
        help="Train on a deterministic fraction of combined_train (e.g., 0.1).",
    )
    parser.add_argument(
        "--resume",
        default="none",
        help="Checkpoint resume mode: 'auto', 'none', or explicit checkpoint path.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override checkpoint output directory.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional override for max training steps.",
    )
    parser.add_argument(
        "--per-device-batch-size",
        type=int,
        default=None,
        help="Override per-device train batch size.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from datasets import load_from_disk
    from transformers import Trainer

    args = parse_args(argv)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    cfg = load_yaml_config(args.config)
    workspace = resolve_workspace(cfg)
    hf_home = os.environ.get("HF_HOME", str(workspace / "hf_cache"))
    os.environ["HF_HOME"] = str(Path(hf_home).expanduser().resolve())

    run_name = str(cfg.get("run_name", Path(args.config).stem))
    arrow_root = workspace / "processed_arrow"
    train_path = arrow_root / "combined_train"
    val_path = arrow_root / "stratified_val_2k"
    tokenizer_dir = arrow_root / "tokenizer"

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else workspace / "checkpoints" / run_name
    )
    if args.smoke_test and args.output_dir is None:
        output_dir = workspace / "checkpoints" / f"{run_name}_smoke"
    parent = cfg.get("initialize_from_run")
    if parent:
        source = (workspace / "checkpoints" / parent).resolve()
        if args.output_dir or args.pilot_ratio is not None:
            raise ValueError("Use the dedicated extension directory and full dataset or --smoke-test")
        if output_dir.resolve().is_relative_to(source):
            raise ValueError("Extension cannot write inside its parent run")
        if args.resume not in ("none", "auto"):
            raise ValueError("Use --resume auto for interrupted extension runs")
        if output_dir.exists() and any(output_dir.iterdir()):
            if args.resume != "auto" or not _find_latest_checkpoint(output_dir):
                raise FileExistsError(f"{output_dir} already exists. Resume a saved B2 checkpoint with --resume auto.")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[train] run_name={run_name} workspace={workspace}")
    print(f"[train] HF_HOME={os.environ['HF_HOME']} output_dir={output_dir}")

    if parent:
        from src.training.extension import load_export
        processor, model, baseline = load_export(source)
        tuning_mode = "full"
    else:
        processor, model, tuning_mode = build_processor_and_model(cfg, tokenizer_dir)

    train_ds = load_from_disk(str(train_path))
    val_ds = load_from_disk(str(val_path))

    # Audio is stored as {bytes, path} WAV structs; decode lazily via soundfile
    # in transform_fn (zero torchcodec dependency).

    if args.smoke_test:
        train_ds = _select_subset(train_ds, 100, seed=42)
        val_ds = _select_subset(val_ds, 20, seed=42)
        print(f"[train] SMOKE TEST mode: train={len(train_ds)}, val={len(val_ds)}")
    elif args.pilot_ratio is not None:
        if not (0.0 < args.pilot_ratio <= 1.0):
            raise ValueError("--pilot-ratio must be in (0, 1]")
        n_pilot = max(1, int(len(train_ds) * args.pilot_ratio))
        train_ds = _select_subset(train_ds, n_pilot, seed=42)
        print(f"[train] PILOT mode ({args.pilot_ratio:.2%}): train={len(train_ds)}")

    # Pre-read duration_s as integer milliseconds for LengthGroupedSampler
    # BEFORE set_transform hides the raw columns.
    use_group_by_length = bool(cfg.get("group_by_length", True))
    train_lengths = (
        [max(1, int(round(float(x) * 1000))) for x in train_ds["duration_s"]]
        if use_group_by_length and "duration_s" in train_ds.column_names
        else None
    )
    eval_by_source = _split_val_by_source(val_ds)
    if parent and not args.smoke_test and set(eval_by_source) != {"waxal", "sagalee"}:
        raise ValueError("B2 requires both validation sources")
    transform_fn = make_on_the_fly_transform(processor, target_sr=16000)
    train_ds.set_transform(transform_fn)
    val_ds.set_transform(transform_fn)
    for src_ds in eval_by_source.values():
        src_ds.set_transform(transform_fn)

    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    per_device_bs = (
        int(args.per_device_batch_size)
        if args.per_device_batch_size
        else infer_per_device_batch_size(cfg, tuning_mode)
    )
    if args.smoke_test:
        per_device_bs = min(per_device_bs, 4)

    effective_bs = int(cfg.get("effective_batch_size", 64))
    grad_accum = max(1, math.ceil(effective_bs / (per_device_bs * world_size)))
    if args.smoke_test:
        grad_accum = 1

    if tuning_mode == "adapter":
        lr = float(cfg.get("lr_adapter", 5.0e-4))
    else:
        lr = float(cfg.get("lr_full", 4.0e-5))

    bf16, fp16 = pick_precision_flags()
    num_epochs = float(cfg.get("epochs", 12))
    steps_per_epoch = max(1, math.ceil(len(train_ds) / (per_device_bs * world_size * grad_accum)))
    max_steps = args.max_steps if args.max_steps is not None else (150 if args.smoke_test else -1)
    total_steps = max_steps if max_steps > 0 else int(math.ceil(steps_per_epoch * num_epochs))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.1))

    eval_steps = 50 if args.smoke_test else int(cfg.get("eval_steps", 1000))
    save_steps = 50 if args.smoke_test else int(cfg.get("save_steps", 1000))
    logging_steps = 10 if args.smoke_test else 50

    print(
        f"[train] model_type={cfg['model_type']} tuning_mode={tuning_mode} "
        f"lr={lr} per_device_bs={per_device_bs} world_size={world_size} "
        f"grad_accum={grad_accum} bf16={bf16} fp16={fp16} "
        f"max_steps={max_steps} total_steps={total_steps} warmup_ratio={warmup_ratio}"
    )

    training_args_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "run_name": run_name,
        "per_device_train_batch_size": per_device_bs,
        "per_device_eval_batch_size": max(1, per_device_bs),
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "num_train_epochs": num_epochs,
        "max_steps": max_steps,
        "eval_strategy": "steps",
        "eval_steps": eval_steps,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": int(cfg.get("save_total_limit", 3)),
        "logging_steps": logging_steps,
        "bf16": bf16,
        "fp16": fp16,
        "dataloader_num_workers": 0 if args.smoke_test else 4,
        "remove_unused_columns": False,
        "load_best_model_at_end": True,
        "metric_for_best_model": "val_macro_wer",
        "greater_is_better": False,
        "report_to": "none",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "ddp_find_unused_parameters": False if tuning_mode == "full" else True,
    }
    training_args = _build_training_args(
        training_args_kwargs,
        total_steps=total_steps,
        warmup_ratio=warmup_ratio,
    )

    data_collator = DataCollatorCTCWithPadding(processor=processor, padding=True)
    compute_metrics = build_compute_metrics(processor)

    trainer_cls = build_dual_source_trainer_cls()
    trainer_sig = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "eval_by_source": eval_by_source,
        "train_lengths": train_lengths,
        "use_group_by_length": use_group_by_length,
    }
    if parent and not args.smoke_test:
        from src.training.extension import ValidationStop
        trainer_kwargs["callbacks"] = [ValidationStop(baseline, int(cfg["early_stopping_patience"]))]
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = processor
    else:
        trainer_kwargs["tokenizer"] = processor.feature_extractor

    trainer = trainer_cls(**trainer_kwargs)

    resume_arg: str | bool | None = None
    if args.resume == "auto":
        resume_arg = _find_latest_checkpoint(output_dir)
        if resume_arg:
            print(f"[train] Resuming from latest checkpoint: {resume_arg}")
    elif args.resume and args.resume.lower() != "none":
        resume_arg = args.resume

    train_result = trainer.train(resume_from_checkpoint=resume_arg)

    best_dir = output_dir / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_dir))
    processor.save_pretrained(str(best_dir))

    history_path = output_dir / "training_log_history.json"
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump(trainer.state.log_history, fh, indent=2)
        fh.write("\n")

    if parent and not args.smoke_test:
        trainer.remove_callback(ValidationStop)
    final_metrics = trainer.evaluate()
    metrics_path = output_dir / "final_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "run_name": run_name,
                "tuning_mode": tuning_mode,
                "train_metrics": dict(train_result.metrics),
                "eval_metrics": {
                    k: float(v)
                    for k, v in final_metrics.items()
                    if isinstance(v, (int, float))
                },
            },
            fh,
            indent=2,
        )
        fh.write("\n")

    print(f"[train] Done. Best model saved to {best_dir}")
    print(f"[train] Final metrics: {final_metrics}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
