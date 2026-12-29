"""Start a new optimization schedule from a local Track B export."""
import json
import math
from pathlib import Path

from transformers import TrainerCallback


def load_export(run: Path):
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

    path = run / "best_model"
    baseline = json.loads((run / "final_metrics.json").read_text())["eval_metrics"]["val_macro_wer"]
    if not math.isfinite(baseline) or baseline <= 0:
        raise ValueError("Invalid source validation WER")
    processor = Wav2Vec2BertProcessor.from_pretrained(path, local_files_only=True)
    model, info = Wav2Vec2BertForCTC.from_pretrained(
        path, local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"Incomplete export {path}: {key}={info[key]}")
    if (model.config.vocab_size != len(processor.tokenizer)
            or model.config.pad_token_id != processor.tokenizer.pad_token_id):
        raise ValueError("Exported tokenizer and CTC head disagree")
    print(f"[extension] Loaded {path}, baseline macro validation WER {baseline:.4%}")
    return processor, model, baseline


class ValidationStop(TrainerCallback):
    """Count checks since beating the parent or any better B2 score, including on resume."""
    def __init__(self, baseline, patience):
        self.baseline = baseline
        self.patience = patience

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        # DualSourceTrainer logs each evaluation before dispatching callbacks.
        best, stale = self.baseline, 0
        for row in state.log_history:
            if "val_macro_wer" not in row:
                continue
            score = row["val_macro_wer"]
            if score < best:
                best, stale = score, 0
            else:
                stale += 1
        print(f"[extension] step={state.global_step} WER={metrics['val_macro_wer']:.4%} "
              f"best including parent={best:.4%} stale={stale}/{self.patience}")
        if stale >= self.patience:
            control.should_training_stop = True
