# Afaan Oromo Dual-Track Wav2Vec CTC Fine-Tuning Pipeline

Reproducible Python pipeline for fine-tuning **Track A (`facebook/mms-1b`)** and **Track B (`facebook/w2v-bert-2.0`)** on the combined **WAXAL Oromo + Sagalee** training corpus using CTC, with strict zero-leakage guards against our 4,950-utterance December 2026 held-out test sets.

## Baselines to Beat (Lower is Better)

| Model | WAXAL WER (%) | Sagalee WER (%) | Notes |
| :--- | :---: | :---: | :--- |
| Ethio-ASR (`w2v-BERT 2.0`, CTC) | 24.20 | 30.92 | Best clean baseline on Sagalee; trained on WAXAL |
| Sunbird Whisper-51 (`Whisper large-v3`) | 20.64 | 34.78 | Possible WAXAL test overlap caveat |
| MMS-1B-all (`wav2vec 2.0`, CTC) | 31.87 | 39.31 | Multilingual adapter baseline |
| BuzzASR/oromo (`Whisper large-v3`) | 49.89 | 56.19 | Highest error rates |

## Environment Setup

Always point `OROMO_WORKSPACE` and `HF_HOME` to your mounted network volume (`d1`/`d2`), never your ephemeral home directory:

```bash
export OROMO_WORKSPACE=/path/to/d1_or_d2/oromo_asr_workspace
export HF_HOME="${OROMO_WORKSPACE}/hf_cache"
```

Reuse the parent repo's `.venv` (`torch 2.15`, `transformers 5.27`, `datasets 5.2`, `jiwer 4.0`, etc.). Install `accelerate` when ready for DDP training (`pip install accelerate`).

## Staged Execution Plan & Gates

### Stage 0 — Env & Storage Check
Confirm GPU VRAM, `df -h`, CUDA visibility, and writable `OROMO_WORKSPACE` / `HF_HOME`:
```bash
bash scripts/00_check_env.sh
```

### Stage 1 — Data & Tokenizer (CPU only)
Harmonize WAXAL + Sagalee to 16 kHz Arrow shards, pass the 0-leakage check against `manifests/locked_test_ids.txt` (4,950 IDs) and `manifests/excluded_test_clips.json`, and build the ~30-token Qubee `vocab.json` strictly from `combined_train`:
```bash
# Optional dry run first to verify exact column names:
python3 -m src.data.ingest --config configs/data_harmonize.yaml --dry-run-samples 50

# Full Stage 1:
bash scripts/01_prepare_dataset.sh
```

### Stage 2 — Smoke Test (1 GPU, ~15–20 min)
Overfit 100 clips for 150 steps on both tracks and verify falling CTC loss:
```bash
NUM_GPUS=1 bash scripts/02_train_track_a.sh --smoke-test
NUM_GPUS=1 bash scripts/03_train_track_b.sh --smoke-test
```

### Stage 3 — Pilot Run (2 GPUs, 10% slice)
Calibrate batch size, VRAM headroom, and throughput:
```bash
NUM_GPUS=2 bash scripts/02_train_track_a.sh --pilot-ratio 0.1
NUM_GPUS=2 bash scripts/03_train_track_b.sh --pilot-ratio 0.1
```

### Stage 4 — Full Training (2 GPUs DDP)
Train both tracks for 12 epochs on `combined_train`, selecting best checkpoints by `val_macro_wer` across `stratified_val_2k` (1,000 WAXAL + 1,000 Sagalee):
```bash
NUM_GPUS=2 bash scripts/02_train_track_a.sh --resume auto
NUM_GPUS=2 bash scripts/03_train_track_b.sh --resume auto
```

### Stage 5 — Test Eval, Optional KenLM & Report
Decode held-out test sets to raw JSONL and compare against baselines:
```bash
bash scripts/04_run_eval_bridge.sh
```
For official headline scores, pass the emitted prediction JSONLs through the untouched December 2026 baseline scorer (`../asr_eval/src/eval/eval.py`).

Optional 5-gram KenLM (built strictly from `combined_train` text):
```bash
python3 -m src.evaluation.build_kenlm
```
