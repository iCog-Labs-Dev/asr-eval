#!/usr/bin/env bash
set -euo pipefail

export OROMO_WORKSPACE="${OROMO_WORKSPACE:-./workspace}"
export HF_HOME="${HF_HOME:-${OROMO_WORKSPACE}/hf_cache}"

WAXAL_TEST="${WAXAL_TEST:-../asr_eval/data/manifests/waxal_test_manifest_v2.jsonl}"
SAGALEE_TEST="${SAGALEE_TEST:-../asr_eval/data/manifests/sagalee_test_manifest_v2.jsonl}"
PRED_DIR="${OROMO_WORKSPACE}/predictions"
mkdir -p "${PRED_DIR}"

TRACK_A_CKPT="${OROMO_WORKSPACE}/checkpoints/track_a_mms1b/best_model"
TRACK_B_CKPT="${OROMO_WORKSPACE}/checkpoints/track_b_w2vbert2/best_model"

ARGS_EXPORT=(--output-dir "${PRED_DIR}" --waxal-manifest "${WAXAL_TEST}" --sagalee-manifest "${SAGALEE_TEST}")

if [[ -d "${TRACK_A_CKPT}" ]]; then
  echo "[eval] Decoding Track A (MMS-1B) on WAXAL and Sagalee test sets..."
  python3 -m src.evaluation.decode \
    --track-config configs/track_a_mms1b.yaml \
    --checkpoint-dir "${TRACK_A_CKPT}" \
    --test-dataset "${WAXAL_TEST}" \
    --output-jsonl "${PRED_DIR}/track_a_waxal.jsonl"
  python3 -m src.evaluation.decode \
    --track-config configs/track_a_mms1b.yaml \
    --checkpoint-dir "${TRACK_A_CKPT}" \
    --test-dataset "${SAGALEE_TEST}" \
    --output-jsonl "${PRED_DIR}/track_a_sagalee.jsonl"
  ARGS_EXPORT+=(--track-a-waxal "${PRED_DIR}/track_a_waxal.jsonl" --track-a-sagalee "${PRED_DIR}/track_a_sagalee.jsonl")
else
  echo "[eval] Skipping Track A (checkpoint not found: ${TRACK_A_CKPT})"
fi

if [[ -d "${TRACK_B_CKPT}" ]]; then
  echo "[eval] Decoding Track B (w2v-BERT 2.0) on WAXAL and Sagalee test sets..."
  python3 -m src.evaluation.decode \
    --track-config configs/track_b_w2vbert2.yaml \
    --checkpoint-dir "${TRACK_B_CKPT}" \
    --test-dataset "${WAXAL_TEST}" \
    --output-jsonl "${PRED_DIR}/track_b_waxal.jsonl"
  python3 -m src.evaluation.decode \
    --track-config configs/track_b_w2vbert2.yaml \
    --checkpoint-dir "${TRACK_B_CKPT}" \
    --test-dataset "${SAGALEE_TEST}" \
    --output-jsonl "${PRED_DIR}/track_b_sagalee.jsonl"
  ARGS_EXPORT+=(--track-b-waxal "${PRED_DIR}/track_b_waxal.jsonl" --track-b-sagalee "${PRED_DIR}/track_b_sagalee.jsonl")
else
  echo "[eval] Skipping Track B (checkpoint not found: ${TRACK_B_CKPT})"
fi

echo "[eval] Validating predictions and generating comparison table..."
python3 -m src.evaluation.export_to_eval "${ARGS_EXPORT[@]}"
