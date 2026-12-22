#!/usr/bin/env bash
set -euo pipefail

export OROMO_WORKSPACE="${OROMO_WORKSPACE:-./workspace}"
export HF_HOME="${HF_HOME:-${OROMO_WORKSPACE}/hf_cache}"
mkdir -p "${OROMO_WORKSPACE}" "${HF_HOME}"

NUM_GPUS="${NUM_GPUS:-2}"
echo "[track_b] Launching torchrun (--nproc_per_node=${NUM_GPUS}) with args: $*"
torchrun --nproc_per_node="${NUM_GPUS}" -m src.training.train_ctc \
  --config configs/track_b_w2vbert2.yaml "$@"
