#!/usr/bin/env bash
set -euo pipefail

export OROMO_WORKSPACE="${OROMO_WORKSPACE:-./workspace}"
export HF_HOME="${HF_HOME:-${OROMO_WORKSPACE}/hf_cache}"
mkdir -p "${OROMO_WORKSPACE}" "${HF_HOME}"

CONFIG="${1:-configs/data_harmonize.yaml}"
shift || true

echo "[stage1] Running ingest.py with ${CONFIG} $*"
python3 -m src.data.ingest --config "${CONFIG}" "$@"

echo "[stage1] Building shared Qubee Wav2Vec2CTCTokenizer from combined_train"
python3 -m src.data.build_tokenizer --config "${CONFIG}"
