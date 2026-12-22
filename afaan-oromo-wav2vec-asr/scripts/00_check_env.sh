#!/usr/bin/env bash
set -euo pipefail

export OROMO_WORKSPACE="${OROMO_WORKSPACE:-./workspace}"
export HF_HOME="${HF_HOME:-${OROMO_WORKSPACE}/hf_cache}"
mkdir -p "${OROMO_WORKSPACE}" "${HF_HOME}"

echo "=== GPU (nvidia-smi) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "nvidia-smi not found (CPU-only node or container)"
fi

echo ""
echo "=== Disk Usage (df -h) ==="
df -h

echo ""
echo "=== CPU Info ==="
lscpu | head -n 20 || true

echo ""
echo "=== Python / PyTorch / CUDA ==="
python3 - <<'PY'
import sys
print("Python:", sys.version.replace("\n", " "))
try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA version:", torch.version.cuda)
    print("torch.cuda.device_count():", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name} ({p.total_memory / (1024**3):.1f} GiB)")
except Exception as exc:
    print("PyTorch check failed:", exc)
PY

echo ""
echo "=== Workspace Write Checks ==="
echo "OROMO_WORKSPACE=${OROMO_WORKSPACE}"
echo "HF_HOME=${HF_HOME}"
for dir in "${OROMO_WORKSPACE}" "${HF_HOME}"; do
  probe="${dir}/.write_probe_$$"
  touch "${probe}" && rm -f "${probe}"
  echo "OK: writable -> ${dir}"
done
