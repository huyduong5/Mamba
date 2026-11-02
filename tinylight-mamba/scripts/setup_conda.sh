#!/usr/bin/env bash
# Step-by-step conda setup for TinyLight-Mamba
# Usage:
#   bash scripts/setup_conda.sh          # local / CPU-friendly
#   bash scripts/setup_conda.sh cuda     # sol1 / GPU + mamba-ssm
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MODE="${1:-cpu}"
ENV_NAME="tinylight-mamba"

# Locate conda
if command -v conda >/dev/null 2>&1; then
  CONDA_BIN="$(command -v conda)"
elif [ -x "$HOME/miniconda3/bin/conda" ]; then
  CONDA_BIN="$HOME/miniconda3/bin/conda"
elif [ -x "$HOME/anaconda3/bin/conda" ]; then
  CONDA_BIN="$HOME/anaconda3/bin/conda"
else
  echo "ERROR: conda not found. Install Miniconda first."
  exit 1
fi

echo "=== [1/6] Using conda: $CONDA_BIN ==="
# shellcheck disable=SC1091
source "$($CONDA_BIN info --base)/etc/profile.d/conda.sh"

echo "=== [2/6] Create / update env '$ENV_NAME' (Python 3.10) ==="
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Env exists — updating from environment.yml"
  conda env update -n "$ENV_NAME" -f environment.yml --prune
else
  conda env create -f environment.yml
fi

conda activate "$ENV_NAME"
echo "Python: $(which python) ($(python -V))"

echo "=== [3/6] Install PyTorch ($MODE) ==="
if [ "$MODE" = "cuda" ]; then
  # Default CUDA 12.1 wheels; adjust if sol1 has different CUDA
  pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu121
else
  pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

echo "=== [4/6] Install Ultralytics + project (editable) ==="
pip install --upgrade "ultralytics>=8.3.0"
pip install -e ".[dev]"

if [ "$MODE" = "cuda" ]; then
  echo "=== [5/6] Install Mamba-2 engine (CUDA required) ==="
  pip install "causal-conv1d>=1.4.0" --no-build-isolation || echo "WARN: causal-conv1d failed"
  pip install "mamba-ssm>=2.2.0" --no-build-isolation || echo "WARN: mamba-ssm failed (need matching CUDA toolkit)"
else
  echo "=== [5/6] Skip mamba-ssm on CPU (SSG falls back to Identity) ==="
fi

echo "=== [6/6] Verify ==="
python - <<'PY'
import torch
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
try:
    from ultralytics import YOLO
    print("ultralytics: OK")
except Exception as e:
    print("ultralytics: FAIL", e)
try:
    from tinylight_mamba.modules.ssg import SelectiveScanGate
    g = SelectiveScanGate(d_model=64, d_state=16)
    print("SSG:", g)
except Exception as e:
    print("SSG: FAIL", e)
try:
    from mamba_ssm import Mamba2
    print("mamba_ssm: OK")
except ImportError:
    print("mamba_ssm: not installed (OK on CPU)")
PY

echo ""
echo "Done. Activate with:"
echo "  conda activate $ENV_NAME"
echo "  cd $ROOT"
echo "  export PYTHONPATH=\$PWD/src:\$PYTHONPATH"
echo "  pytest tests/ -q"
echo "  bash scripts/smoke_train.sh   # needs data/bosch + GPU for real train"
