#!/usr/bin/env bash
# Build the official Mamba-YOLO (HZAI-ZJNU/Mamba-YOLO, Ultralytics fork 8.2.29) in its own
# conda env on sol1, following its README: python 3.11, torch 2.3.0 (CUDA 12.1),
# selective_scan CUDA kernel, editable install of the fork.
# The fork installs as the package "ultralytics", so it must never share an env with
# tinylight-mamba (Ultralytics 8.4.175).
# No `set -u`: conda's gxx activate/deactivate hooks read unset variables.
set -eo pipefail

REPO_DIR="${MAMBA_YOLO_DIR:-/mnt/data8tb/huydq/projects/Mamba-YOLO}"
ENV_NAME="${MAMBA_YOLO_ENV:-mambayolo}"
CONDA_SH="${CONDA_SH:-/mnt/data8tb/huydq/miniconda3/etc/profile.d/conda.sh}"

if [[ ! -d "$REPO_DIR" ]]; then
  GIT_TERMINAL_PROMPT=0 git clone --depth 1 https://github.com/HZAI-ZJNU/Mamba-YOLO.git "$REPO_DIR"
fi
git -C "$REPO_DIR" log -1 --format="repo commit %H %cd"

# shellcheck disable=SC1090
source "$CONDA_SH"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -n "$ENV_NAME" -y python=3.11
fi
conda activate "$ENV_NAME"

python -c "import torch" 2>/dev/null || pip install "torch==2.3.0" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install seaborn thop timm einops ninja

# selective_scan needs an nvcc that matches torch's CUDA 12.1; take it from conda.
if ! "${CONDA_PREFIX}/bin/nvcc" --version 2>/dev/null | grep -q "release 12.1"; then
  conda install -y -c "nvidia/label/cuda-12.1.1" cuda-nvcc cuda-cudart-dev cuda-libraries-dev
fi
# sol1 has no system g++; CUDA 12.1 accepts GCC <= 12.
if [[ ! -x "${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++" ]]; then
  conda install -y -c conda-forge "gcc_linux-64=11" "gxx_linux-64=11"
fi
ln -sf "${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc" "${CONDA_PREFIX}/bin/gcc"
ln -sf "${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++" "${CONDA_PREFIX}/bin/g++"
export CC="${CONDA_PREFIX}/bin/gcc" CXX="${CONDA_PREFIX}/bin/g++"
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CONDA_PREFIX/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="8.9"   # RTX 4090
"$CUDA_HOME/bin/nvcc" --version | tail -2

cd "$REPO_DIR/selective_scan"
pip install . --no-build-isolation
cd "$REPO_DIR"
pip install -v -e . --no-deps
pip install "opencv-python-headless<4.11" "numpy<2" pyyaml requests tqdm pandas matplotlib pillow scipy psutil py-cpuinfo

python - <<'PY'
import torch, ultralytics
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.is_available())
print("ultralytics", ultralytics.__version__, ultralytics.__file__)
import selective_scan_cuda_oflex  # noqa: F401  (kernel name used by Mamba-YOLO's SS2D)
print("selective_scan kernel OK")
PY
echo "MAMBA_YOLO_ENV_READY"
