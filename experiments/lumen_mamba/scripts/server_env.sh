#!/usr/bin/env bash
# Source this file on sol1; does not install or upgrade dependencies.
source /mnt/data8tb/huydq/miniconda3/etc/profile.d/conda.sh
conda activate tinylight-mamba
export CC="${CC:-/usr/bin/gcc-12}"
LUMEN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$LUMEN_ROOT/src:${PYTHONPATH:-}"
export YOLO_AUTOINSTALL=false
