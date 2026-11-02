#!/usr/bin/env bash
# Run sweep files one after another on one GPU (sol1). Never touches the test split.
# Usage: GPU=1 nohup bash scripts/run_sweeps.sh p2_baseline p3a_lr > results/sweeps/queue.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ -f /mnt/data8tb/huydq/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck disable=SC1091
  source /mnt/data8tb/huydq/miniconda3/etc/profile.d/conda.sh
  conda activate tinylight-mamba
fi
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
GPU="${GPU:-1}"
mkdir -p results/sweeps
for stage in "$@"; do
  echo "[$(date -Is)] SWEEP ${stage} on GPU ${GPU}"
  python scripts/sweep.py "configs/sweeps/${stage}.yaml" --gpu "$GPU" \
    || echo "[$(date -Is)] SWEEP ${stage} exited with $?"
done
echo "[$(date -Is)] QUEUE DONE: $*"
