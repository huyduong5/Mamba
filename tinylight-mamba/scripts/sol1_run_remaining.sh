#!/usr/bin/env bash
# Launch plan remaining ON sol1 (run after SSH into the server, or via ssh 'bash -s').
# Does NOT touch results/b0/*.
#
#   ssh -p 8000 huydq@sol1.swin.edu.vn 'bash -s' < scripts/sol1_run_remaining.sh
# Or on server:
#   bash scripts/sol1_run_remaining.sh
set -euo pipefail

PROJ="${PROJ:-/mnt/data8tb/huydq/projects/tinylight-mamba}"
cd "$PROJ"

# shellcheck disable=SC1091
source /mnt/data8tb/huydq/miniconda3/etc/profile.d/conda.sh
conda activate tinylight-mamba
export PYTHONPATH="${PROJ}/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export DEVICE="${DEVICE:-0}"
export IMGSZ="${IMGSZ:-1280}"
export EPOCHS_LOSS="${EPOCHS_LOSS:-30}"
export BUCKET_MAX="${BUCKET_MAX:-200}"

mkdir -p results/plan_runs
TS="$(date +%Y%m%d_%H%M%S)"
LOG="results/plan_runs/sol1_${TS}.log"

echo "[sol1_run] log=${LOG} device=${DEVICE} cuda_vis=${CUDA_VISIBLE_DEVICES}"
nohup bash scripts/run_plan_remaining.sh sol1 >"${LOG}" 2>&1 &
PID=$!
echo "PID=${PID}"
echo "${PID}" > "results/plan_runs/sol1_${TS}.pid"
sleep 2
if kill -0 "${PID}" 2>/dev/null; then
  echo "[sol1_run] started OK — tail -f ${PROJ}/${LOG}"
  head -20 "${LOG}" || true
else
  echo "[sol1_run] FAILED to stay up — last log:"
  tail -50 "${LOG}" || true
  exit 1
fi
