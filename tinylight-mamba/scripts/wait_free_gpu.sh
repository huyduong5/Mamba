#!/usr/bin/env bash
# Wait until one RTX has room, then run the paper queue on it.
# Does not kill other users' jobs. A co-tenant using little compute is fine.
# The queue itself waits for ~14 GB before each train, so evals can start early.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
QUEUE="${1:-${ROOT}/scripts/run_paper_30ep.sh}"
MIN_FREE_MIB="${MIN_FREE_MIB:-3000}"
MAX_UTIL="${MAX_UTIL:-30}"
LOG="${ROOT}/results/paper_30ep_logs/continue.log"
mkdir -p "${ROOT}/results/paper_30ep_logs"

pick_gpu() {
  local i free util
  for i in 1 0; do
    free=$(nvidia-smi -i "$i" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    util=$(nvidia-smi -i "$i" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
    if [[ "$free" -ge "$MIN_FREE_MIB" && "$util" -le "$MAX_UTIL" ]]; then
      echo "$i"
      return 0
    fi
  done
  return 1
}

echo "[$(date -Is)] waiting for a GPU (free>=${MIN_FREE_MIB} MiB, util<=${MAX_UTIL}%)" | tee -a "$LOG"
while true; do
  if gpu=$(pick_gpu); then
    echo "[$(date -Is)] using GPU ${gpu} for ${QUEUE}" | tee -a "$LOG"
    CUDA_DEVICE="$gpu" bash "$QUEUE" 2>&1 | tee -a "$LOG"
    exit 0
  fi
  sleep 120
done
