#!/usr/bin/env bash
# Pull worker for a shared task list. A worker claims a run only when its own GPU has
# the run's memory free, so a busy card never sits on work another card could do.
# Claims are directories (mkdir is atomic), so two workers never run the same run.
#
# Task file lines: <stage> <run> <min_free_mib>
# Usage: GPU=0 nohup bash scripts/claim_worker.sh configs/sweeps/bl_final_tasks.txt &
set -o pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TASKS="$1"
GPU="${GPU:?set GPU}"
CLAIMS="${ROOT}/results/sweeps/claims"
mkdir -p "$CLAIMS"
# shellcheck disable=SC1091
source /mnt/data8tb/huydq/miniconda3/etc/profile.d/conda.sh
conda activate tinylight-mamba
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
log() { echo "[$(date -Is)] gpu${GPU} $*"; }

free_mib() { nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }

while true; do
  pending=0; started=0
  while read -r stage run need; do
    [[ -z "$stage" || "$stage" == \#* ]] && continue
    [[ -d "${CLAIMS}/${stage}__${run}" ]] && continue
    pending=1
    if [[ "$(free_mib)" -ge "$need" ]] && mkdir "${CLAIMS}/${stage}__${run}" 2>/dev/null; then
      echo "gpu${GPU} $(date -Is)" > "${CLAIMS}/${stage}__${run}/owner"
      log "CLAIM ${stage}/${run} (need ${need} MiB)"
      python scripts/sweep.py "configs/sweeps/${stage}.yaml" --gpu "$GPU" --only "$run"
      log "END ${stage}/${run} rc=$?"
      started=1
      break
    fi
  done < "$TASKS"
  [[ "$pending" -eq 0 ]] && { log "all tasks claimed"; exit 0; }
  [[ "$started" -eq 0 ]] && sleep 300
done
