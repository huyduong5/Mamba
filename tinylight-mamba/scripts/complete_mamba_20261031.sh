#!/usr/bin/env bash
set -eo pipefail
cd /mnt/data8tb/huydq/projects/tinylight-mamba
GPU="$1"; SEED="$2"
export GPU BATCH=2 TRAIN_MIN_FREE_MIB=11000
DIR=results/completion_20261031
exec 9>"$DIR/gpu${GPU}.lock"
flock -n 9 || exit 1
trap 'rc=$?; if [ "$rc" -ne 0 ]; then echo "FAILED rc=$rc $(date -Is)" > "$DIR/seed${SEED}.state"; echo "$(date -Is) seed${SEED} gpu${GPU} rc=$rc" >> "$DIR/failed_jobs.log"; fi' EXIT
printf 'WAITING_FOR_GPU %s\n' "$(date -Is)" > "$DIR/seed${SEED}.state"
while true; do
  pids=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)
  free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if [[ "$free" -ge 11000 ]]; then break; fi
  echo "$(date -Is) waiting gpu${GPU}: free=${free} MiB pids=${pids}"
  sleep 60
done
printf 'RUNNING %s\n' "$(date -Is)" > "$DIR/seed${SEED}.state"
bash scripts/run_mamba_yolo.sh bl_final_mamba_t "mamba_t_100ep_s${SEED}" 1536 "$SEED" 100 val
bash scripts/run_mamba_yolo.sh bl_final_mamba_t "mamba_t_100ep_s${SEED}" 1536 "$SEED" 100 test
source /mnt/data8tb/huydq/miniconda3/etc/profile.d/conda.sh
conda activate tinylight-mamba
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
flock "$DIR/table.lock" python scripts/baseline_table.py
printf 'SUCCESS %s\n' "$(date -Is)" > "$DIR/seed${SEED}.state"
