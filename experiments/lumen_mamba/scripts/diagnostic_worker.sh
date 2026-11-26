#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source scripts/server_env.sh
GPU="$1"
BACKEND="$2"
LAUNCH="$3"
TINY_ROOT=/mnt/data8tb/huydq/projects/tinylight-mamba
export CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4
export PYTHONPATH="$ROOT/src:$TINY_ROOT/src:${PYTHONPATH:-}"
mkdir -p "$LAUNCH"
exec 9>"$LAUNCH/gpu${GPU}.lock"
flock -n 9 || exit 1
trap 'rc=$?; if [[ "$rc" != 0 ]]; then echo "$(date -Is) gpu=$GPU rc=$rc" >> "$LAUNCH/failed_jobs.log"; fi' EXIT
for seed in 0 1 2; do
  run="${BACKEND}_1536_b2_30ep_s${seed}"
  for mode in full no_context no_adapter; do
    # Reserve ample memory for existing workloads; never stop other processes.
    until [[ "$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 6000 ]]; do
      echo "$(date -Is) WAITING_FOR_MEMORY gpu=$GPU"; sleep 30
    done
    echo "$(date -Is) START $run $mode gpu=$GPU"
    python scripts/diagnose_adapter.py --tiny-root "$TINY_ROOT" \
      --weights "$ROOT/results/$run/weights/best.pt" \
      --data /mnt/data8tb/huydq/datasets/bosch/data_tune.yaml \
      --output "$LAUNCH/${run}/${mode}" --seed "$seed" --intervention "$mode" \
      > "$LAUNCH/${run}_${mode}.log" 2>&1
    echo "$(date -Is) DONE $run $mode"
  done
done
echo "$(date -Is) ALL_SUCCESS gpu=$GPU"
