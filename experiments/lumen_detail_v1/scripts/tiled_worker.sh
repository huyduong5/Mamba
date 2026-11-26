#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source scripts/server_env.sh
GPU="$1"; shift
TINY=/mnt/data8tb/huydq/projects/tinylight-mamba
export CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4
export PYTHONPATH="$TINY/experiments/lumen_mamba/src:$TINY/src:$ROOT/src:${PYTHONPATH:-}"
LAUNCH="$ROOT/results/tiled_20261105"
mkdir -p "$LAUNCH"
exec 9>"$LAUNCH/gpu${GPU}.lock"
flock -n 9 || exit 1
trap 'rc=$?; if [[ "$rc" != 0 ]]; then echo "$(date -Is) gpu=$GPU rc=$rc" >> "$LAUNCH/failed_jobs.log"; fi' EXIT
for seed in "$@"; do
 until [[ "$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 6000 ]]; do sleep 30; done
 echo "$(date -Is) START seed=$seed"
 python -u scripts/tiled_trial.py --root "$TINY" --seed "$seed" --output "$LAUNCH/seed$seed" > "$LAUNCH/seed$seed.log" 2>&1
 echo "$(date -Is) DONE seed=$seed"
done
