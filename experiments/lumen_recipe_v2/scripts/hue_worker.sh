#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TINY=/mnt/data8tb/huydq/projects/tinylight-mamba
source "$TINY/experiments/lumen_mamba/scripts/server_env.sh"
GPU="$1";shift
export CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4
LOG="$ROOT/results/hue_launch_20261107"
mkdir -p "$LOG"
exec 9>"$LOG/gpu${GPU}.lock"
flock -n 9 || exit 1
trap 'rc=$?; if [[ "$rc" != 0 ]]; then echo "$(date -Is) FAILED rc=$rc" >> "$LOG/failed.log"; fi' EXIT
for SEED in "$@"; do
 OUT="$ROOT/results/hue0_1536_b2_30ep_s${SEED}"
 until [[ "$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 8000 ]];do echo WAITING_FOR_MEMORY; sleep 30;done
 echo "$(date -Is) START seed=$SEED"
 python -u "$ROOT/scripts/train_hue0.py" --seed "$SEED" > "$LOG/seed${SEED}.train.log" 2>&1
 TINY_ROOT="$TINY" DATA=/mnt/data8tb/huydq/datasets/bosch/data_tune.yaml WEIGHTS="$OUT/weights/best.pt" OUTPUT="$OUT/val_shared" SEED="$SEED" bash "$TINY/experiments/lumen_mamba/scripts/score_shared.sh" > "$LOG/seed${SEED}.eval.log" 2>&1
 echo "$(date -Is) SUCCESS seed=$SEED"
done
