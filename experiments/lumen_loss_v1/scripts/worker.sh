#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TINY=/mnt/data8tb/huydq/projects/tinylight-mamba
LUMEN="$TINY/experiments/lumen_mamba"
cd "$ROOT"
source "$LUMEN/scripts/server_env.sh"
GPU="$1";shift
export CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4
export PYTHONPATH="$LUMEN/src:$TINY/src:${PYTHONPATH:-}"
LAUNCH="$ROOT/results/launch_20261105"
mkdir -p "$LAUNCH"
exec 9>"$LAUNCH/gpu${GPU}.lock"
flock -n 9 || exit 1
trap 'rc=$?; if [[ "$rc" != 0 ]]; then echo "$(date -Is) gpu=$GPU rc=$rc" >> "$LAUNCH/failed_jobs.log"; fi' EXIT
for SEED in "$@"; do
 RUN="baseline_nwd01_1536_b2_30ep_s${SEED}"
 OUT="$ROOT/results/$RUN"
 if [[ -e "$OUT/manifest.json" ]]; then echo "Existing run: inspect before retry $RUN";exit 1;fi
 until [[ "$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 8000 ]]; do echo "WAITING_FOR_MEMORY gpu=$GPU";sleep 30;done
 echo "$(date -Is) START $RUN"
 python -u -m lumen_mamba.train --config "$ROOT/configs/baseline_nwd01.json" \
  --data /mnt/data8tb/huydq/datasets/bosch/data_tune.yaml --weights "$TINY/yolo26n.pt" \
  --output "$OUT" --device 0 --epochs 30 --imgsz 1536 --batch 2 --seed "$SEED" --workers 0 \
  > "$LAUNCH/$RUN.train.log" 2>&1
 TINY_ROOT="$TINY" DATA=/mnt/data8tb/huydq/datasets/bosch/data_tune.yaml \
  WEIGHTS="$OUT/weights/best.pt" OUTPUT="$OUT/val_shared" SEED="$SEED" \
  bash "$LUMEN/scripts/score_shared.sh" > "$LAUNCH/$RUN.eval.log" 2>&1
 echo "$(date -Is) SUCCESS $RUN"
done
