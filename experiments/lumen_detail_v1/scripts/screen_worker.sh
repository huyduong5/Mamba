#!/usr/bin/env bash
# Trial: one fixed 30-epoch seed, followed by shared validation scoring.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source scripts/server_env.sh
GPU="$1"; BACKEND="$2"; SEED="${3:-0}"
case "$BACKEND" in local_only|detail_only) ;; *) exit 2;; esac
TINY_ROOT=/mnt/data8tb/huydq/projects/tinylight-mamba
RUN="${BACKEND}_1536_b2_30ep_s${SEED}"
OUT="$ROOT/results/$RUN"
LAUNCH="${LAUNCH_DIR:-$ROOT/results/launch_20261104}"
mkdir -p "$LAUNCH"
exec 9>"$ROOT/results/${RUN}.worker.lock"
flock -n 9 || exit 1
export CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4
export PYTHONPATH="$ROOT/src:$TINY_ROOT/src:${PYTHONPATH:-}"
trap 'rc=$?; if [[ "$rc" != 0 ]]; then echo "$(date -Is) run=$RUN gpu=$GPU rc=$rc" >> "$LAUNCH/failed_jobs.log"; fi' EXIT
if [[ -e "$OUT/manifest.json" ]]; then
  echo "Existing run: inspect before retry $OUT"; exit 1
fi
until [[ "$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 8000 ]]; do
 echo "$(date -Is) WAITING_FOR_MEMORY gpu=$GPU"; sleep 30
done
echo "$(date -Is) TRAIN START $RUN physical_gpu=$GPU"
python -u -m lumen_detail.train --config "configs/$BACKEND.json" \
 --data /mnt/data8tb/huydq/datasets/bosch/data_tune.yaml \
 --weights "$TINY_ROOT/yolo26n.pt" --output "$OUT" \
 --device 0 --epochs 30 --imgsz 1536 --batch 2 --seed "$SEED" --workers 0 \
 > "$LAUNCH/$RUN.train.log" 2>&1
echo "$(date -Is) TRAIN SUCCESS $RUN"
mkdir "$OUT/val_shared"
python "$TINY_ROOT/scripts/export_predictions.py" --model "$OUT/weights/best.pt" \
 --data-yaml /mnt/data8tb/huydq/datasets/bosch/data_tune.yaml --split val --imgsz 1536 \
 --out "$OUT/val_shared/predictions.json" > "$LAUNCH/$RUN.eval.log" 2>&1
python "$TINY_ROOT/scripts/score_predictions.py" "$OUT/val_shared/predictions.json" \
 --out "$OUT/val_shared/metrics_scorer.json" --seed "$SEED" >> "$LAUNCH/$RUN.eval.log" 2>&1
echo "$(date -Is) ALL_SUCCESS $RUN"
