#!/usr/bin/env bash
# Usage: bash scripts/screen_worker.sh GPU BACKEND [BACKEND ...]
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source scripts/server_env.sh
GPU="$1"; shift
export CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4
DIR="${LAUNCH_DIR:-results/launch_20261101}"
RUN_SEED="${RUN_SEED:-0}"
mkdir -p "$DIR"
exec 9>"$DIR/gpu${GPU}.lock"
flock -n 9 || exit 1
trap 'rc=$?; if [[ "$rc" != 0 ]]; then echo "$(date -Is) gpu=$GPU rc=$rc" >> "$DIR/failed_jobs.log"; fi' EXIT
for backend in "$@"; do
  run="${backend}_1536_b2_30ep_s${RUN_SEED}"
  out="$ROOT/results/$run"
  if [[ -f "$out/status.json" ]] && python -c 'import json,sys;sys.exit(json.load(open(sys.argv[1])).get("status")!="SUCCESS")' "$out/status.json"; then
    echo "SKIP SUCCESS $run"; continue
  fi
  echo "$(date -Is) START $run gpu$GPU"
  python -m lumen_mamba.train --config "configs/${backend}.json" \
    --data /mnt/data8tb/huydq/datasets/bosch/data_tune.yaml \
    --weights /mnt/data8tb/huydq/projects/tinylight-mamba/yolo26n.pt \
    --output "$out" --device 0 --epochs 30 --imgsz 1536 --batch 2 --seed "$RUN_SEED" --workers 0 \
    > "$DIR/${run}.train.log" 2>&1
  echo "$(date -Is) TRAIN DONE $run"
  TINY_ROOT=/mnt/data8tb/huydq/projects/tinylight-mamba \
  DATA=/mnt/data8tb/huydq/datasets/bosch/data_tune.yaml \
  WEIGHTS="$out/weights/best.pt" OUTPUT="$out/val_shared" SEED="$RUN_SEED" \
    bash scripts/score_shared.sh > "$DIR/${run}.eval.log" 2>&1
  echo "$(date -Is) COMPLETE $run"
done
