#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TINY=/mnt/data8tb/huydq/projects/tinylight-mamba
source "$TINY/experiments/lumen_mamba/scripts/server_env.sh"
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4
mkdir -p "$ROOT/results"
exec 9>"$ROOT/results/worker.lock"
flock -n 9 || exit 1
python -u "$ROOT/scripts/audit_and_prepare.py" > "$ROOT/results/audit.log" 2>&1
until [[ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 8000 ]]; do echo WAITING_FOR_MEMORY; sleep 30; done
python -u "$ROOT/scripts/train_memorize.py" > "$ROOT/results/memorize.train.log" 2>&1
TINY_ROOT="$TINY" DATA="$ROOT/artifacts/memorize_train32.yaml" WEIGHTS="$ROOT/results/memorize_train32_s0/weights/best.pt" OUTPUT="$ROOT/results/memorize_train32_s0/train_diagnostic_score" bash "$TINY/experiments/lumen_mamba/scripts/score_shared.sh" > "$ROOT/results/memorize.eval.log" 2>&1
echo 'SUCCESS: TRAIN-ONLY diagnostic completed, not independent validation'
