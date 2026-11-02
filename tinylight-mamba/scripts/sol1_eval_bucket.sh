#!/usr/bin/env bash
# Re-eval AS-NWD checkpoint with full size-bucket AP. Run from tinylight-mamba/.
# Does not touch results/b0 training jobs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

HOST="${SOL1_HOST:-huydq@sol1.swin.edu.vn}"
PORT="${SOL1_PORT:-8000}"
IDENTITY="${SOL1_IDENTITY:-$HOME/.ssh/id_ed25519}"
REMOTE="${SOL1_REMOTE_DIR:-/mnt/data8tb/huydq/projects/tinylight-mamba}"

echo "Sync evaluate.py + ap_by_bucket.py"
rsync -av -e "ssh -p ${PORT} -i ${IDENTITY} -o BatchMode=yes" \
  "$ROOT/src/tinylight_mamba/evaluate.py" \
  "$ROOT/src/tinylight_mamba/eval_extra/ap_by_bucket.py" \
  "${HOST}:${REMOTE}/src/tinylight_mamba/"
# ap_by_bucket must land in eval_extra/, not the package root
ssh -p "$PORT" -i "$IDENTITY" -o BatchMode=yes "$HOST" \
  "mv -f ${REMOTE}/src/tinylight_mamba/ap_by_bucket.py ${REMOTE}/src/tinylight_mamba/eval_extra/ap_by_bucket.py"

ssh -p "$PORT" -i "$IDENTITY" -o BatchMode=yes "$HOST" "bash -s" <<'EOF'
set -euo pipefail
source /mnt/data8tb/huydq/miniconda3/etc/profile.d/conda.sh
conda activate tinylight-mamba
cd /mnt/data8tb/huydq/projects/tinylight-mamba
export PYTHONPATH=src

BEST=results/loss_asnwd_b0_20261012_233643/weights/best.pt
if [[ ! -f "$BEST" ]]; then
  echo "missing $BEST"
  exit 1
fi
echo "BEST=$BEST"

# Pick the GPU with more free memory. Do not kill other jobs.
FREE0=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
FREE1=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
echo "free_mib gpu0=$FREE0 gpu1=$FREE1"
if [[ "$FREE0" -ge "$FREE1" ]]; then
  export CUDA_VISIBLE_DEVICES=0
else
  export CUDA_VISIBLE_DEVICES=1
fi
echo "using CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

python -m tinylight_mamba.evaluate \
  --model "$BEST" \
  --data-root /mnt/data8tb/huydq/datasets/bosch \
  --dataset-name bosch \
  --output-dir results/eval_bucket_asnwd \
  --image-size 1280 \
  --batch 4 \
  --bucket-max-images 0
EOF
