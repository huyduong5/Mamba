#!/usr/bin/env bash
# Round 2 of the paper queue. Run ON sol1 after sync. Does not touch results/b0/.
#
# 1. Re-evaluate with AP50 bucket matching (IoU 0.5) and no stacked gate:
#    B0 seed0 and the two random-init P2 runs from round 1.
# 2. Train 30 epochs, one seed: gmsppf, then the P2 runs with COCO transfer
#    (offpath_p2, p2_control without gate, shallow_lgh).
# 3. promotion_gate against the new B0 milestone.
# sevss_neck and AS-NWD are not launched here.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

if [[ -f /mnt/data8tb/huydq/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck disable=SC1091
  source /mnt/data8tb/huydq/miniconda3/etc/profile.d/conda.sh
  conda activate tinylight-mamba
fi

DATA_ROOT="${BOSCH_DATA_ROOT:-/mnt/data8tb/huydq/datasets/bosch}"
DEVICE="${CUDA_DEVICE:-1}"
LOG_DIR="${ROOT}/results/paper_30ep_logs"
mkdir -p "$LOG_DIR"

python - <<'PY'
import importlib.util
spec = importlib.util.find_spec("mamba_ssm")
print("mamba_ssm", "yes" if spec else "NO — SSG will be Identity")
if spec is None:
    raise SystemExit(2)
PY

wait_mem() {
  local need="$1" free
  while true; do
    free=$(nvidia-smi -i "$DEVICE" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [[ "$free" -ge "$need" ]]; then
      return 0
    fi
    echo "[$(date -Is)] GPU ${DEVICE} has ${free} MiB free, need ${need}; waiting" | tee -a "${LOG_DIR}/wait.log"
    sleep 300
  done
}

eval_one() {
  local tag="$1" cfg="$2" weights="$3"
  local out="${ROOT}/results/eval_${tag}"
  local log="${LOG_DIR}/${tag}.log"
  if [[ -f "${out}/metrics.json" ]]; then
    echo "[$(date -Is)] ${tag} metrics exist, skip eval" | tee -a "$log"
    return 0
  fi
  echo "[$(date -Is)] EVAL ${tag}" | tee -a "$log"
  wait_mem "${EVAL_MIN_FREE_MIB:-3000}"
  rm -rf "$out"
  timeout 3h env CUDA_VISIBLE_DEVICES="${DEVICE}" python -m tinylight_mamba.evaluate \
    --model "$weights" \
    --config "$cfg" \
    --data-root "$DATA_ROOT" \
    --output-dir "$out" \
    --image-size 1280 \
    --batch 8 \
    --conf-threshold 0.001 \
    --iou-threshold 0.7 \
    --bucket-max-images 0 \
    --workers 2 \
    2>&1 | tee -a "$log" || echo "[$(date -Is)] EVAL ${tag} FAILED or timed out" | tee -a "$log"
}

train_one() {
  local name="$1" cfg="$2"
  local out="${ROOT}/results/${name}_30ep"
  local log="${LOG_DIR}/${name}.log"
  echo "[$(date -Is)] START ${name}" | tee -a "$log"
  if [[ -f "${out}/weights/best.pt" ]]; then
    echo "[$(date -Is)] ${name} best.pt exists, skip train" | tee -a "$log"
  else
    wait_mem "${TRAIN_MIN_FREE_MIB:-14000}"
    rm -rf "$out"
    CUDA_VISIBLE_DEVICES="${DEVICE}" python -m tinylight_mamba.train \
      --config "$cfg" \
      --data-root "$DATA_ROOT" \
      --output-dir "$out" \
      --epochs 30 \
      --batch-size 8 \
      --image-size 1280 \
      --device 0 \
      --workers 4 \
      --seed 0 \
      2>&1 | tee -a "$log"
  fi
  eval_one "${name}_30ep_ap50" "$cfg" "${out}/weights/best.pt"
  echo "[$(date -Is)] END ${name}" | tee -a "$log"
}

eval_one b0_seed0_ap50 configs/model/b0_yolo26.yaml \
  runs/detect/results/b0/b0__bosch__base__seed0/weights/best.pt
eval_one offpath_p2_scratch_30ep_ap50 models/offpath_p2/config.yaml \
  results/offpath_p2_30ep/weights/best.pt
eval_one shallow_lgh_scratch_30ep_ap50 models/shallow_lgh/config.yaml \
  results/shallow_lgh_30ep/weights/best.pt

train_one gmsppf models/gmsppf/config.yaml
train_one offpath_p2_pre models/offpath_p2/config.yaml
train_one p2_control_pre configs/model/yolo26n_p2_control.yaml
train_one shallow_lgh_pre models/shallow_lgh/config.yaml

python scripts/promotion_gate.py \
  --b0-metrics results/eval_b0_seed0_ap50/metrics.json \
  --names offpath_p2 shallow_lgh gmsppf p2_control \
  --candidate-metrics \
    results/eval_offpath_p2_pre_30ep_ap50/metrics.json \
    results/eval_shallow_lgh_pre_30ep_ap50/metrics.json \
    results/eval_gmsppf_30ep_ap50/metrics.json \
    results/eval_p2_control_pre_30ep_ap50/metrics.json \
  | tee "${LOG_DIR}/promotion.txt"

echo "[$(date -Is)] QUEUE DONE" | tee -a "${LOG_DIR}/promotion.txt"
