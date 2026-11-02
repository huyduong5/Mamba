#!/usr/bin/env bash
# One Mamba-YOLO run end to end on sol1: train in the mambayolo env, export predictions
# on a split in that env, score them in the tinylight-mamba env. Writes
# results/sweeps/<stage>/<run>/{weights/best.pt, eval_<split>/metrics.json}.
#
# Usage: GPU=1 [BATCH=4] bash scripts/run_mamba_yolo.sh <stage> <run> <imgsz> <seed> <epochs> [split]
# Mamba-YOLO-T runs out of memory at batch 8 on a shared 24 GB card even at 1280.
# No `set -u`: conda activate hooks (gxx, cuda) read unset variables.
set -eo pipefail
STAGE="$1"; RUN="$2"; IMGSZ="$3"; SEED="$4"; EPOCHS="$5"; SPLIT="${6:-val}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${MAMBA_YOLO_DIR:-/mnt/data8tb/huydq/projects/Mamba-YOLO}"
DATA="${BOSCH_TUNE_YAML:-/mnt/data8tb/huydq/datasets/bosch/data_tune.yaml}"
GPU="${GPU:-1}"
NEED_MIB="${TRAIN_MIN_FREE_MIB:-11000}"  # each shared GPU leaves ~12 GB
OUT="${ROOT}/results/sweeps/${STAGE}/${RUN}"
LOG="${ROOT}/results/sweeps/${STAGE}/sweep.log"
mkdir -p "$(dirname "$OUT")"
# shellcheck disable=SC1091
source /mnt/data8tb/huydq/miniconda3/etc/profile.d/conda.sh
log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

if [[ "$SPLIT" == "test" ]]; then
  METRICS_DIR="${ROOT}/results/final_test/${STAGE}/${RUN}"
else
  METRICS_DIR="${OUT}/eval_${SPLIT}"
fi
if [[ -f "${METRICS_DIR}/metrics.json" ]]; then
  log "${RUN} ${SPLIT} metrics exist, skip"; exit 0
fi

if ! grep -q '"SUCCESS"' "${OUT}/status.json" 2>/dev/null; then
  [[ "$SPLIT" == "test" ]] && { log "${RUN}: no finished training, refusing test"; exit 1; }
  rm -rf "$OUT"
  while true; do
    free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    [[ "$free" -ge "$NEED_MIB" ]] && break
    log "GPU ${GPU} has ${free} MiB free, need ${NEED_MIB}; waiting"; sleep 300
  done
  conda activate mambayolo
  # The fork (Ultralytics 8.2.29) stops on CUDA OOM instead of halving the batch.
  batch="${BATCH:-4}"
  while true; do
    log "TRAIN ${RUN} (Mamba-YOLO-T, imgsz ${IMGSZ}, batch ${batch}, seed ${SEED}, ${EPOCHS} epochs)"
    rm -rf "$OUT"; mkdir -p "$OUT"
    if CUDA_VISIBLE_DEVICES="$GPU" python "${ROOT}/scripts/mamba_yolo_train.py" --repo "$REPO" \
        --data "$DATA" --out-dir "$OUT" --imgsz "$IMGSZ" --epochs "$EPOCHS" --seed "$SEED" \
        --batch "$batch" ${FRACTION:+--fraction "$FRACTION"} > "${OUT}.train.log" 2>&1; then
      break
    fi
    if grep -q "OutOfMemoryError" "${OUT}.train.log" && [[ "$batch" -gt 2 ]]; then
      log "OOM at batch ${batch}; retrying at batch $((batch / 2)) (protocol deviation)"
      batch=$((batch / 2)); continue
    fi
    log "TRAIN FAILED ${RUN} (see ${OUT}.train.log)"; exit 1
  done
  mv "${OUT}.train.log" "${OUT}/train.log"
  echo "$batch" > "${OUT}/batch_used.txt"
  conda deactivate
fi

log "EVAL ${RUN} on ${SPLIT}"
mkdir -p "$METRICS_DIR"
conda activate mambayolo
cd "$REPO"
CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="${REPO}:${ROOT}/src" python "${ROOT}/scripts/export_predictions.py" \
  --model "${OUT}/weights/best.pt" --data-yaml "$DATA" --split "$SPLIT" --imgsz "$IMGSZ" \
  --out "${METRICS_DIR}/predictions.json" > "${METRICS_DIR}/export.log" 2>&1 \
  || { log "EXPORT FAILED ${RUN}"; exit 1; }
conda deactivate
cd "$ROOT"
conda activate tinylight-mamba
PYTHONPATH="${ROOT}/src" python scripts/score_predictions.py "${METRICS_DIR}/predictions.json" \
  --out "${METRICS_DIR}/metrics.json" --seed "$SEED" > "${METRICS_DIR}/score.log" 2>&1 \
  || { log "SCORE FAILED ${RUN}"; exit 1; }
log "DONE ${RUN} ${SPLIT}: $(tail -c 300 "${METRICS_DIR}/score.log")"
