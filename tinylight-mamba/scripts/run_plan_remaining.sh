#!/usr/bin/env bash
# Finish Label→Metric→Arch→Loss plan gaps.
#   bash scripts/run_plan_remaining.sh local
#   bash scripts/run_plan_remaining.sh sol1
# Env: DEVICE=cpu|0|1  IMGSZ=320  EPOCHS_LOSS=1  SKIP_HYBRID=1  SKIP_AUDIT=1
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

MODE="${1:-local}"
DEVICE="${DEVICE:-cpu}"
IMGSZ="${IMGSZ:-320}"
EPOCHS_LOSS="${EPOCHS_LOSS:-1}"
TS="${PLAN_TS:-$(date +%Y%m%d_%H%M%S)}"
LOG="results/plan_runs/plan_${MODE}_${TS}.log"
mkdir -p results/plan_runs results/_smoke_hybrid_matched_${TS} results/loss_asnwd_b0_${TS}
exec > >(tee -a "$LOG") 2>&1

echo "[plan] mode=$MODE device=$DEVICE imgsz=$IMGSZ log=$LOG"

require_audit() {
  local name="$1"
  local root="$2"
  local nc="$3"
  local names="$4"
  local out="results/label_audit_${name}.json"
  echo "[plan] audit ${name}"
  python scripts/audit_yolo_labels.py \
    --data-root "${root}" \
    --expected-nc "${nc}" \
    --expected-names "${names}" \
    --out "${out}"
  python -c "import json; r=json.load(open('${out}')); assert r.get('pass') is True, r; print('PASS', '${name}')"
}

if [[ "${SKIP_AUDIT:-0}" != "1" ]]; then
  if [[ ! -f results/label_audit_bosch.json ]] || ! grep -q '"pass": true' results/label_audit_bosch.json; then
    if [[ -d data/bosch && -d ../bstld-DatasetNinja ]]; then
      python scripts/audit_bosch_labels.py \
        --source ../bstld-DatasetNinja --data-root data/bosch \
        --out results/label_audit_bosch.json || true
    fi
  else
    echo "[plan] skip bosch audit (already pass)"
  fi
  if [[ ! -f results/label_audit_lisa.json ]] || ! grep -q '"pass": true' results/label_audit_lisa.json; then
    [[ -d data/lisa ]] && require_audit lisa data/lisa 3 "go,stop,warning"
  else
    echo "[plan] skip lisa audit (already pass)"
  fi
  if [[ ! -f results/label_audit_s2tld.json ]] || ! grep -q '"pass": true' results/label_audit_s2tld.json; then
    [[ -d data/s2tld ]] && require_audit s2tld data/s2tld 4 "off,green,red,yellow"
  else
    echo "[plan] skip s2tld audit (already pass)"
  fi
fi

if [[ "${MODE}" == "sol1" ]]; then
  DATA_BOSCH="${BOSCH_DATA_ROOT:-/mnt/data8tb/huydq/datasets/bosch}"
  LISA_DIR="${LISA_DATA_ROOT:-/mnt/data8tb/huydq/datasets/lisa}"
  S2TLD_ROOT="${S2TLD_DATA_ROOT:-/mnt/data8tb/huydq/datasets/s2tld}"
  if [[ -d "${LISA_DIR}" ]]; then
    require_audit lisa "${LISA_DIR}" 3 "go,stop,warning"
  fi
  if [[ -d "${S2TLD_ROOT}" && -f "${S2TLD_ROOT}/data.yaml" ]]; then
    require_audit s2tld "${S2TLD_ROOT}" 4 "off,green,red,yellow"
  fi
else
  if [[ -d data/bosch_smoke && -z "${BOSCH_DATA_ROOT:-}" ]]; then
    DATA_BOSCH="data/bosch_smoke"
  else
    DATA_BOSCH="${BOSCH_DATA_ROOT:-data/bosch}"
  fi
  if [[ -d data/lisa_smoke && -z "${LISA_DATA_ROOT:-}" ]]; then
    LISA_DIR="data/lisa_smoke"
  else
    LISA_DIR="${LISA_DATA_ROOT:-data/lisa}"
  fi
fi

echo "[plan] DATA_BOSCH=${DATA_BOSCH} LISA_DIR=${LISA_DIR:-}"

if [[ "${SKIP_HYBRID:-0}" != "1" ]]; then
  echo "[plan] hybrid_h matched smoke"
  python -m tinylight_mamba.train \
    --config configs/model/hybrid_h_matched.yaml \
    --dataset-config configs/dataset/bosch.yaml \
    --data-root "${DATA_BOSCH}" \
    --output-dir "results/_smoke_hybrid_matched_${TS}" \
    --fast-dev-run --seed 0 --device "${DEVICE}" --image-size "${IMGSZ}" \
    --no-tinylight-loss \
    || echo "[plan] WARN hybrid smoke failed"
else
  echo "[plan] skip hybrid (SKIP_HYBRID=1)"
fi

echo "[plan] AS-NWD short train (${EPOCHS_LOSS} ep)"
python -m tinylight_mamba.train \
  --config configs/model/b0_yolo26.yaml \
  --dataset-config configs/dataset/bosch.yaml \
  --data-root "${DATA_BOSCH}" \
  --loss-config configs/loss/tinylight.yaml \
  --output-dir "results/loss_asnwd_b0_${TS}" \
  --epochs "${EPOCHS_LOSS}" --seed 0 --device "${DEVICE}" --image-size "${IMGSZ}" \
  --batch-size 2 \
  || echo "[plan] WARN asnwd train failed"

if [[ -f "results/loss_asnwd_b0_${TS}/loss_cfg.yaml" ]]; then
  echo "[plan] AS-NWD loss_cfg written OK"
  head -5 "results/loss_asnwd_b0_${TS}/loss_cfg.yaml"
fi

if [[ -f results/label_audit_lisa.json ]] && grep -q '"pass": true' results/label_audit_lisa.json; then
  if [[ -d "${LISA_DIR}" ]]; then
    echo "[plan] LISA smoke"
    python -m tinylight_mamba.train \
      --config configs/model/b0_yolo26.yaml \
      --dataset-config configs/dataset/lisa.yaml \
      --data-root "${LISA_DIR}" \
      --output-dir "results/_smoke_lisa_${TS}" \
      --fast-dev-run --seed 0 --device "${DEVICE}" --image-size "${IMGSZ}" \
      --no-tinylight-loss \
      || echo "[plan] WARN lisa smoke failed"
  fi
else
  echo "[plan] skip LISA smoke (audit not pass)"
fi

# Find best.pt (Ultralytics may nest under runs/detect/)
BEST=""
shopt -s nullglob
for cand in \
  results/b0/*/weights/best.pt \
  "results/loss_asnwd_b0_${TS}/weights/best.pt" \
  "results/_smoke_hybrid_matched_${TS}/weights/best.pt" \
  runs/detect/results/loss_asnwd_b0_${TS}/weights/best.pt \
  runs/detect/results/_smoke_hybrid_matched_${TS}/weights/best.pt \
  runs/detect/results/_smoke_hybrid_matched_*/weights/best.pt \
  runs/detect/results/loss_asnwd_b0_*/weights/best.pt
do
  if [[ -f "${cand}" ]]; then
    BEST="${cand}"
    break
  fi
done
shopt -u nullglob

if [[ -n "${BEST}" ]]; then
  echo "[plan] evaluate ${BEST}"
  OUT="results/eval_plan_${TS}"
  python -m tinylight_mamba.evaluate \
    --model "${BEST}" \
    --config configs/model/b0_yolo26.yaml \
    --data-root "${DATA_BOSCH}" \
    --dataset-name bosch \
    --output-dir "${OUT}" \
    --image-size "${IMGSZ}" \
    --bucket-max-images "${BUCKET_MAX:-24}" \
    --extra-eval \
    || echo "[plan] WARN evaluate failed"
  if [[ -f "${OUT}/metrics.json" ]]; then
    python -c "import json; m=json.load(open('${OUT}/metrics.json')); print('ap_by_bucket', m['metrics']['ap_by_bucket']); print('map50', m['metrics']['map50']); print('params_m', m['efficiency']['params_m'])"
  fi
else
  echo "[plan] no best.pt found — skip evaluate"
fi

echo "[plan] DONE — see ${LOG}"
