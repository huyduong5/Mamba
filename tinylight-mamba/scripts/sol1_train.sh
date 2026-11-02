#!/usr/bin/env bash
# Launch training on sol1 inside tmux (run this ON the server after sync).
# Usage:
#   bash scripts/sol1_train.sh smoke
#   bash scripts/sol1_train.sh b0
#   bash scripts/sol1_train.sh a1
#   bash scripts/sol1_train.sh core   # B0 + A1 + A4 + A7 multi-seed
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

MODE="${1:-smoke}"
SESSION="tinylight_${MODE}"
LOG_DIR="${ROOT}/results/sol1_logs"
mkdir -p "$LOG_DIR"

# Label audit gate before any real train queue (smoke already gates inside smoke_train.sh)
audit_gate() {
  local data_root="${BOSCH_DATA_ROOT:-data/bosch}"
  local source="${BOSCH_SOURCE:-}"
  if [[ -z "${source}" ]]; then
    for cand in \
      "${ROOT}/../bstld-DatasetNinja" \
      "${HOME}/bstld-DatasetNinja" \
      /mnt/data8tb/huydq/datasets/bstld-DatasetNinja
    do
      if [[ -d "${cand}" ]]; then source="${cand}"; break; fi
    done
  fi
  # Prefer 8TB prepared bosch if present
  if [[ -d /mnt/data8tb/huydq/datasets/bosch ]]; then
    data_root=/mnt/data8tb/huydq/datasets/bosch
  fi
  if [[ -d "${data_root}" && -n "${source}" && -d "${source}" ]]; then
    echo "[sol1] label audit gate (${source} → ${data_root})"
    python scripts/audit_bosch_labels.py \
      --source "${source}" \
      --data-root "${data_root}" \
      --out results/label_audit_bosch.json
  else
    echo "[sol1] WARN: skip hist audit (source=${source:-missing} data=${data_root})"
  fi
}

run_cmd() {
  local name="$1"; shift
  echo "[$(date -Is)] START $name: $*" | tee -a "$LOG_DIR/${name}.log"
  "$@" 2>&1 | tee -a "$LOG_DIR/${name}.log"
  echo "[$(date -Is)] END $name" | tee -a "$LOG_DIR/${name}.log"
}

case "$MODE" in
  smoke)
    run_cmd smoke bash scripts/smoke_train.sh
    ;;
  b0)
    audit_gate
    run_cmd b0 python -m tinylight_mamba.run_ablation --which b0 --seeds 0,1,2 --epochs 100
    ;;
  a1)
    audit_gate
    run_cmd a1 python -m tinylight_mamba.run_ablation --which a1_scale --seeds 0 --epochs 100
    ;;
  core)
    audit_gate
    run_cmd b0 python -m tinylight_mamba.run_ablation --which b0 --seeds 0,1,2
    run_cmd a1 python -m tinylight_mamba.run_ablation --which a1_scale --seeds 0
    run_cmd a4 python -m tinylight_mamba.run_ablation --which a4_matched --seeds 0,1,2
    run_cmd a7 python -m tinylight_mamba.run_ablation --which a7_selectivity --seeds 0,1,2
    run_cmd a3 python -m tinylight_mamba.run_ablation --which a3_size --seeds 0,1,2
    python scripts/go_nogo_phase4.py --results-root results
    ;;
  hybrid)
    audit_gate
    run_cmd hybrid python -m tinylight_mamba.run_ablation --which hybrid_h --seeds 0,1,2
    ;;
  *)
    echo "Unknown mode: $MODE (smoke|b0|a1|core|hybrid)"
    exit 1
    ;;
esac
