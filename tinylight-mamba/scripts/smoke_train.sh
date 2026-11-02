#!/usr/bin/env bash
# Fast smoke train (1 epoch) to verify env + anti-fuse injection path.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"

# Label contract gate — refuse train if YOLO labels diverge from DatasetNinja / data.yaml
SOURCE_CANDIDATES=(
  "${BOSCH_SOURCE:-}"
  "${ROOT}/../bstld-DatasetNinja"
  "${HOME}/bstld-DatasetNinja"
)
DATA_ROOT="${BOSCH_DATA_ROOT:-data/bosch}"
if [[ -d "${DATA_ROOT}" ]]; then
  SOURCE=""
  for cand in "${SOURCE_CANDIDATES[@]}"; do
    if [[ -n "${cand}" && -d "${cand}" ]]; then
      SOURCE="${cand}"
      break
    fi
  done
  if [[ -n "${SOURCE}" ]]; then
    echo "[smoke] label audit gate"
    python scripts/audit_bosch_labels.py \
      --source "${SOURCE}" \
      --data-root "${DATA_ROOT}" \
      --out results/label_audit_bosch.json
  else
    echo "[smoke] WARN: DatasetNinja source not found — skip full hist audit; checking data.yaml"
    python - <<'PY'
from pathlib import Path
import sys, yaml
sys.path.insert(0, "src")
from tinylight_mamba.data.class_map import assert_yolo_contract, YOLO_NAMES
p = Path("data/bosch/data.yaml")
assert p.exists(), "missing data/bosch/data.yaml"
data = yaml.safe_load(p.read_text())
assert int(data["nc"]) == len(YOLO_NAMES)
assert_yolo_contract(data["names"])
print("data.yaml SoT OK")
PY
  fi
fi

# Secondary datasets (LISA/S2TLD) — only when audit JSON pass=true
gate_secondary() {
  local name="$1"
  local root="$2"
  local nc="$3"
  local names="$4"
  local audit_json="results/label_audit_${name}.json"
  if [[ ! -d "${root}" ]]; then
    echo "[smoke] skip ${name}: missing ${root}"
    return 0
  fi
  echo "[smoke] label audit gate — ${name}"
  python scripts/audit_yolo_labels.py \
    --data-root "${root}" \
    --expected-nc "${nc}" \
    --expected-names "${names}" \
    --out "${audit_json}" || {
      echo "[smoke] FAIL: ${name} audit — refuse secondary smoke"
      return 1
    }
  python - <<PY
import json, sys
from pathlib import Path
p = Path("${audit_json}")
rep = json.loads(p.read_text())
assert rep.get("pass") is True, rep.get("failures")
print("${name} audit pass=true")
PY
}

if [[ "${SMOKE_SECONDARY:-0}" == "1" ]]; then
  gate_secondary lisa "${LISA_DATA_ROOT:-data/lisa}" 3 "go,stop,warning"
  gate_secondary s2tld "${S2TLD_DATA_ROOT:-data/s2tld}" 4 "off,green,red,yellow"
fi

echo "[smoke] B0 fast-dev-run"
python -m tinylight_mamba.train \
  --config configs/model/b0_yolo26.yaml \
  --dataset-config configs/dataset/bosch.yaml \
  --data-root data/bosch \
  --output-dir results/_smoke_b0 \
  --fast-dev-run \
  --seed 0 \
  --no-tinylight-loss

echo "[smoke] B3 SSG @ P3 fast-dev-run"
python -m tinylight_mamba.train \
  --config configs/model/b3_ssg.yaml \
  --dataset-config configs/dataset/bosch.yaml \
  --data-root data/bosch \
  --output-dir results/_smoke_b3 \
  --scale p3 \
  --fast-dev-run \
  --seed 0 \
  --no-tinylight-loss

echo "[smoke] OK"
