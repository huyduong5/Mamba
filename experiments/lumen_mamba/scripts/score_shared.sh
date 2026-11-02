#!/usr/bin/env bash
# DATA/WEIGHTS/OUTPUT are explicit. Existing project provides the shared scorer.
set -euo pipefail
: "${TINY_ROOT:?Path to existing tinylight-mamba project}"
: "${DATA:?data_tune.yaml}" "${WEIGHTS:?LUMEN checkpoint}" "${OUTPUT:?new output folder}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/src:$TINY_ROOT/src:${PYTHONPATH:-}"
SPLIT="${SPLIT:-val}"
if [[ "$SPLIT" == test && "${ALLOW_TEST:-0}" != 1 ]]; then
  echo 'Set ALLOW_TEST=1 only after freezing selection'; exit 1
fi
mkdir "$OUTPUT"
python "$TINY_ROOT/scripts/export_predictions.py" --model "$WEIGHTS" --data-yaml "$DATA" \
 --split "$SPLIT" --imgsz "${IMGSZ:-1536}" --out "$OUTPUT/predictions.json"
python "$TINY_ROOT/scripts/score_predictions.py" "$OUTPUT/predictions.json" \
 --out "$OUTPUT/metrics_scorer.json" --seed "${SEED:-0}"
