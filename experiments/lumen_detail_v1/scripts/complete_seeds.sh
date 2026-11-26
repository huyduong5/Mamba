#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
GPU="$1"
export LAUNCH_DIR="$ROOT/results/launch_20261105"
mkdir -p "$LAUNCH_DIR"
exec 8>"$LAUNCH_DIR/gpu${GPU}.queue.lock"
flock -n 8 || exit 1
trap 'rc=$?; if [[ "$rc" != 0 ]]; then echo "$(date -Is) queue_gpu=$GPU rc=$rc" >> "$LAUNCH_DIR/failed_jobs.log"; fi' EXIT
case "$GPU" in
 0) ARMS=(detail_only local_only);;
 1) ARMS=(local_only detail_only);;
 *) exit 2;;
esac
SEED=1
for ARM in "${ARMS[@]}"; do
 RUN="${ARM}_1536_b2_30ep_s${SEED}"
 if [[ -f "results/$RUN/val_shared/metrics_scorer.json" ]] && python3 -c 'import json,sys;sys.exit(json.load(open(sys.argv[1])).get("status")!="SUCCESS")' "results/$RUN/status.json"; then
   echo "SKIP SUCCESS $RUN"
 else
   bash scripts/screen_worker.sh "$GPU" "$ARM" "$SEED"
 fi
 SEED=$((SEED+1))
done
echo "$(date -Is) QUEUE_SUCCESS gpu=$GPU"
