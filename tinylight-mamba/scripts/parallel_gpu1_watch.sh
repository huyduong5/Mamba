#!/usr/bin/env bash
# Keep GPU1 filled with up to 2 TinyLight train jobs; continue core queue after B0.
set -euo pipefail
PROJ="${PROJ:-/mnt/data8tb/huydq/projects/tinylight-mamba}"
cd "$PROJ"
# shellcheck disable=SC1091
source /mnt/data8tb/huydq/miniconda3/etc/profile.d/conda.sh
conda activate tinylight-mamba
export PYTHONPATH="$PROJ/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=1
LOG=$PROJ/results/sol1_logs
mkdir -p "$LOG"
MAX_PARALLEL=2

count_active_jobs() {
  # Count unique --output-dir among main train processes (not DataLoader workers).
  pgrep -af "python -m tinylight_mamba.train --config" \
    | grep -v pgrep \
    | grep -oE -- '--output-dir [^ ]+' \
    | sort -u \
    | wc -l
}

start_job() {
  local which="$1" run_id="$2" config="$3" seed="$4" scale="${5:-}"
  local out="results/${which}/${run_id}"
  mkdir -p "$out"
  if [[ -f "$out/status.json" ]] && grep -q '"SUCCESS"' "$out/status.json"; then
    echo "[$(date -Is)] SKIP $run_id (SUCCESS)" | tee -a "$LOG/parallel.log"
    return 1
  fi
  if pgrep -af "tinylight_mamba.train" | grep -F -- "$out" | grep -vq pgrep; then
    echo "[$(date -Is)] SKIP $run_id (already running)" | tee -a "$LOG/parallel.log"
    return 1
  fi
  printf '{"status":"RUNNING","run_id":"%s"}\n' "$run_id" > "$out/status.json"
  local -a cmd=(python -m tinylight_mamba.train
    --config "$config"
    --data-root data/bosch
    --output-dir "$out"
    --seed "$seed"
    --epochs 100)
  if [[ -n "$scale" && "$scale" != "-" ]]; then
    cmd+=(--scale "$scale")
  fi
  echo "[$(date -Is)] START $run_id" | tee -a "$LOG/parallel.log"
  nohup "${cmd[@]}" > "$LOG/${run_id}.log" 2>&1 &
  echo $! > "$LOG/${run_id}.pid"
  return 0
}

JOBS=(
  "b0|b0__bosch__base__seed2|configs/model/b0_yolo26.yaml|2|-"
  "a1_scale|b3__bosch__p2__row_major__seed0|configs/model/b3_ssg.yaml|0|p2"
  "a1_scale|b3__bosch__p3__row_major__seed0|configs/model/b3_ssg.yaml|0|p3"
  "a1_scale|b3__bosch__p4__row_major__seed0|configs/model/b3_ssg.yaml|0|p4"
  "a1_scale|b3__bosch__p5__row_major__seed0|configs/model/b3_ssg.yaml|0|p5"
  "a4_matched|b1_attn_gate__bosch__p3__seed0|configs/model/b1_attn_gate.yaml|0|p3"
  "a4_matched|b1_attn_gate__bosch__p3__seed1|configs/model/b1_attn_gate.yaml|1|p3"
  "a4_matched|b1_attn_gate__bosch__p3__seed2|configs/model/b1_attn_gate.yaml|2|p3"
  "a4_matched|b2_conv_gate__bosch__p3__seed0|configs/model/b2_conv_gate.yaml|0|p3"
  "a4_matched|b2_conv_gate__bosch__p3__seed1|configs/model/b2_conv_gate.yaml|1|p3"
  "a4_matched|b2_conv_gate__bosch__p3__seed2|configs/model/b2_conv_gate.yaml|2|p3"
  "a4_matched|b3_ssg__bosch__p3__seed0|configs/model/b3_ssg.yaml|0|p3"
  "a4_matched|b3_ssg__bosch__p3__seed1|configs/model/b3_ssg.yaml|1|p3"
  "a4_matched|b3_ssg__bosch__p3__seed2|configs/model/b3_ssg.yaml|2|p3"
  "a7_selectivity|b3_ssg__bosch__p3__row_major__seed0|configs/model/b3_ssg.yaml|0|p3"
  "a7_selectivity|b3_ssg__bosch__p3__row_major__seed1|configs/model/b3_ssg.yaml|1|p3"
  "a7_selectivity|b3_ssg__bosch__p3__row_major__seed2|configs/model/b3_ssg.yaml|2|p3"
  "a7_selectivity|b4_ssg_lti__bosch__p3__row_major__seed0|configs/model/b4_ssg_lti.yaml|0|p3"
  "a7_selectivity|b4_ssg_lti__bosch__p3__row_major__seed1|configs/model/b4_ssg_lti.yaml|1|p3"
  "a7_selectivity|b4_ssg_lti__bosch__p3__row_major__seed2|configs/model/b4_ssg_lti.yaml|2|p3"
)

echo "[$(date -Is)] parallel watcher start MAX=$MAX_PARALLEL" | tee -a "$LOG/parallel.log"

# Secondary datasets (LISA/S2TLD) must have audit pass=true before any job uses them.
# Core JOBS below are Bosch-only; keep this gate for future extensions / manual starts.
for _audit in results/label_audit_lisa.json results/label_audit_s2tld.json; do
  if [[ -f "$_audit" ]]; then
    if ! python -c "import json,sys; sys.exit(0 if json.load(open('$_audit')).get('pass') else 1)"; then
      echo "[$(date -Is)] WARN $_audit pass!=true — do not schedule LISA/S2TLD jobs" | tee -a "$LOG/parallel.log"
    fi
  fi
done

# Retire frozen sequential orchestrators (do not touch train PIDs).
for p in 3218171 3208282; do
  if kill -0 "$p" 2>/dev/null; then
    kill -CONT "$p" 2>/dev/null || true
    kill -TERM "$p" 2>/dev/null || true
    sleep 1
    kill -KILL "$p" 2>/dev/null || true
  fi
done
echo "[$(date -Is)] retired sequential queue orchestrators" | tee -a "$LOG/parallel.log"

job_done() {
  local which="$1" run_id="$2"
  local out="results/${which}/${run_id}"
  if [[ -f "$out/status.json" ]] && grep -q '"SUCCESS"' "$out/status.json"; then
    return 0
  fi
  if [[ -f "$out/weights/best.pt" || -f "$out/weights/last.pt" ]]; then
    if ! pgrep -af "tinylight_mamba.train" | grep -F -- "$out" | grep -vq pgrep; then
      printf '{"status":"SUCCESS","run_id":"%s"}\n' "$run_id" > "$out/status.json"
      return 0
    fi
  fi
  return 1
}

while true; do
  # Refresh SUCCESS markers for B0 seeds already started outside watcher.
  for d in results/b0/b0__bosch__base__seed{0,1,2}; do
    [[ -d "$d" ]] || continue
    rid=$(basename "$d")
    if pgrep -af "tinylight_mamba.train" | grep -F -- "$d" | grep -vq pgrep; then
      continue
    fi
    if [[ -f "$d/weights/best.pt" || -f "$d/weights/last.pt" ]]; then
      printf '{"status":"SUCCESS","run_id":"%s"}\n' "$rid" > "$d/status.json"
    fi
  done

  free_mib=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  active=$(count_active_jobs)
  echo "[$(date -Is)] active_jobs=$active free_mib=$free_mib" | tee -a "$LOG/parallel.log"

  if [[ "$active" -lt "$MAX_PARALLEL" && "$free_mib" -gt 7000 ]]; then
    started=0
    for spec in "${JOBS[@]}"; do
      IFS='|' read -r which run_id config seed scale <<<"$spec"
      if job_done "$which" "$run_id"; then
        continue
      fi
      out="results/${which}/${run_id}"
      if pgrep -af "tinylight_mamba.train" | grep -F -- "$out" | grep -vq pgrep; then
        continue
      fi
      if start_job "$which" "$run_id" "$config" "$seed" "$scale"; then
        started=1
        sleep 30
        break
      fi
    done
    if [[ "$started" -eq 0 ]]; then
      pending=0
      for spec in "${JOBS[@]}" \
        "b0|b0__bosch__base__seed0|x|0|-" \
        "b0|b0__bosch__base__seed1|x|1|-"; do
        IFS='|' read -r which run_id _ <<<"$spec"
        out="results/${which}/${run_id}"
        if job_done "$which" "$run_id"; then
          continue
        fi
        if pgrep -af "tinylight_mamba.train" | grep -F -- "$out" | grep -vq pgrep; then
          pending=1
          continue
        fi
        pending=1
      done
      if [[ "$pending" -eq 0 && "$active" -eq 0 ]]; then
        echo "[$(date -Is)] ALL PARALLEL JOBS DONE — go/nogo" | tee -a "$LOG/parallel.log"
        python scripts/go_nogo_phase4.py --results-root results --out results/phase4_go_nogo.json \
          2>&1 | tee -a "$LOG/gonogo.log" || true
        echo "[$(date -Is)] WATCHER EXIT" | tee -a "$LOG/parallel.log"
        exit 0
      fi
    fi
  fi
  sleep 60
done
