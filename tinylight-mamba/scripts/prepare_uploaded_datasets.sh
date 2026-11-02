#!/usr/bin/env bash
# Unzip + wire LISA (Roboflow YOLO) and S2TLD zips into project data/.
set -euo pipefail
PROJ="${PROJ:-/mnt/data8tb/huydq/projects/tinylight-mamba}"
UP=/mnt/data8tb/huydq/datasets/uploads
RAW=/mnt/data8tb/huydq/datasets/raw
PREP=/mnt/data8tb/huydq/datasets
LOG=$PROJ/results/sol1_logs
mkdir -p "$RAW" "$LOG" "$PROJ/data"

echo "[$(date -Is)] extract start" | tee -a "$LOG/extract_datasets.log"

mkdir -p "$RAW/lisa_yolo" "$RAW/s2tld_720" "$RAW/s2tld_1080"
unzip -qo "$UP/LISA traffic light detection.v3i.yolo26.zip" -d "$RAW/lisa_yolo"
unzip -qo "$UP/S2TLD（720x1280）.zip" -d "$RAW/s2tld_720"
unzip -qo "$UP/S2TLD（1080x1920）.zip" -d "$RAW/s2tld_1080"

echo "[$(date -Is)] extract done" | tee -a "$LOG/extract_datasets.log"
find "$RAW" -maxdepth 3 -type d | head -80 | tee -a "$LOG/extract_datasets.log"

# LISA Roboflow already YOLO: train/valid/test + labels
LISA_SRC="$RAW/lisa_yolo"
# Detect nested root
if [[ ! -d "$LISA_SRC/train" ]]; then
  LISA_SRC=$(find "$RAW/lisa_yolo" -maxdepth 2 -type d -name train | head -1 | xargs -r dirname)
fi
if [[ -d "$LISA_SRC/train" ]]; then
  mkdir -p "$PREP/lisa"
  # Prefer train+valid as train/val; map valid→val if needed
  rm -rf "$PREP/lisa/images" "$PREP/lisa/labels"
  mkdir -p "$PREP/lisa/images/train" "$PREP/lisa/images/val" "$PREP/lisa/labels/train" "$PREP/lisa/labels/val"
  # Roboflow layout: train/images, train/labels, valid/...
  if [[ -d "$LISA_SRC/train/images" ]]; then
    ln -sfn "$LISA_SRC/train/images"/* "$PREP/lisa/images/train/" 2>/dev/null || \
      cp -a "$LISA_SRC/train/images/." "$PREP/lisa/images/train/"
    ln -sfn "$LISA_SRC/train/labels"/* "$PREP/lisa/labels/train/" 2>/dev/null || \
      cp -a "$LISA_SRC/train/labels/." "$PREP/lisa/labels/train/"
  fi
  VALSRC=valid
  [[ -d "$LISA_SRC/valid" ]] || VALSRC=val
  if [[ -d "$LISA_SRC/$VALSRC/images" ]]; then
    cp -a "$LISA_SRC/$VALSRC/images/." "$PREP/lisa/images/val/"
    cp -a "$LISA_SRC/$VALSRC/labels/." "$PREP/lisa/labels/val/"
  fi
  # data.yaml
  if [[ -f "$LISA_SRC/data.yaml" ]]; then
    # rewrite path
    python3 - <<PY
import yaml
from pathlib import Path
p = Path("$LISA_SRC/data.yaml")
data = yaml.safe_load(p.read_text()) or {}
data["path"] = str(Path("$PREP/lisa").resolve())
data["train"] = "images/train"
data["val"] = "images/val"
Path("$PREP/lisa/data.yaml").write_text(yaml.dump(data, sort_keys=False))
print("wrote lisa data.yaml", data)
PY
  else
    cat > "$PREP/lisa/data.yaml" <<YAML
path: $PREP/lisa
train: images/train
val: images/val
nc: 6
names: ['go', 'stop', 'warning', 'goLeft', 'stopLeft', 'warningLeft']
YAML
  fi
  ln -sfn "$PREP/lisa" "$PROJ/data/lisa"
  echo "[$(date -Is)] LISA ready → $PREP/lisa" | tee -a "$LOG/extract_datasets.log"
fi

# S2TLD: keep raw for later prepare; prefer 720 as default
ln -sfn "$RAW/s2tld_720" "$PREP/s2tld_720"
ln -sfn "$RAW/s2tld_1080" "$PREP/s2tld_1080"
ln -sfn "$RAW/s2tld_720" "$PROJ/data/s2tld_720" || true
ln -sfn "$RAW/s2tld_1080" "$PROJ/data/s2tld_1080" || true

echo DONE_EXTRACT > "$RAW/extract_done.flag"
echo "[$(date -Is)] prepare_uploaded_datasets DONE" | tee -a "$LOG/extract_datasets.log"
