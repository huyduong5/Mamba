# TinyLight-Mamba

Selective-Scan Gate (SSG) for Tiny Traffic Light Detection using YOLO26 + Mamba-2.

## Research Question

Can selective state-space propagation (Mamba-2/SSD) improve tiny object (6-20px) detection, and if so, at which scale, with which scan strategy, and through what mechanism?

## Setup

```bash
bash scripts/setup_env.sh
```

## Dataset

Download Bosch BSTLD from https://hci.iwr.uni-heidelberg.de/node/6132

Expected structure:
```
data/bosch/
  rgb/train/
  rgb/test/
  label_files/train/
  label_files/test/
```

## Quick Start

```bash
# Verify no data leakage
python scripts/verify_leakage.py --data-root data/bosch

# Inspect YOLO26 layer structure
python scripts/inspect_yolo26_layers.py

# Train baseline B0
python -m tinylight_mamba.train \
    --config configs/model/b0_yolo26.yaml \
    --dataset-config configs/dataset/bosch.yaml \
    --output-dir results/baseline

# Evaluate
python -m tinylight_mamba.evaluate \
    --model results/baseline/weights/best.pt \
    --output-dir results/baseline/eval
```

## Tests

```bash
pytest tests/ -v
```

## Documentation

- `../CONTEXT.md` — Living project context
- `../ContextMamba_Research_Plan_Final.md` — Research plan
- `../PROJECT_SPEC.md` — Project specification
- `../TinyLight_Mamba_Implementation_Plan.md` — Implementation plan
- `../RESEARCH_REVIEW_v4.md` — v4 research audit
