# TinyLight-Mamba

Selective-Scan Gate (SSG) for Tiny Traffic Light Detection using YOLO26 + Mamba-2.

## Research Question

Can selective state-space propagation (Mamba-2/SSD) improve tiny object (6-20px) detection, and if so, at which scale, with which scan strategy, and through what mechanism?

## Setup

```bash
bash scripts/setup_env.sh
# or: pip install -e ".[mamba,dev]"
```

## Dataset

Bosch BSTLD (core). Prepare YOLO format:

```bash
python scripts/prepare_bosch.py \
  --input ../bstld-DatasetNinja \
  --output data/bosch
python scripts/verify_leakage.py --data-root data/bosch
```

## Quick Start

```bash
# Smoke train (1–2 epochs)
bash scripts/smoke_train.sh

# B0 baseline
python -m tinylight_mamba.train \
    --config configs/model/b0_yolo26.yaml \
    --dataset-config configs/dataset/bosch.yaml \
    --output-dir results/baseline

# Evaluate (re-injects gate from config when needed)
python -m tinylight_mamba.evaluate \
    --model results/baseline/weights/best.pt \
    --config configs/model/b0_yolo26.yaml \
    --output-dir results/baseline/eval

# Ablations (replaces Colab notebooks)
python -m tinylight_mamba.run_ablation --which a1_scale --seeds 0
python -m tinylight_mamba.run_ablation --which a4_matched --seeds 0,1,2
```

## Sol1 server

```bash
# After SSH key setup (never put passwords in scripts):
bash scripts/sol1_sync.sh
bash scripts/sol1_train.sh smoke
```

## Tests

```bash
pytest tests/ -v
```

## Documentation

- [`../docs/CONTEXT.md`](../docs/CONTEXT.md) — Living project context
- [`../docs/TinyLight_Mamba_Research_Plan.md`](../docs/TinyLight_Mamba_Research_Plan.md) — Research plan
- [`../docs/PROJECT_SPEC.md`](../docs/PROJECT_SPEC.md) — Project specification
- [`../docs/TinyLight_Mamba_Implementation_Plan.md`](../docs/TinyLight_Mamba_Implementation_Plan.md) — Implementation plan
- [`../papers/`](../papers/) — Source PDFs (Mamba-YOLO, LGHVSS, Persistence)
