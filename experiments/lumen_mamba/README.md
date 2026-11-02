# LUMEN-Mamba

Isolated YOLO26n detector with coarse axial Mamba context fused into the F3 neck skip. Supports baseline, CNN control, Mamba2 and optional additive tiny NWD. No edits to the existing training pipeline. Research plan: [PLAN](docs/PLAN.md), [sources](docs/LITERATURE.md).

## Environment

On sol1 run `source scripts/server_env.sh` (sets CC=/usr/bin/gcc-12 for Triton JIT). Use the existing `tinylight-mamba` conda environment; Ultralytics API pinned to **8.4.175**. CUDA validation uses torch 2.6.0+cu124 and mamba-ssm 2.2.4. Keep `src` on PYTHONPATH for loading serialized checkpoints. Do not load untrusted checkpoints. No dependency upgrades are required on the current server.

```bash
cd /path/to/experiments/lumen_mamba
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python tests/check_blocks.py
python tests/integration.py             # synthetic CPU train/reload/evaluate
CUDA_VISIBLE_DEVICES=0 python tests/cuda_smoke.py
```

## Train

Run from this folder, with absolute data/weights paths. Each output must be new; locks prevent duplicate writers. Resume requires original config/data YAML and a resumable `weights/last.pt`; completed checkpoints stripped by Ultralytics cannot resume.

```bash
CUDA_VISIBLE_DEVICES=0 python -m lumen_mamba.train \
 --config configs/mamba2.json \
 --data /mnt/data8tb/huydq/datasets/bosch/data_tune.yaml \
 --weights /mnt/data8tb/huydq/projects/tinylight-mamba/yolo26n.pt \
 --output "$PWD/results/mamba2_s0" \
 --epochs 30 --imgsz 1536 --batch 2 --seed 0 --device 0
```

Use `configs/baseline.json`, `cnn_control.json`, `mamba2_nwd.json` for the other implemented arms. These controls are not automatically parameter-matched; measure and tune width before scientific comparisons. Native optimizer includes every trainable adapter parameter (asserted). The optional loss wraps every native box-loss branch and preserves the other native terms. Coefficient is applied inside the native box term, therefore also receives the native box gain.

## Evaluate and profile

```bash
python -m lumen_mamba.evaluate --weights results/mamba2_s0/weights/best.pt \
 --data /mnt/data8tb/huydq/datasets/bosch/data_tune.yaml \
 --output results/mamba2_s0/val_native --device 0
python -m lumen_mamba.profile --weights results/mamba2_s0/weights/best.pt \
 --output results/mamba2_s0/profile.json --device cuda:0
```

Native evaluation writes **metrics_native.json**, not comparable to shared tiny-bucket scores. For the existing project scorer:

```bash
TINY_ROOT=/mnt/data8tb/huydq/projects/tinylight-mamba \
DATA=/mnt/data8tb/huydq/datasets/bosch/data_tune.yaml \
WEIGHTS="$PWD/results/mamba2_s0/weights/best.pt" \
OUTPUT="$PWD/results/mamba2_s0/val_shared" \
CUDA_VISIBLE_DEVICES=0 bash scripts/score_shared.sh
```

Test requires explicit `--allow-test` or `ALLOW_TEST=1`; keep test closed during selection. Shared scorer integration uses the existing project's scripts; validate on a frozen checkpoint before comparing numbers. Profiling reports model-only FP32 batch1; GPU sharing invalidates dedicated latency comparisons.

## Implementation boundaries

YOLO26n F3/F4 graph indices are validated; other YOLO architectures are rejected. Adapter changes the F3 skip, not F4/F5 backbone computation. Mamba has no CPU fallback. Mamba parameters stay FP32 through model.half() to support Ultralytics checkpoint/EMA conversions. Axial headdim=8 and non-fused combined path avoid causal-conv stride constraints observed on the server. Hidden width must be a positive multiple of 32.

Implemented: trainer, checkpoint model, optional loss, native evaluation, shared scoring launcher, profiling, controls and smoke tests. Not implemented: attention arm, context intervention suite, automatic multi-GPU scheduler, ONNX/TensorRT export, exhaustive data manifest hashes. They remain research-plan tasks. No claim that the model improves accuracy; full-resolution memory/throughput still needs pilot measurement. No full training job was started in this coding session.
