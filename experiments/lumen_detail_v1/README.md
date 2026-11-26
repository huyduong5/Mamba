# LUMEN-Detail v1: initial controlled trial

Isolated YOLO26n pretrained skip adapters, native loss, Bosch 4-class contract. No Mamba or custom NWD in this first trial.

- `local_only`: F3 → 1x1 projection(hidden48) → depthwise3x3 → SiLU → 1x1 → beta residual. Adapter:12,945 parameters.
- `detail_only`: F2 → pixel-unshuffle2 → same path(hidden32) → beta residual into F3. Adapter:12,769 parameters.
- Difference in adapter parameter counts:1.38%, within5%. No inactive padding parameters.
- F3 skip is changed after F4 is computed; backbone F4/F5 remain on their original path. F2/F3 stride/shape assertions guard graph compatibility.
- Beta starts0.01. Loss/head/assignment are native Ultralytics8.4.175; YOLO26 reg_max1 means third regression component is L1.

## Validation completed

CPU: zero-residual equivalence, finite/nonzero adapter gradients, checkpoint serialization/reload, synthetic full trainer epoch + best checkpoint + predict.

Server CUDA:3 full-resolution1536/batch2 AMP forward/backward/optimizer steps, EMA copy and batch4 inference. Peak allocation local1961.56MiB, detail1990.74MiB. These are engineering checks on synthetic data, not accuracy results.

## Trial launched 04/11/2026

Server root: `/mnt/data8tb/huydq/projects/tinylight-mamba/experiments/lumen_detail_v1`.

| GPU | Recipe | Seed | Epochs | Size | Batch |
|---|---|---:|---:|---:|---:|
| 0 | local_only | 0 | 30 | 1536 | 2 |
| 1 | detail_only | 0 | 30 | 1536 | 2 |

Both use `/mnt/data8tb/huydq/datasets/bosch/data_tune.yaml`, pretrained `yolo26n.pt`, workers0, native loss, AMP. They share GPUs with existing workloads. No test selection or automatic promotion.

Logs/source snapshot/launch metadata: `results/launch_20261104/`. Each run has `manifest.json`, `status.json`, `model_audit.json`, weights and results.csv. After train the worker exports validation predictions and uses the project's common scorer to write `val_shared/metrics_scorer.json`.

The first trial covers seed0 only. Results must not be treated as three-seed evidence; complete seeds1/2 before making improvement claims. Resume is explicitly disabled until E2E schedule restoration has been validated; preserve failed/interrupted outputs and inspect before deciding recovery. Do not overwrite existing runs.

## Commands

```bash
source scripts/server_env.sh
bash scripts/screen_worker.sh 0 local_only 0
bash scripts/screen_worker.sh 1 detail_only 0
```

Workers use a per-run flock and wait for8GiB free before launch. They do not stop other users' processes. This is a conservative startup check, not a guarantee of exclusive compute or future memory availability.
