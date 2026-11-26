# 2026-11-01 server screening

Root: `/mnt/data8tb/huydq/projects/tinylight-mamba/experiments/lumen_mamba`.

| GPU | Worker PID | Run order |
|---|---|---|
| 0 | 592547 | mamba2_1536_b2_30ep_s0 |
| 1 | 591107 | baseline_1536_b2_30ep_s0 → cnn_control_1536_b2_30ep_s0 |

All runs: pretrained YOLO26n, 30 epochs, 1536 pixels, batch2, seed0, native loss, workers0. Training uses Bosch train_tune; validation val_seq. Test remains unused. CNN control is not yet parameter matched. Each successful train is followed by shared validation scoring. Source snapshot: results/launch_20261101/source.tar.gz.

Pilot: 3 actual loss/backward/optimizer steps + EMA + batch4 inference; peak allocated Mamba2373MiB, CNN2133MiB. These are code/memory checks using synthetic data, not model accuracy.

Logs: results/launch_20261101/gpu0.log, gpu1.log, <run>.train.log, <run>.eval.log. Run state: results/<run>/status.json. No old jobs interrupted.

## 2026-11-02: seed 1 confirmation / negative-result check

Seed0 validation shared scorer: baseline tiny AP50=0.5307, mAP50=0.62877; CNN tiny=0.5323, mAP50=0.62831; Mamba tiny=0.4993, mAP50=0.61213. Mamba fails the promotion gate, so no 100ep or NWD escalation. User requested further GPU use; repeat the three fixed recipes on seed1 to check reproducibility of the negative result. GPU0 Mamba1; GPU1 baseline1 then CNN1. Logs results/launch_20261102. Do not select on test.

## 2026-11-02 22:43 — complete all seed2 controls

User requested continuing all runs using spare server capacity. Started seed2 baseline/CNN/Mamba concurrently on GPU0, preserving 30ep/1536/batch2/native loss and existing seed1 jobs. Worker PIDs baseline1805943, CNN1805944, Mamba1805946. Logs results/launch_20261102_seed2_{baseline,cnn_control,mamba2}/. GPU1 had only ~2.4GB free due to vLLM, so no extra allocation there. These complete the fixed three-seed screening matrix; no automatic promotion to 100ep/NWD and no test selection.

## 2026-11-03 15:00 (+07) — all screening complete; diagnostic continuation

All 9 screening runs and shared validation scores are SUCCESS. Three-seed tiny class-aware AP50 mean: baseline 0.52477, CNN 0.52330, Mamba 0.50950. Mamba did not pass the promotion gate; no automatic 100ep/NWD training escalation.

Per user request to continue on both GPUs, launched validation-only adapter interventions: GPU0 Mamba seeds0/1/2, GPU1 CNN seeds0/1/2, each full → no_context (alpha=0) → no_adapter (alpha=beta=0). These modify loaded parameters in memory only; saved checkpoints and training code remain unchanged. Full repeats must match prior shared-scorer mAP50 and tiny AP50 within 1e-4 or the worker stops. Interventions are inference diagnostics, NOT retrained ablations or proof of causal context use.

Server logs/output: `experiments/lumen_mamba/results/diagnostics_20261103/`. Worker PIDs: GPU0 2924209, GPU1 2924306. Initial child PIDs 2924238 and 2924325; both confirmed running on their respective GPUs. CPU intervention identity/local-correction checks passed before deployment. Workers check ≥6000 MiB free and preserve unrelated processes. Each GPU runs nine evaluations, 719 validation images per evaluation. No test evaluation.

Local frozen 9-run metrics and summary: `reports/lumen_progress_20261103/`. New scripts: `scripts/diagnose_adapter.py`, `scripts/diagnostic_worker.sh`. No duplicate SUCCESS training jobs launched.

### Diagnostic completion verified 2026-11-03

All 18 diagnostics SUCCESS (719 validation images each). GPU1 finished 15:05:17 +07, GPU0 15:06:28 +07. Mamba no_context−full tiny deltas s0/s1/s2: −0.06/−0.49/+0.76 percentage points, mean +0.07; no_adapter mean +0.11. CNN no_context mean −0.7467 points, driven mainly by seed2. No stable Mamba context benefit established; inference intervention is not a retrained ablation. Snapshot/paired summary at `reports/lumen_progress_20261103/diagnostic_*.json`. Next plan: `docs/NEXT_PHASE_PLAN_20261103.md`. No new training launched during planning.
