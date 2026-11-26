# 04/11/2026 — first training trial

Previous session completed CPU/integration tests and two CUDA pilots only; no full training was launched then.

Launched at13:58:29 (+07) on04/11/2026:

- GPU0 local_only seed0, worker4111413.
- GPU1 detail_only seed0, worker4111414.

Protocol30ep/1536/batch2/native loss, pretrainedYOLO26n, Bosch train_tune→val_seq, workers0. Common scorer queued after each train. Logs `results/launch_20261104/`. PAR and other workloads preserved; current training shares device compute.

Startup verified14:00:52(+07): both reached actual training epoch1/30, local130/2187 batches, detail122/2187 batches. Loss components finite in logs; GPU_mem reported2.31/2.34GiB. Train child PIDs4111443/4111444. Early speed~3.8–4.0batch/s under shared load, not yet a reliable full-run ETA. Startup snapshot saved locally at `reports/lumen_detail_trial_20261104/startup_status.json`.

## 05/11/2026 00:46 (+07) — complete seeds1/2

Seed0 train+shared validation SUCCESS: local-only tinyAP50=.5076, mAP50=.61315682; detail-only tiny=.5007, mAP50=.61107124. Both below baseline seed0 tiny=.5307. Continue fixed recipes across seeds1/2 for reproducibility; no new module/loss or promotion.

- GPU0 queue321479: detail_only seed1 → local_only seed2.
- GPU1 queue321480: local_only seed1 → detail_only seed2.

Same30ep/1536/batch2/native loss/pretrained/workers0. Two queues serialize one job per GPU and shared validation after each train. Source/config snapshot and logs: `results/launch_20261105/`. Queue stops on failure; no overwrite/resume of existing runs. Local record: `reports/lumen_detail_trial_20261105/snapshot.json`.

## 05/11/2026 — all six training runs complete; resolution diagnostic

All local/detail seeds0/1/2 SUCCESS with shared validation, queues finished09:54:52(GPU0) and10:03:40(GPU1), +07. Tiny mean±sample std: local51.03±1.44%, detail51.11±0.99%; overall61.26±0.71% and61.46±0.31%. Both below baseline tiny52.48%, so no context/100ep promotion.

User asked to continue models. Launched planned validation resolution diagnostic at13:26:57(+07): GPU0 worker436788 seeds0→2, GPU1 worker436789 seed1, baseline checkpoints. Each repeats full-image control (must match stored scorer within1e-4) then tiled+full inference: original tile640, stride512, input1536, conf.001, per-tile/native NMS.7, class-aware final NMS.7/max_det300. Custom implementation inspired by SAHI, not official SAHI reproduction. All image pixels covered; coordinate mapping and class-aware dedup CPU tests PASS. No train/test or weight updates. Timing includes shared GPU contention and must not be used as exclusive latency evidence.

Server `results/tiled_20261105/` contains worker logs, manifests, per-mode predictions/metrics and status. Local completed training snapshot: `reports/lumen_detail_trial_20261105/completed_metrics.json`, summary `COMPLETED_SUMMARY.md`.
