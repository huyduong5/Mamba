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
