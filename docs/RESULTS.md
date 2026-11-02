# TinyLight-Mamba Results

> **2026-10-31 live server audit:** exported [report](../results/sol1_20261031/REPORT.md), [CSV](../results/sol1_20261031/baseline_results.csv), and 122 metric files with provenance. Final table unchanged from the completed baseline comparison: 22 test runs. Missing Mamba-YOLO-T seeds 1/2 are queued on GPU 0/1, waiting for existing PAR jobs; not yet trained. See server `results/completion_20261031/`.

> Living results log. **Only copy numbers from `metrics.json` / aggregate scripts** — never from chat logs.  
> Research gate: label audit PASS + real `ap_by_bucket` + (if claiming loss) AS-NWD ablation numbers.

## Environment

| Field | Value |
|---|---|
| Server | sol1.swin.edu.vn:8000 |
| Date | 2026-10-12 |
| Git hash | TBD (fill at Research-Done) |
| imgsz | 1280 |
| Epochs | 100 (core); loss ablation ≤30 |
| Seeds | 0,1,2 |

## Label audits

| Dataset | Verdict | Artefact |
|---|---|---|
| Bosch | PASS | `docs/LABEL_AUDIT_BOSCH.md` / `results/label_audit_bosch*.json` |
| LISA (nc=3 go/stop/warning) | PASS | `docs/LABEL_AUDIT_LISA.md` + `results/label_audit_lisa.json` |
| S2TLD (YOLO-4 after prepare) | PASS | `docs/LABEL_AUDIT_S2TLD.md` + `results/label_audit_s2tld.json` |

## Tuning on held-out val (plan "Tune on held-out val", started 2026-10-18)

Every number in this section is on `val_seq`, never on test, until the final step. Selection objective: class-aware tiny AP50 (`ap_by_bucket_cls.tiny`); guard: 4-class mAP50 may not drop more than 1 point against the reference; a change is kept only if it beats the reference by more than the Phase 2 noise floor (`max(std, 0.01)`). Leaderboards: sol1 `results/sweeps/<stage>/leaderboard.csv`, verdicts in `summary.json`.

### Split (`scripts/make_bosch_val_split.py`, sol1 `<bosch>/splits/split_report.json`)

| Side | Bags | Images | Boxes off / green / red / yellow | tiny / small / medium / large |
|---|---|---|---|---|
| train_tune | 5 | 4374 | 511 / 4679 / 3623 / 371 | 5773 / 2467 / 938 / 6 |
| val_seq | `2015-10-05-10-52-01_bag`, `2015-10-05-11-26-32_bag` | 719 (14.1%) | 215 / 742 / 541 / 73 | 998 / 430 / 143 / 0 |

Whole bags only; 0 shared bags, 0 shared image MD5. Picked as the bag subset (10–15% of images, all four classes present) whose class and bucket mix is closest to all of train. `off` is over-represented in val (13.7% of val boxes vs 5.6% in train_tune), which makes off AP on val less noisy but means val mAP50 is pulled down by off more than test is.

### Evaluator (2026-10-18)

`ap_by_bucket.py` now reads split lists from the data YAML, matches at IoU 0.5 and 0.75, and reports class-agnostic (old) and class-aware (new) bucket AP; `evaluate.py` adds `--data-yaml`, `--split`, per-class mAP50 and mAP50 without `off`. Regression check on the old B0 seed0 checkpoint, test split (evaluator check only, not used for any choice; `results/evaluator_check/b0_seed0_test/metrics.json`):

| Metric | tiny | small | medium |
|---|---|---|---|
| agnostic AP50 (old metric) | 0.7479 | 0.8983 | 0.8191 |
| class-aware AP50 | 0.5992 | 0.6891 | 0.5502 |
| class-aware AP75 | 0.1754 | 0.5184 | 0.4532 |

Agnostic numbers match the earlier eval exactly. mAP50 0.6431, mAP50 without off 0.8568. Tiny class-aware AP drops from 0.60 to 0.18 between IoU 0.5 and 0.75 while small only drops 0.69 → 0.52.

### Tooling

`train.py --data-yaml`, `--set KEY=VALUE` (Ultralytics args, typos and wrapper-owned keys rejected), `--loss-set KEY=VALUE` (TinyLight loss fields). `scripts/sweep.py` runs a sweep file, `scripts/run_sweeps.sh` chains sweep files on one GPU. The TinyLight box loss is now installed after `set_class_weights()`, because the criterion copies `cls_pw` class weights when it is built.

Phase 3a grid deviates from the plan text: `optimizer=auto` resolves to AdamW lr0 0.00125, momentum 0.9 at this dataset size, so lr0 0.001 would repeat the reference; the grid is {0.0005, 0.002, 0.004} with AdamW, momentum 0.9.

### Phase 2 — B0 noise floor (val_seq, 30 epochs, `results/sweeps/p2_baseline`)

| Run | tiny cls AP50 | tiny cls AP75 | small cls AP50 | medium cls AP50 | mAP50 | mAP50 no off | off AP50 | tiny agnostic AP50 |
|---|---|---|---|---|---|---|---|---|
| seed 0 | 0.5242 | 0.1947 | 0.7727 | 0.7879 | 0.6420 | 0.7016 | 0.4630 | 0.7548 |
| seed 1 | 0.5121 | 0.2149 | 0.7637 | 0.8618 | 0.6288 | 0.6857 | 0.4582 | 0.7423 |
| seed 2 | 0.4982 | 0.1813 | 0.7680 | 0.8112 | 0.6347 | 0.6930 | 0.4599 | 0.7484 |
| **mean ± std** | **0.5115 ± 0.0130** | 0.1970 ± 0.0169 | | | 0.6352 ± 0.0066 | | | |

Noise floor for every later stage: **0.013** on class-aware tiny AP50 (`results/sweeps/noise_floor.json`). On val, `off` reaches AP50 ≈ 0.46 (it was ≈ 0.002 on test), because val holds whole bags where off lamps are common; val and test are different drives and their absolute numbers are not comparable.

### Phase 3a — learning rate (AdamW, momentum 0.9, `results/sweeps/p3a_lr`)

| lr0 | tiny cls AP50 | Δ vs B0 mean | tiny cls AP75 | mAP50 | verdict |
|---|---|---|---|---|---|
| auto = 0.00125 (B0) | 0.5115 | — | 0.1970 | 0.6352 | reference |
| 0.0005 | 0.5040 | −0.8 | 0.1903 | 0.6330 | no_gain |
| 0.002 | 0.5238 | +1.2 | 0.1957 | 0.6498 | no_gain (below 1.3) |
| 0.004 | 0.5070 | −0.5 | 0.2076 | 0.6393 | no_gain |

The recipe keeps lr0 = auto.

### Phase 3b–3e — schedule, resolution, augmentation, loss gains (`results/sweeps/p3*`)

Each row is one change from the B0 default, seed 0, compared with the B0 3-seed mean (tiny 0.5115, mAP50 0.6352); noise floor 1.3 points.

| Change | tiny cls AP50 | Δ | tiny cls AP75 | small cls AP50 | mAP50 | verdict |
|---|---|---|---|---|---|---|
| cos_lr | 0.4878 | −2.4 | 0.2006 | 0.7585 | 0.6485 | no_gain |
| **imgsz 1536** | **0.5595** | **+4.8** | 0.2193 | 0.7642 | 0.6510 | **keep** |
| scale 0.3 | 0.5038 | −0.8 | 0.1786 | 0.7654 | 0.6295 | no_gain |
| close_mosaic 5 | 0.5347 | +2.3 | 0.2028 | 0.7818 | 0.6442 | keep alone |
| mixup 0.1 | 0.5076 | −0.4 | 0.2105 | 0.7749 | 0.6443 | no_gain |
| hsv_v 0.2 | 0.5041 | −0.7 | 0.1912 | 0.7735 | 0.6448 | no_gain |
| box 10 | 0.5119 | +0.0 | 0.1969 | 0.7667 | 0.6336 | no_gain |
| cls 1.0 | 0.5244 | +1.3 | 0.2010 | 0.7574 | 0.6395 | no_gain (= floor) |
| cls_pw 0.5 | 0.5041 | −0.7 | 0.1973 | 0.7367 | 0.6312 | no_gain |

3e, the two keepers stacked (imgsz 1536 + close_mosaic 5) against imgsz 1536 alone: tiny 0.5418 vs 0.5595 (−1.8), AP75 0.2284 vs 0.2193, mAP50 0.6549 vs 0.6510 → no_gain, close_mosaic dropped. **Phase 3 recipe = B0 default + imgsz 1536** (`configs/model/b0_tuned.yaml`). imgsz 1536 ran at batch 8 (no OOM halving).

Deviations: the variants were run from the B0 default in parallel rather than strictly one after another, then the two keepers were combined and checked (3e). Eval DataLoader deadlocked twice (8 and 2 workers); eval now loads in-process (`--workers 0`, about 2 minutes on val at 1536).

### Phase 4a — box loss on the Phase 3 recipe (`results/sweeps/p4a_boxloss`)

Objective here is class-aware tiny AP75 (noise floor 0.0169 from Phase 2); tiny AP50 may not drop by more than 0.013. Reference: imgsz 1536 without a TinyLight loss. All three runs log "TinyLight box loss installed on 2 head branch(es)"; `configs/loss/tinylight.yaml` defaults (size weight alpha 0.5).

| Box loss | tiny cls AP75 | Δ | tiny cls AP50 | small cls AP50 | mAP50 | off AP50 | verdict |
|---|---|---|---|---|---|---|---|
| none (imgsz 1536) | 0.2193 | — | 0.5595 | 0.7642 | 0.6510 | | reference |
| NWD, C = 12.8 | 0.2002 | −1.9 | 0.5343 | 0.7725 | 0.6460 | 0.4647 | no_gain |
| AS-NWD | 0.1846 | −3.5 | 0.5364 | 0.7690 | 0.6443 | 0.4829 | no_gain |
| dual (AS-NWD + Inner-IoU) | 0.2089 | −1.0 | 0.5495 | 0.7755 | **0.6654** | 0.5195 | no_gain |

None of the Wasserstein box losses improves tiny localization on val; plain AS-NWD is the worst at AP75. `dual` raises mAP50 by 1.4 points (mostly through `off`, 0.52) but that is not the objective. Phase 4b tunes kappa / C_min / alpha on `dual`.

### Phase 4b — AS-NWD knobs on `dual` (`results/sweeps/p4b_asnwd`)

| Change from `dual` defaults | tiny cls AP75 | Δ vs imgsz 1536 | tiny cls AP50 | mAP50 | verdict |
|---|---|---|---|---|---|
| kappa 1.0 | 0.2111 | −0.8 | 0.5342 | 0.6587 | no_gain |
| kappa 2.0 | 0.2188 | −0.1 | 0.5518 | 0.6562 | no_gain |
| C_min 2 | 0.2287 | +0.9 | 0.5471 | 0.6515 | no_gain (< 1.7) |
| alpha 0 (no size weight) | 0.2033 | −1.6 | 0.5436 | 0.6570 | no_gain |

Phase 4 conclusion: no box loss and no AS-NWD setting improves class-aware tiny AP75 on val beyond noise. The localization gap (tiny AP50 ≈ 0.55 vs AP75 ≈ 0.22) is not closed by the loss.

### Phase 5 — architecture on the Phase 3 recipe (no TinyLight loss, since Phase 4 kept none)

| Run | params_M | tiny cls AP50 | Δ | tiny cls AP75 | mAP50 | verdict |
|---|---|---|---|---|---|---|
| gmsppf vs imgsz 1536 | 2.80 (+10.4%) | 0.5447 | −1.5 | 0.2367 | 0.6555 | no_gain, over budget |
| p2_control (batch 4) | 2.52 | 0.5023 | — | 0.2065 | 0.6191 | reference for offpath_p2 |
| offpath_p2 (batch 4) vs p2_control | 2.55 | 0.5035 | +0.1 | 0.1985 | 0.6253 | no_gain |

The off-path P2 scan is indistinguishable from the same P2 head without it, and both P2 runs sit well below B0 + imgsz 1536 (0.5595), so the P2 head itself costs tiny AP on val at this recipe (batch-4 caveat).

### Phase 6 step 1 — confirm the top two (`results/sweeps/p6_confirm/summary.json`)

Top two by class-aware tiny AP50 within the parameter budget: `imgsz1536` (0.5595) and `dual_kappa2` (0.5518). Rule fixed before the numbers: `dual_kappa2` wins only if its 3-seed mean beats `imgsz1536` by more than the noise floor with mAP50 within 1 point; otherwise `imgsz1536` (no custom loss) goes to the 100-epoch × 3-seed final.

| Config (30 epochs, val) | tiny cls AP50 per seed | mean ± std | tiny cls AP75 | mAP50 |
|---|---|---|---|---|
| B0 default (imgsz 1280) | 0.5242 / 0.5121 / 0.4982 | 0.5115 ± 0.0130 | 0.1970 ± 0.0169 | 0.6352 ± 0.0066 |
| B0 + imgsz 1536 | 0.5595 / 0.5606 / 0.5245 | **0.5482 ± 0.0205** | 0.2161 ± 0.0036 | 0.6557 ± 0.0044 |
| B0 + imgsz 1536 + dual (kappa 2) | 0.5518 / 0.5551 / 0.5465 | 0.5511 ± 0.0043 | 0.2164 ± 0.0065 | 0.6567 ± 0.0010 |

`dual_kappa2` is +0.3 points over `imgsz1536`, below the 1.3 noise floor → **winner: B0 + imgsz 1536**. Over the B0 default it is +3.7 tiny AP50 (3-seed means), +1.9 tiny AP75 and +2.1 mAP50. Seed 2 of `imgsz1536` (0.5245) is the low outlier; the dual loss lowers seed variance but not the mean.

### Phase 6 step 2 — final training, 100 epochs × 3 seeds (val_seq)

| Arm | tiny cls AP50 per seed | mean ± std | tiny cls AP75 | mAP50 per seed |
|---|---|---|---|---|
| B0 default, imgsz 1280 (`p6_b0_100ep`) | 0.5186 / 0.5383 / 0.5087 | 0.5219 ± 0.0151 | 0.1999 ± 0.0084 | 0.6509 / 0.6449 / 0.6446 |
| B0 + imgsz 1536 (`p6_winner_100ep`) | 0.5577 / 0.5329 / 0.5567 | 0.5491 ± 0.0140 | 0.2102 ± 0.0015 | 0.6737 / 0.6486 / 0.6651 |

On val the winner is +2.7 tiny AP50 and +1.6 mAP50 (means) at 100 epochs, about the same gap as at 30 epochs.

### Phase 6 step 3 — test, evaluated once (`results/final_test/summary.json`, 2026-10-23)

8334 test images, `conf=0.001`, NMS IoU 0.7, class-aware bucket AP unless marked agnostic. Mean ± std over 3 seeds, 100 epochs on train_tune, best.pt chosen on val_seq. No setting was changed after these numbers.

| Metric (test) | B0 default, 1280 | B0 + imgsz 1536 | Δ |
|---|---|---|---|
| mAP50 (4 classes) | 0.6281 ± 0.0186 | **0.6496 ± 0.0156** | +2.2 |
| mAP50 without off | 0.8354 ± 0.0223 | **0.8607 ± 0.0180** | +2.5 |
| mAP50-95 | 0.2938 ± 0.0043 | **0.3111 ± 0.0096** | +1.7 |
| tiny AP50 (objective) | **0.5914 ± 0.0082** | 0.5850 ± 0.0220 | −0.6 |
| tiny AP75 | **0.1361 ± 0.0399** | 0.1186 ± 0.0058 | −1.7 |
| small AP50 | 0.6721 ± 0.0130 | **0.6965 ± 0.0203** | +2.4 |
| medium AP50 | 0.6288 ± 0.0589 | **0.8079 ± 0.0792** | +17.9 |
| tiny AP50, agnostic | 0.7444 ± 0.0092 | 0.7461 ± 0.0204 | +0.2 |

Per seed, mAP50 B0 → winner: 0.6117 → 0.6516, 0.6244 → 0.6331, 0.6483 → 0.6641 (higher on every seed pair). Tiny AP50: 0.5968 → 0.5606, 0.5820 → 0.5913, 0.5955 → 0.6032 (mixed). Per-class mAP50 for the winner: green 0.905, red 0.770, yellow 0.907, off 0.016 (B0: 0.890 / 0.756 / 0.860 / 0.006).

**Conclusion.** imgsz 1536 is a real overall improvement on test (+2.2 mAP50, +1.7 mAP50-95, better small and medium, consistent across seeds) at the same 2.54M parameters. It does **not** improve the objective it was selected for: tiny AP50 on test is unchanged within noise and tiny AP75 is slightly lower. The +2.7 tiny gain seen on val (two bags, 998 tiny boxes) did not transfer to the test drive. No configuration from this plan, loss or architecture, improves tiny traffic lights on test. `off` stays near 0 on test (0.016) although it reaches ≈0.5 on val, so val and test differ strongly for that class.

The P2 pair runs at batch 4 (≈6 GB at 1536): batch 8 needs ≈18 GB and the shared GPU0 had ≈12 GB free for over two hours. Ultralytics accumulates gradients to nbs=64 in both cases; only BatchNorm batch statistics differ. offpath_p2 is judged against p2_control at the same batch.

### Phase 6 control arm — B0 default, 100 epochs (`results/sweeps/p6_b0_100ep`, val only)

| Seed | tiny cls AP50 | tiny cls AP75 | small cls AP50 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| 0 | 0.5186 | 0.2093 | 0.7401 | 0.6509 | 0.3560 |
| 1 | 0.5383 | 0.1973 | 0.7367 | 0.6449 | 0.3444 |
| 2 | 0.5087 | 0.1930 | 0.7396 | 0.6446 | 0.3440 |
| mean ± std | 0.5219 ± 0.0151 | 0.1999 ± 0.0084 | | 0.6468 ± 0.0036 | |

Training 100 instead of 30 epochs adds only +1.0 tiny AP50 point (0.5115 → 0.5219) on val. Seed 2's first eval hung in a 2-worker DataLoader (the queue started before the `--workers 0` change) and was re-run.

## Baseline comparison (plan "Baseline comparison plan", started 2026-10-23)

Same protocol as the tuning plan: train on train_tune, choose on val_seq, test once per final checkpoint. Models: YOLOv8n, YOLOv9t, YOLOv10n, YOLO11n, YOLO12n (Ultralytics 8.4.175, official COCO weights, `configs/model/baselines/`), YOLO26n (already done), Mamba-YOLO-T (official repo `HZAI-ZJNU/Mamba-YOLO` at commit 51f7be9, Ultralytics fork 8.2.29, own conda env `mambayolo`).

### B1 — pipeline check

`resolve_yolo_checkpoint` used to send every unknown `base` to `yolo26n.pt`; a `weights:` key now wins over every other rule (pytest per model). CPU smoke (`configs/sweeps/bl_smoke.yaml`) and the sol1 memory probe (`configs/sweeps/bl_memprobe.yaml`, 1 epoch on 5% of train_tune, imgsz 1536, batch 8):

| Model | params at nc=4 (train graph) | COCO tensors transferred | peak GPU_mem at 1536, batch 8 |
|---|---|---|---|
| YOLOv8n | 3,011,628 | 349/355 | 5.66 GB |
| YOLOv9t | 2,006,188 | 1333/1339 | 7.21 GB |
| YOLOv10n | 2,708,600 | 583/595 | 8.88 GB |
| YOLO11n | 2,590,620 | 493/499 | 7.37 GB |
| YOLO12n | 2,568,828 | 685/691 | OOM at ~11 GB, halved to batch 4 |
| Mamba-YOLO-T | 5,986,132 (13.6 GFLOPs at 640) | none (random init) | OOM at batch 8 and 1280 |

The LGHVSS table lists 2.5M for YOLOv9t and 2.57M for YOLOv10n; Ultralytics lists 2.0M and 2.3M. Our counts follow Ultralytics; YOLOv10n's training graph also carries the one-to-many head. Each shared GPU keeps ~12 GB for other users, so **YOLO12n runs at batch 4 for both resolutions** (`bl_screen_c`) and **Mamba-YOLO-T at batch 4, halved to 2 on OOM** (`scripts/run_mamba_yolo.sh`). Ultralytics accumulates gradients to nbs=64 in every case; BatchNorm batch statistics differ.

### B2 — Mamba-YOLO-T and the shared scorer

- Env: `scripts/setup_mamba_yolo_env.sh` (python 3.11, torch 2.3.0+cu121, conda nvcc 12.1 and GCC 11 because sol1 has nvcc 12.0 and no g++; `selective_scan` core/ndstate/oflex built for sm_89). The repo publishes **no COCO weights**, so Mamba-YOLO-T trains from random init while every YOLO baseline starts from COCO. `scripts/mamba_yolo_train.py` calls `YOLO(cfg).train` with Ultralytics defaults (the repo script forces SGD, batch 512).
- Scoring: `scripts/export_predictions.py` (runs in either env, same `predict_all` as `evaluate.py`) → `scripts/score_predictions.py` (Ultralytics `match_predictions` + `ap_per_class`, and `score_buckets`).
- Scorer check on YOLO26n imgsz 1536 (`p3b_imgsz/imgsz1536`, val, `results/scorer_check`): all bucket APs identical to `evaluate.py` at IoU 0.5 and 0.75, agnostic and class-aware. mAP50 is **0.6373 vs 0.6510 (−0.014)**, mAP50-95 −0.008, worst on the rare classes (off −0.024, yellow −0.038): per-image `predict` differs from `model.val()` in preprocessing and duplicate-label handling. This misses the plan's 0.005 tolerance, so the final comparison table takes mAP **from the scorer for every model**, YOLO26n included; `model.val()` mAP is listed separately for the Ultralytics 8.4 models.

### B3 — recipe screening (30 epochs, seed 0, val_seq; `results/sweeps/bl_recipes.json`)

Rule: 1536 only if class-aware tiny AP50 beats 1280 by more than 0.013 and mAP50 does not drop by more than 1 point. YOLO26n numbers come from the tuning plan (`p2_baseline` seed 0, `p3b_imgsz`).

| Model | tiny AP50 1280 → 1536 | tiny AP75 1280 → 1536 | mAP50 1280 → 1536 | batch | recipe |
|---|---|---|---|---|---|
| YOLOv8n | 0.5079 → 0.5308 | 0.1941 → 0.2159 | 0.6297 → 0.6383 | 8 | 1536 |
| YOLOv9t | 0.5006 → 0.5143 | 0.1865 → 0.1969 | 0.5709 → 0.6410 | 8 | 1536 |
| YOLOv10n | 0.5109 → 0.5270 | 0.1894 → 0.2030 | 0.6348 → 0.6448 | 8 | 1536 |
| YOLO11n | 0.4994 → 0.5029 | 0.1828 → 0.1896 | 0.6228 → 0.6187 | 8 | **1280** |
| YOLO12n | 0.4992 → 0.5317 | 0.1724 → 0.1899 | 0.6183 → 0.6561 | 4 | 1536 |
| YOLO26n | 0.5242 → 0.5595 | 0.1947 → 0.2193 | 0.6420 → 0.6510 | 8 | 1536 |
| Mamba-YOLO-T (random init) | 0.3672 → 0.4067 | 0.1093 → 0.0952 | 0.4678 → 0.4945 | 4 / **2** | 1536 |

1536 helps every model except YOLO11n. Mamba-YOLO-T, trained from scratch for 30 epochs, is far behind every COCO-initialised YOLO (tiny AP50 0.41 vs 0.50–0.56, mAP50 0.49 vs 0.62–0.66); at 1536 it ran out of memory at batch 4 and was retrained at batch 2, which took 8.6 h for 30 epochs. Its mAP50 comes from `score_predictions.py`, the YOLO rows from `model.val()` (the scorer reads about 1.4 points lower on YOLO26n), which only matters within a model, where both use the same path.

### B4 — final runs (started 2026-10-24 16:58)

`configs/sweeps/bl_final_<model>.yaml` from `scripts/make_final_sweeps.py`: 100 epochs × 3 seeds, recipe above. GPU0: YOLOv8n ×3, YOLOv9t ×3, YOLO11n s0, then Mamba-YOLO-T s0. GPU1: YOLOv10n ×3, YOLO11n s1–s2, YOLO12n ×3.

Val results of the finished final runs (class-aware tiny AP50 / tiny AP75 per seed, `results/sweeps/bl_final_*/leaderboard.csv`):

| Model | recipe | tiny AP50 s0 / s1 / s2 | tiny AP75 s0 / s1 / s2 |
|---|---|---|---|
| YOLOv8n | 1536, b8 | 0.5204 / 0.5289 / 0.5273 | 0.2107 / 0.2187 / 0.2058 |
| YOLOv9t | 1536, b8 | 0.5456 / 0.5383 / 0.5358 | 0.1981 / 0.1983 / 0.2043 |
| YOLOv10n | 1536, b8 | 0.5392 / 0.5219 / 0.5021 | 0.2326 / 0.2027 / 0.2022 |
| YOLO11n | 1280, b8 | 0.5343 / 0.5212 / 0.5218 | 0.1878 / 0.1873 / 0.1856 |
| Mamba-YOLO-T | 1536, b2, 1 seed | 0.6118 agnostic, class-aware in the B5 table | |

Scheduling: GPU1 was full of other users' jobs for ~22 h, so on 2026-10-25 the fixed per-GPU queues were replaced by `scripts/claim_worker.sh` (two workers pull runs from `configs/sweeps/bl_final_tasks.txt` when their GPU has the run's memory; `mkdir` claims prevent double runs).

**YOLO12n final runs rerun.** The first three ran while another of our runs and a 14 GB co-tenant shared the card: s1 was halved by Ultralytics to batch 1, s2 to batch 2, s0 failed with OOM even at batch 1. Screening had run cleanly at batch 4 (12.2 GB peak). Those runs are kept in `results/sweeps/bl_final_yolo12n_oom/` and not used; all three seeds rerun at batch 4 with a 13 GB free-memory gate (`configs/sweeps/bl_final_tasks_yolo12n.txt`, started 2026-10-26 21:00). s0 and s1 then ran at batch 4 (peaks 10.4 / 12.1 GB). s2 was halved to batch 2 again because the co-tenant grew right after the gate passed; it was moved to `bl_final_yolo12n_oom/yolo12n_100ep_s2_batch2` (its test result to `results/final_test/_superseded/`, never used for any choice) and rerun on GPU0 alone on 2026-10-28 at batch 4 (12.1 GB, no halving).

### B5 — test, evaluated once (`results/final_test/baseline_table.md`, final 2026-10-29)

8334 test images. Every number below is from `scripts/score_predictions.py` (one predict path and matcher for all rows; it reads ≈1.4–2 mAP50 points lower than `model.val()`). Class-aware bucket AP. Mean ± std over 3 seeds, 100 epochs, recipe from B3. Params and GFLOPs at 640 from `scripts/model_complexity.py`; ms/img is end-to-end batch-1 predict on a shared GPU and only roughly comparable. Δ and paired t-test are against YOLO26n at the same input size.

| Model | seeds | imgsz | params M | GFLOPs | tiny AP50 | tiny AP75 | small AP50 | medium AP50 | mAP50 | mAP50 no off | mAP50-95 | Δ tiny (p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO26n | 3 | 1280 | 2.535 | 6.04 | 0.5914 ± 0.0082 | 0.1361 ± 0.0399 | 0.6721 ± 0.0130 | 0.6288 ± 0.0589 | 0.6257 ± 0.0180 | 0.8332 ± 0.0225 | 0.2913 ± 0.0104 | ref |
| YOLO26n | 3 | 1536 | 2.535 | 6.04 | 0.5850 ± 0.0220 | 0.1186 ± 0.0058 | 0.6965 ± 0.0203 | 0.8079 ± 0.0792 | 0.6459 ± 0.0152 | 0.8552 ± 0.0177 | 0.3095 ± 0.0081 | ref |
| YOLOv8n | 3 | 1536 | 3.139 | 8.75 | 0.5782 ± 0.0090 | 0.1341 ± 0.0313 | 0.6877 ± 0.0116 | 0.6523 ± 0.0627 | 0.6357 ± 0.0081 | 0.8460 ± 0.0116 | 0.3027 ± 0.0167 | −0.0068 (0.73) |
| YOLOv9t | 3 | 1536 | 2.110 | 8.38 | 0.5967 ± 0.0135 | 0.1419 ± 0.0089 | 0.6817 ± 0.0145 | 0.6951 ± 0.1019 | 0.6509 ± 0.0144 | 0.8645 ± 0.0159 | 0.3097 ± 0.0057 | +0.0116 (0.62) |
| YOLOv10n | 3 | 1536 | 2.739 | 8.60 | **0.6103 ± 0.0081** | 0.1628 ± 0.0041 | 0.6685 ± 0.0340 | 0.6634 ± 0.0140 | 0.6546 ± 0.0099 | 0.8705 ± 0.0138 | 0.3202 ± 0.0149 | +0.0253 (0.28) |
| YOLO11n | 3 | 1280 | 2.606 | 6.57 | 0.5827 ± 0.0207 | 0.1118 ± 0.0347 | 0.6714 ± 0.0390 | 0.6583 ± 0.0897 | 0.6272 ± 0.0259 | 0.8336 ± 0.0374 | 0.2816 ± 0.0143 | −0.0088 (0.52) |
| YOLO12n | 3 | 1536 (b4) | 2.584 | 7.53 | 0.6078 ± 0.0104 | **0.1791 ± 0.0394** | 0.6895 ± 0.0156 | 0.7771 ± 0.0625 | **0.6584 ± 0.0109** | **0.8734 ± 0.0141** | **0.3345 ± 0.0197** | +0.0228 (0.09) |
| Mamba-YOLO-T | 1 | 1536 (b2) | 5.986 | 13.6* | 0.3822 | 0.0551 | 0.5807 | 0.4987 | 0.4402 | 0.5869 | 0.1743 | n=1 |

\*Mamba-YOLO-T GFLOPs from the fork's own model summary at 640; `get_flops` returns 0 for its `selective_scan` op.

`model.val()` mAP50 for the Ultralytics models (test, mean of 3): YOLO26n 1280 0.6281, YOLO26n 1536 0.6496, YOLOv8n 0.6353, YOLOv9t 0.6559, YOLOv10n 0.6567, YOLO11n 0.6261, YOLO12n 0.6614.

Paired t-tests against YOLO26n at 1536 (3 seed pairs; with n=3, p-values are weak evidence and Cohen's d is listed in `baseline_table.json`):

- Tiny AP50: no model differs significantly. YOLOv10n +2.5 points (p = 0.28) and YOLO12n +2.3 (p = 0.09) are the largest gains.
- Tiny AP75: only YOLOv10n is significant, +4.4 points (p = 0.016). YOLO12n +6.1 (p = 0.10) and YOLOv9t +2.3 (p = 0.11) are not.
- mAP50: no significant difference (YOLO12n +1.3, p = 0.28).

ms/img was measured on a shared GPU, and YOLO12n's (36.8) on a GPU that was otherwise idle, so latency is not compared.

**Conclusion.**
- At matched size, the newer NMS-free / attention YOLOs (YOLOv10n, YOLO12n) are the strongest baselines on Bosch tiny lights: about +2.3–2.5 tiny AP50 and +4–6 tiny AP75 over YOLO26n at 1536, with comparable overall mAP50. Only YOLOv10n's tiny AP75 gain clears a paired test.
- YOLO26n, the model this project modified, is mid-pack on tiny lights and not better than YOLOv9t, YOLOv10n or YOLO12n.
- Mamba-YOLO-T without COCO pretraining is far behind every pretrained YOLO (tiny AP50 0.38 vs 0.58–0.61; mAP50 0.44 vs 0.63–0.66) at 2.3× the parameters of YOLO26n. On this dataset and budget the official Mamba detector is not a competitive baseline; its gap is dominated by initialization and training length, not measured here as an architecture effect.

Deviation (decided 2026-10-24): **Mamba-YOLO-T gets one seed** (s0, 100 epochs, 1536, batch 2, ~29 h) instead of three. Three seeds would add ~2.4 GPU-days, and its screening gap to the YOLO baselines (tiny AP50 0.41 vs ~0.53) is about ten times the noise floor. It is reported without a standard deviation and without a paired test. It could not share a GPU with a YOLO run: at 1536 batch 2 it needs ~8.1 GB on cards that leave ~12 GB in total.

## Phase 4 — Core evidence (B0–B4)

| Model | mAP50 mean±std | Notes |
|---|---|---|
| B0 YOLO26n | 0.666 peak (3 seeds) | usable baseline; weights are stock `yolo26n.pt` |
| B1 AttentionGate @ P3 | invalid | same weights as B2; 0 gate tensors |
| B2 ConvGate @ P3 | invalid | duplicate of B1, per seed |
| B3 SSG @ P3 | invalid | stock `yolo26s.pt`; same weights as A1-P3 and A7-B4 |
| B4 SSG non-selective | invalid | duplicate of B3, per seed |

**A1 best scale:** TBD  
**Phase 4 go/no-go:** TBD — see `results/phase4_go_nogo.json`

### B0 size buckets (from evaluate `metrics.json`)

Mốc cho mọi model sau: **B0 seed0**, `conf=0.001`, NMS IoU 0.7, bucket match IoU **0.5**, full test, `ap_by_bucket`.

Bucket AP is class-agnostic (a box matches any GT class) with 11-point interpolation, so tiny can sit above the class-averaged mAP50. Compare buckets only with buckets.

| Seed | mAP50 | tiny | small | medium | large | params_M | protocol |
|---|---|---|---|---|---|---|---|
| 0 | 0.6431 | **0.7479** | 0.8983 | 0.8191 | n/a (0 GT) | 2.5353 | conf=0.001, match IoU 0.5 — milestone |
| 0 (superseded) | 0.6431 | 0.3627 | 0.7361 | 0.7012 | n/a | 2.5353 | match IoU 0.7 by mistake; not AP50 |
| AS-NWD B0 30ep (1 ckpt) | 0.458 | 0.539 | 0.890 | 0.839 | n/a (0 GT) | 2.39 | conf=0.25; loss hook was not active (see decision log) |
| 1 | TBD | TBD | TBD | TBD | TBD | TBD | |
| 2 | TBD | TBD | TBD | TBD | TBD | TBD | |

Source: sol1 `results/eval_b0_seed0_ap50/metrics.json` (2026-10-17). Checkpoint `runs/detect/results/b0/b0__bosch__base__seed0/weights/best.pt`. 8334 images, n_gt tiny/small/medium/large = 8155 / 4830 / 501 / 0. mAP50-95 0.3326, P 0.6352, R 0.6112. Per class mAP50: off 0.00207, green 0.912, red 0.809, yellow 0.849. Win bar for a later model: tiny AP50 ≥ **0.7679** and params within ±5% of 2.5353M.

### Paper models, 30 epochs, seed 0

| Run | init | params_M (checkpoint) | mAP50 | tiny | small | medium | verdict |
|---|---|---|---|---|---|---|---|
| offpath_p2 round 1 | random (no transfer) | 2.549 | 0.562 | 0.721 | 0.886 | 0.769 | not comparable to B0 |
| shallow_lgh round 1 | random (no transfer) | 3.196 (+26%) | 0.544 | 0.710 | 0.887 | 0.748 | over budget; not comparable |
| gmsppf | COCO `yolo26n.pt` | 2.798 (+10.4%) | 0.632 | 0.754 | 0.881 | 0.867 | **no_gain**: tiny +0.6 pt (< +2.0), over budget |
| offpath_p2_pre | COCO transfer 360/902 | 2.549 (+0.6%) | 0.642 | 0.731 | 0.887 | 0.815 | **no_gain**: tiny −1.7 pt vs B0, +0.0 vs P2 control |
| p2_control_pre (no gate) | COCO transfer 360/902 | 2.517 | 0.614 | 0.731 | 0.890 | 0.832 | control for the P2 runs |
| shallow_lgh_pre | COCO transfer 360/902 | 3.196 (+26%) | 0.638 | 0.747 | 0.885 | 0.809 | **no_gain**, over budget; trained at batch 4 after OOM at 8 |

Promotion gate (`results/paper_30ep_logs/promotion.txt`, 2026-10-18): all four `no_gain`, `sevss_neck=skip`. Per plan: no NeckVSS run, no HDMamba, no AS-NWD run (no architecture cleared +2.0), no 100-epoch × 3-seed promotion.

Reading: the off-path scan at P2 adds +2.8 mAP50 points over the same P2 head without a gate (0.642 vs 0.614) but nothing on tiny AP. Shallow cross-scan adds +1.6 tiny over the P2 control at +26% parameters. All candidates ran 30 epochs against a 100-epoch B0; there is no 30-epoch B0 at batch 8 to separate training length from architecture.

Round-1 eval numbers (tiny 0.190 / 0.202) were measured with match IoU 0.7 and with an extra untrained gate stacked by `evaluate.py`; they are discarded. The rows above come from `results/eval_*_ap50/metrics.json`.

`gmsppf` per class mAP50: off 0.0017, green 0.883, red 0.793, yellow 0.850. It is 30 epochs against a 100-epoch B0; the win rule still compares to that milestone.

Sol1 `results/eval_bucket_asnwd/metrics.json` (Bosch test, 8334 images, imgsz=1280, checkpoint `loss_asnwd_b0_20261012_233643`, YOLO26n 2.54M). `evaluate.py` gọi `model.val(conf=0.25, iou=0.5)`, nên mAP này thấp hơn mAP Ultralytics lúc train (conf mặc định 0.001). Checkpoint lưu mAP50 **0.620** / mAP50-95 **0.304**. **Not** Research-Done (n=1, 30 epochs).

### Training log 2026-10-15 (val = test trong `data/bosch/data.yaml`)

Peak `metrics/mAP50(B)` trong `results.csv`. Chưa phải Research-Done.

| Run | Epochs | Model lưu trong best.pt | Peak mAP50 | Ghi chú |
|---|---|---|---|---|
| B0 seed 0/1/2 | 100 | YOLO26n, 2.54M | 0.655 / 0.674 / 0.669 | mean 0.666. Ba run khác trọng số |
| B1 attn seed 0/1/2 | 100 | cùng 2.54M, 708 tensor như B0 | 0.674 / 0.671 / 0.683 | gate không có trong checkpoint |
| B2 conv seed 0/1/2 | 100 | trùng B1 từng seed | cùng B1 | weight seed0 giống hệt B1 |
| B3 / A1-P3 / A7-B4 | 100 | YOLO26s, không có gate | 0.677 / 0.673 / 0.678 | cùng trọng số theo seed; A7-B3 csv trùng nhưng file weight khác |
| A1 P2 seed0 | 100 | yolo26n-p2 | 0.615 | thấp hơn B0 |
| A1 P4 / P5 seed0 | 100 | yolo26s.pt | 0.667 / 0.684 | chỉ 1 seed |
| AS-NWD B0 | 30, batch 2 | YOLO26n | 0.637 (epoch 19) | best.pt theo mAP50-95 = 0.620 |

`data.yaml` đặt `val: images/test`, nên số trong `results.csv` là tập test. A2, A5, A6, hybrid đủ epoch, và lưới loss chưa có.

### Label + checkpoint audit (2026-10-15)

Bosch labels: **keep the current files. Do not re-download.** Full compare of `/mnt/data8tb/huydq/datasets/bosch` against `bstld-DatasetNinja` (`results/label_audit_bosch_full.json`): 0 class mismatches, 0 coordinate mismatches, 0 boxes dropped by the 0.001 size filter, 0 image-size mismatches, 321 shared stems all with different image MD5. Detail in `docs/LABEL_AUDIT_BOSCH.md` section 8.

Checkpoint inventory (`results/checkpoint_inventory.json` on sol1). Every `best.pt` below has **0** state-dict keys containing `tinylight` or `gate`.

| Group | What is actually stored | Weight MD5 |
|---|---|---|
| B0 seed 0, 1, 2 | `yolo26n.pt`, 708 tensors, three different files | distinct |
| B1 seed k and B2 seed k | `yolo26n.pt`, identical to each other, different from B0 | 3 shared pairs |
| B3 seed 0, A1-P3, A7-B4 seed 0 | `yolo26s.pt`, one weight file saved under three names | shared |
| B3 seed 1 with A7-B4 seed 1, and seed 2 the same way | `yolo26s.pt` | shared per seed |
| A7-B3 seed 0/1/2 | `yolo26s.pt`, different bytes from B4, still 0 gate keys. Its `results.csv` matches B4 on every loss and mAP column, so that csv is not a selectivity result | distinct |
| A1-P4, A1-P5 | `yolo26s.pt`, not copies of P3, still no gate tensors | distinct |
| A1-P2 | `yolo26n-p2.yaml`, 902 tensors, no gate tensors | distinct |
| AS-NWD 30ep | `yolo26n.pt` | distinct |

Those old checkpoints stay invalid. `resolve_yolo_checkpoint` now loads `yolo26s.pt` only when `base` is `yolo26s`. A 1-epoch CPU smoke of `models/offpath_p2` writes `tinylight_gate_p2` into `best.pt` (`results/_smoke_offpath_p2b`). B0 remains the nano baseline.

Số `metrics.json` của checkpoint AS-NWD (conf=0.25):

| Metric | Value | GT boxes |
|---|---|---|
| mAP50 / mAP50-95 | 0.458 / 0.248 | 13482 |
| P / R | 0.694 / 0.471 | |
| AP50 tiny | 0.539 | 8155 |
| AP50 small | 0.890 | 4830 |
| AP50 medium | 0.839 | 501 |
| AP50 large | n/a | 0 |
| green / red / yellow / off | 0.738 / 0.575 / 0.519 / 0.00 | |

### Local smoke pipeline (2026-10-12, CPU, **not** Research-Done)

Source: `results/eval_plan_20261012_230440/metrics.json` (1-epoch AS-NWD on `bosch_smoke`, imgsz=320).

| Field | Value |
|---|---|
| mAP50 | 0.0 (expected — 1 epoch smoke) |
| ap_by_bucket | tiny/small/medium/large all computed (0.0) — pipeline live |
| params_M | 2.5353 |
| GFLOPs | 0.7429 |
| AS-NWD hook | `tinylight_loss_hooked=True` (`results/loss_asnwd_b0_*/loss_cfg.yaml`) |
| hybrid_h_matched smoke | OK → `runs/detect/results/_smoke_hybrid_matched_20261012_225613/` |
| LISA smoke | OK (nc=3) → `_smoke_lisa_20261012_230440` |

Sol1 B0 full eval still required for thesis numbers. When network/DNS allows:
`bash scripts/sol1_sync.sh && ssh -p 8000 huydq@sol1.swin.edu.vn 'cd /mnt/data8tb/huydq/projects/tinylight-mamba && DEVICE=1 IMGSZ=1280 bash scripts/run_plan_remaining.sh sol1'`

```bash
# When best.pt exists (do not interrupt training):
python -m tinylight_mamba.evaluate \
  --model results/b0/.../weights/best.pt \
  --config configs/model/b0_yolo26.yaml \
  --data-root data/bosch --dataset-name bosch \
  --output-dir results/b0_eval_s0
```

## Phase 5 — Architecture layers

| Variant | mAP50 | Params (M) | Notes |
|---|---|---|---|
| A2 best scan | TBD | | |
| B5 ShallowSSG P2+P3 | TBD | | shallow only |
| LocalSSG @ P3 | TBD | | |
| NeckVSS @ P4 | TBD | | `configs/model/neck_vss.yaml` |
| DynamicRF | TBD | | `configs/model/dynamic_rf.yaml` |
| TinyLight-Mamba-H | TBD | 3.05 | **≠ B5** — full stack (~+13% params) |
| hybrid_h_matched | TBD | 2.72 | LocalSSG only; **+1.0%** vs B5 (within ±5%) |

B5 ShallowSSG local count: **2.70 M**. Full `hybrid_h` includes NeckVSS+DynamicRF → use `hybrid_h_matched.yaml` for capacity-controlled ablations; report both.

## Phase 6 — Loss ablations (AS-NWD)

See `docs/LOSS_ASNWD.md`. Protocol: 1 seed, ≤30 epochs, report Tiny from `ap_by_bucket`.

| Loss recipe | mAP50 Tiny | mAP50 | hooked? |
|---|---|---|---|
| Ultralytics default | TBD | TBD | n/a |
| + NWD (`box_type: nwd`) | TBD | TBD | must be true |
| + AS-NWD | smoke 0.0 (1ep CPU) | 0.0 | **True** (2026-10-12 local) |
| + dual (AS-NWD+Inner) | TBD | TBD | must be true |
| + VFL + size-aware (full) | TBD | TBD | must be true |

## Phase 7 — Cross-domain / A5

| Setting | mAP50 | Protocol |
|---|---|---|
| Bosch → Bosch | TBD | |
| Bosch → LISA | TBD | harmonize LISA→Bosch-4 |
| Bosch → S2TLD | TBD | identity ids |
| Bosch → BDD-TL | TBD | |
| A5 Full | TBD | `--context-transform full` |
| A5 Local-crop | TBD | `local_crop` |
| A5 Context-masked | TBD | `context_masked` |

VisDrone: stress only — not in primary table.

## Decision log

- 2026-10-12: Locked LISA nc=3, S2TLD YOLO-4, AS-NWD loss contract, hybrid_h ≠ B5; metrics must use real `ap_by_bucket`.
- 2026-10-15: Full Bosch box audit PASS (0 mismatches, 0 tiny boxes dropped). Do not re-download. B1=B2 and B3=A1-P3=B4 by weight hash; no gate tensors in those checkpoints.
- 2026-10-15: B0 seed0 re-eval at conf=0.001, iou=0.7. tiny 0.3627 (`results/eval_b0_seed0_conf001/metrics.json`). Superseded on 2026-10-17: that bucket match used IoU 0.7.
- 2026-10-29: Baseline comparison done (7 detectors, test once per checkpoint, `results/final_test/baseline_table.md`). YOLOv10n and YOLO12n lead on tiny AP (+2.3–2.5 AP50, +4–6 AP75 over YOLO26n at 1536); only YOLOv10n's tiny AP75 gain is significant (p = 0.016). Mamba-YOLO-T from scratch trails badly (tiny AP50 0.38, 1 seed).
- 2026-10-23: Tuning plan done; test touched once (`results/final_test`). Winner B0 + imgsz 1536: +2.2 mAP50 / +1.7 mAP50-95 over B0 on test (3 seeds), tiny AP50 unchanged (−0.6, within noise). Box losses (NWD, AS-NWD, dual and its knobs) and off-path P2 / GMSPPF were not kept on val.
- 2026-10-18: Round 2 done. offpath_p2 / shallow_lgh / gmsppf / p2_control all `no_gain` against B0 tiny 0.748. Phase 4 (sevss_neck, AS-NWD, 100ep promotion) skipped by the plan's rule. `gmsppf` eval had hung 20 h in a DataLoader deadlock; eval now uses 2 workers and a 3 h timeout.
- 2026-10-17: Four measurement/training faults fixed before round 2. (1) `evaluate.py` passed the NMS IoU 0.7 as the bucket match IoU, so earlier "tiny AP50" was AP@0.7; B0 tiny AP50 is 0.748. (2) `evaluate.py` looked for the gate by module name, missed it, and stacked a fresh untrained gate; it now checks `tinylight` state-dict keys and refuses gated configs without them. (3) The DynamicRF wrapper copied `i=-1`, which makes Ultralytics return an embedding at SPPF; `gmsppf` crashed at step 1. (4) `yolo26n-p2.yaml` runs (round-1 P2 models and the old A1-P2 0.615 control) trained from random init while B0 used COCO weights; P2 configs now set `pretrained: yolo26n.pt`.
- 2026-10-17: The AS-NWD hook never ran. It patched the model built before `train()`, which Ultralytics replaces, and its argument parsing took `anchor_points` as targets. Replaced by `TinyLightBboxLoss`, installed in `TinyLightTrainer.set_model_attributes` on both YOLO26 head branches, in pixel units. VFL is not wired; the class term stays BCE. The old AS-NWD 30ep run is a plain-loss B0 run.
- 2026-10-15: `offpath_p2` finished 30 epochs. Training-curve peak mAP50 0.564 at epoch 25 (val=test, not tiny AP). `best.pt` has 10 `tinylight` keys. Ultralytics `final_eval` crashed on fp16 EMA vs fp32 scan (`Half != float`); scan now follows the Mamba weight dtype. Bucket eval and `shallow_lgh` / `gmsppf` wait for a free GPU (`scripts/wait_free_gpu.sh`).


### Cập nhật 2026-10-31 22:12 (giờ Việt Nam)

Theo yêu cầu chạy ngay khi còn VRAM, đã bỏ điều kiện GPU rảnh hoàn toàn, dùng ngưỡng 11.000 MiB trống như launcher Mamba hiện có, batch 2. Hai worker đã chuyển RUNNING: GPU0 seed1 worker PID454542, train PID455347; GPU1 seed2 worker PID454543, train PID455341. Giữ nguyên các tiến trình PAR. Thông tin WAITING_FOR_GPU trước đó là trạng thái lịch sử.
