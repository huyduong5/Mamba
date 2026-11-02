# TinyLight-Mamba

Task: Tiny object detection for traffic lights. The detector reads a 1280 px driving image and must find lamps that are only about 6–20 px wide. Bosch Small Traffic Lights (BSTLD) is the core set. Classes stay locked: off, green, red, yellow. The scientific question is where a selective state-space scan should sit, and whether it uses context around a tiny lamp or only adds parameters.

Surveys:

Existed Architecture:

- CNN detector: YOLO26n (Ultralytics), about 2.54M parameters. STAL (small-target label assignment) is already in the baseline. Head P2 (stride 4) exists as `yolo26n-p2` and is the control for shallow scans.
- Mamba detection: Mamba-YOLO (Wang 2024) uses SS2D, a four-direction scan plus a local conv branch. They dropped the P2 head in the final model because FLOPs grew quickly.
- Mamba detection: LGHVSS-Mamba YOLO (Jiang, DSP 2026) puts a dynamic receptive field (GMSPPF) in front of SPPF and a VSS block on shallow or neck features.
- Mamba detection: ScopeMamba-YOLO (2026) keeps the scan off the main conv path and starts the gate near zero. An on-path scan lowered mAP in that paper.
- Not ported: HDMamba-YOLO (EVSS + CNN rebuild + DySample) waits until tiny AP is still stuck. He CVPR 2026 is topology on event cameras and is not used.

Theories:

- Selective state space (Mamba-2 / SSD): a 2D map is flattened to a 1D sequence, scanned, then unflattened. Directions are row-major (1), bidirectional (2), or cross-scan / SS2D (4).
- Off-path residual: \(y = x + \sigma(g)\, \mathrm{SSG}(x)\), with \(g\) initialized at \(-4\) so \(\sigma(g) \approx 0.018\). The conv path stays intact until the gate learns to open.
- AS-NWD: boxes are Gaussians. A fixed Wasserstein constant \(C=12.8\) is too coarse for lamps whose median width is about 8.5 px, so \(C\) scales with the ground-truth box.

Proposed Method: Do not stack every paper module into the 3.05M hybrid. Each idea is one folder and one run, on YOLO26n, and must stay within ±5% of B0 parameters.

1. `offpath_p2` — ScopeMamba residual on P2 only (`yolo26n-p2`, row-major SSG, gate init \(-4\)).
2. `shallow_lgh` — LGHVSS shallow path: cross-scan at P2 and P3. Neck VSS and DynamicRF stay off.
3. `gmsppf` — one DynamicRF (kernels 5 / 9 / 13) in front of SPPF. No SSG.
4. `sevss_neck` — one NeckVSS block at backbone P4. Trained only if step 2 or 3 raises tiny AP50 by at least 2.0 points.

The scan runs in fp32 inside the gate. YOLO itself can stay in mixed precision. Ultralytics rebuilds the detector from YAML at `train()`, so the gate is attached again inside `TinyLightTrainer.get_model`. A checkpoint counts only if `best.pt` contains a `tinylight` key.

AS-NWD is a second 30-epoch run on the single architecture that clears the +2.0 tiny-AP bar. It is compared with that same architecture without AS-NWD, not with the 100-epoch B0.

Loss. A box is \(\mathcal{N}(\mu,\Sigma)\) with \(\mu=(c_x,c_y)\) and \(\Sigma=\mathrm{diag}((w/2)^2,(h/2)^2)\):

\[
W_2^2 = \|\mu_p-\mu_t\|_2^2 + \left\| \tfrac{w_p-w_t}{2},\, \tfrac{h_p-h_t}{2} \right\|_2^2
\]

\[
\mathrm{NWD} = \exp\!\big(-\sqrt{W_2^2}/C\big), \qquad L_{\mathrm{NWD}} = 1 - \mathrm{NWD}
\]

\[
C = \mathrm{clip}\big(\kappa \sqrt{w_t h_t},\; C_{\min},\; C_{\max}\big)
\]

Defaults: \(\kappa=1.5\), \(C_{\min}=4\), \(C_{\max}=32\). Full objective, with size weight \(w_{\mathrm{size}}=(a_{\mathrm{ref}}/\mathrm{area})^{\alpha}\):

\[
L = \lambda_{\mathrm{box}}\, \mathbb{E}[w_{\mathrm{size}} L_{\mathrm{box}}] + \lambda_{\mathrm{cls}} L_{\mathrm{VFL}} + \lambda_{\mathrm{dfl}} L_{\mathrm{DFL}}
\]

Results: Numbers below are copied from `metrics.json` or the training log.

- Bosch labels match DatasetNinja box for box. Do not re-download. 8334 test images, 13482 boxes. Tiny / small / medium / large ground truth: 8155 / 4830 / 501 / 0.
- B0 YOLO26n, 100 epochs, 3 seeds: peak mAP50 0.655 / 0.674 / 0.669 (mean 0.666) on the training curve. The data file points validation at the test images, so that curve is not a held-out validation score.
- B0 seed 0, the milestone protocol (`conf=0.001`, NMS IoU 0.7, bucket match IoU 0.5, full test, class-agnostic `ap_by_bucket`): mAP50 0.643, mAP50-95 0.333, P 0.635, R 0.611. Tiny AP50 **0.748**, small 0.898, medium 0.819, large n/a. Params 2.54M. A later model wins only if tiny AP50 ≥ 0.768 and params stay within ±5% of 2.54M. An earlier tiny value of 0.363 matched boxes at IoU 0.7 by mistake.
- Per-class mAP50 on that same eval: green 0.912, red 0.809, yellow 0.849, off 0.002 (442 boxes). Off is a rare-class failure, not a reason to reorder class ids.
- `yolo26n-p2` without a gate, already trained: peak mAP50 0.615, below B0. It is the control for `offpath_p2` and is not retrained.
- Earlier B1–B4 checkpoints are not evidence. They stored stock YOLO weights and zero gate tensors. An older tiny AP50 of 0.539 was measured at `conf=0.25` and is not the milestone.
- The first `offpath_p2` and `shallow_lgh` runs started from random weights while B0 started from COCO, so they are not compared. Round 2 retrains them with COCO transfer, next to a P2 control without a gate. `gmsppf` adds about 0.26M parameters and `shallow_lgh` about 0.68M, so both miss the ±5% budget even if tiny AP rises.
- The earlier AS-NWD run did not use AS-NWD: the hook was attached to a model that Ultralytics rebuilds inside `train()`. The box loss is now installed on the rebuilt model; VFL is not wired, so the class term is still BCE.

Tuning on a held-out val (2026-10-18 to 10-23): two whole train bags became `val_seq`, test was touched once at the end. Of all recipe, loss and architecture changes only imgsz 1536 was kept. On test (3 seeds, 100 epochs) it raised YOLO26n mAP50 from 0.628 to 0.650 and mAP50-95 from 0.294 to 0.311, but tiny AP50 did not move (0.591 → 0.585). NWD / AS-NWD / dual box losses, the off-path P2 scan and GMSPPF did not improve tiny lights on val.

Baseline comparison (2026-10-23 to 10-29), same protocol, test once per checkpoint, all rows scored by one shared scorer (class-aware bucket AP):

| Model | params | GFLOPs@640 | imgsz | tiny AP50 | tiny AP75 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| YOLO26n | 2.54M | 6.0 | 1536 | 0.585 ± 0.022 | 0.119 ± 0.006 | 0.646 ± 0.015 | 0.310 ± 0.008 |
| YOLOv8n | 3.14M | 8.8 | 1536 | 0.578 ± 0.009 | 0.134 ± 0.031 | 0.636 ± 0.008 | 0.303 ± 0.017 |
| YOLOv9t | 2.11M | 8.4 | 1536 | 0.597 ± 0.014 | 0.142 ± 0.009 | 0.651 ± 0.014 | 0.310 ± 0.006 |
| YOLOv10n | 2.74M | 8.6 | 1536 | **0.610 ± 0.008** | 0.163 ± 0.004 | 0.655 ± 0.010 | 0.320 ± 0.015 |
| YOLO11n | 2.61M | 6.6 | 1280 | 0.583 ± 0.021 | 0.112 ± 0.035 | 0.627 ± 0.026 | 0.282 ± 0.014 |
| YOLO12n | 2.58M | 7.5 | 1536 | 0.608 ± 0.010 | **0.179 ± 0.039** | **0.658 ± 0.011** | **0.335 ± 0.020** |
| Mamba-YOLO-T | 5.99M | 13.6 | 1536 | 0.382 (1 seed) | 0.055 | 0.440 | 0.174 |

- YOLOv10n and YOLO12n are the strongest nano baselines for tiny lights. Only YOLOv10n's tiny AP75 gain over YOLO26n is significant in a paired test over seeds (+4.4 points, p = 0.016).
- Mamba-YOLO-T has no published COCO weights, trains from random init, and needs batch 2 at 1536 on a shared 24 GB card. It trails every pretrained YOLO by about 20 tiny AP50 points, so on this budget it is not a competitive baseline.
- Deviations: YOLO12n ran at batch 4 and Mamba-YOLO-T at batch 2 (memory), Mamba-YOLO-T has one seed, and the shared scorer reads about 1.4 mAP50 points below `model.val()`. Details are in `docs/RESULTS.md`.
