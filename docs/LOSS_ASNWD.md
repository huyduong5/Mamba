# AS-NWD — Adaptive Scale-aware Normalized Wasserstein Distance

**Status**: Approved contract for TinyLight box loss (see `CHANGELOG_RESEARCH.md`).  
**Baseline**: Normalized Wasserstein Distance — Wang et al., arXiv:2110.13389 / ISPRS 2022.  
**Implementation**: `tinylight_mamba/losses/tinylight_loss.py` + Ultralytics hook in `ultralytics_hook.py`.

---

## 1. Motivation

Fixed NWD constant \(C=12.8\) is calibrated for COCO-scale objects. Bosch traffic lights have median width ≈ 8.5 px (tiny/small buckets). A constant \(C\) that is too large flattens the Wasserstein signal for tiny boxes.

---

## 2. Formulas

### 2.1 NWD (published)

Treat boxes as Gaussians \(\mathcal{N}(\mu, \Sigma)\) with \(\mu=(c_x,c_y)\), \(\Sigma=\mathrm{diag}((w/2)^2,(h/2)^2)\):

\[
W_2^2 = \|\mu_p-\mu_t\|_2^2 + \| \tfrac{w_p-w_t}{2}, \tfrac{h_p-h_t}{2} \|_2^2
\]

\[
\mathrm{NWD} = \exp\!\big(-\sqrt{W_2^2}/C\big), \qquad L_{\mathrm{NWD}} = 1 - \mathrm{NWD}
\]

### 2.2 AS-NWD (TinyLight)

Per-GT adaptive constant:

\[
C = \mathrm{clip}\big(\kappa \cdot \sqrt{w\cdot h},\; C_{\min},\; C_{\max}\big)
\]

Defaults: \(\kappa=1.5\), \(C_{\min}=4\), \(C_{\max}=32\) (calibrated so median Bosch width ~8.5 → \(C\sim 12\)–13).

### 2.3 Dual-branch box (optional `box_type: dual`)

\[
L_{\mathrm{box}} = \beta\, L_{\mathrm{AS\text{-}NWD}} + (1-\beta)\, L_{\mathrm{InnerIoU}}
\]

\(\beta=\beta_{\mathrm{tiny}}\) if \(\mathrm{area}<16^2\), else \(\beta_{\mathrm{other}}\) (defaults 0.8 / 0.5).

### 2.4 Full L_TinyLight

\[
L = \lambda_{\mathrm{box}} \cdot \mathbb{E}[w_{\mathrm{size}} L_{\mathrm{box}}]
  + \lambda_{\mathrm{cls}} L_{\mathrm{VFL}}
  + \lambda_{\mathrm{dfl}} L_{\mathrm{DFL}}
\]

\[
w_{\mathrm{size}} = (a_{\mathrm{ref}} / \mathrm{area})^{\alpha}
\]

---

## 3. Hyperparameters (`configs/loss/tinylight.yaml`)

| Key | Default | Role |
|-----|---------|------|
| `box_type` | `as_nwd` | `nwd` / `as_nwd` / `dual` / `inner_iou` |
| `kappa` | 1.5 | AS-NWD scale |
| `C_min` / `C_max` | 4 / 32 | clip range |
| `beta_tiny` / `beta_other` | 0.8 / 0.5 | dual branch |
| `a_ref` / `alpha` | 256 / 0.5 | size-aware weight |
| `vfl_alpha` / `vfl_gamma` | 0.75 / 2.0 | rare yellow/off |

---

## 4. Ablation table (fill after Phase 4.5 GPU runs)

Protocol: B0 or B3@P3, 1 seed, ≤30 epochs, report mAP50 Tiny from `ap_by_bucket`.

| Recipe | mAP50 Tiny | mAP50 | Notes |
|--------|------------|-------|-------|
| Ultralytics default | TBD | TBD | no TinyLight hook |
| + NWD (`box_type: nwd`) | TBD | TBD | fixed C=12.8 |
| + AS-NWD | TBD | TBD | adaptive C |
| + dual (AS-NWD+Inner) | TBD | TBD | |
| + VFL + size-aware (full) | TBD | TBD | |

Do **not** claim TinyLight loss in RESULTS unless `tinylight_loss_hooked=True` in train log / provenance.

---

## 5. Train usage

```bash
python -m tinylight_mamba.train \
  --config configs/model/b0_yolo26.yaml \
  --loss-config configs/loss/tinylight.yaml \
  --output-dir results/b0_asnwd_s0 \
  --epochs 30 --seed 0
```

Or set `model.loss: tinylight` in YAML (auto-loads `configs/loss/tinylight.yaml`).
