# Label Audit — LISA Traffic Light (Roboflow YOLO)

**Date**: 2026-10-12  
**Verdict**: **PASS** (local CSV→YOLO nc=3 + Roboflow SoT contract)  
**SoT class IDs** (locked for A6 / smoke):

| ID | Name    | Harmonize → Bosch-4 |
|----|---------|---------------------|
| 0  | go      | green (1)           |
| 1  | stop    | red (2)             |
| 2  | warning | yellow (3)          |

**Decision**: Keep **nc=3 go/stop/warning** as LISA SoT (Roboflow export *and* CSV prepare).  
`prepare_lisa.py` folds Left/Forward tags via `LISA_CSV_TO_ROBOFLOW` — never emit nc=6 for Ultralytics train.

---

## 1. Source layout

- **sol1 Roboflow**: `/mnt/data8tb/huydq/datasets/lisa` — YOLO export with `nc: 3`.
- **Local CSV path**: `archive (1).zip` → `prepare_lisa.py` folds Left/Forward tags via `LISA_CSV_TO_ROBOFLOW`.

Local audit (daySequence1 subset, max 800 images, 2026-10-12):

| Split | go | stop | warning |
|-------|-----|------|---------|
| train (subset) | 969 | 587 | 65 |
| val | see `label_audit_lisa.json` | | |

Artefact: `tinylight-mamba/results/label_audit_lisa.json` (`pass=true`).

---

## 2. Audit procedure

```bash
python scripts/audit_yolo_labels.py \
  --data-root /mnt/data8tb/huydq/datasets/lisa \
  --expected-nc 3 \
  --expected-names go,stop,warning \
  --out results/label_audit_lisa.json

python scripts/viz_yolo_labels.py \
  --data-root /mnt/data8tb/huydq/datasets/lisa \
  --out results/label_viz_lisa --n 20
```

Gate: JSON `pass=true` required before LISA smoke / A6 eval.

---

## 3. Config contract

- `configs/dataset/lisa.yaml`: `num_classes: 3`, `class_names: [go, stop, warning]`
- `tinylight_mamba.data.class_map.LISA_YOLO_NAMES` / `LISA_TO_BOSCH`
- Cross-domain eval must call `harmonize_to_bosch("lisa", cid)` — never compare raw LISA ids to Bosch ids.

---

## 4. Notes

- No `off` class in this export → A6 color protocol uses green/red/yellow only.
- Empty labels allowed if Roboflow includes background images; audit still requires image↔label pairing.
- If audit FAIL: document histogram / `data.yaml` mismatch; do not train until fixed.
