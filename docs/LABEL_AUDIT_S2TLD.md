# Label Audit — S²TLD (VOC → YOLO)

**Date**: 2026-10-12  
**Verdict**: **PASS** after `prepare_s2tld.py` (index-based val split; local 1080 subset)  

Local prepare (S2TLD 1080×1920, seed=0, val-ratio=0.15): train=1039, val=183, dropped_unknown=0.  
Hist train: off=3, green=700, red=1032, yellow=324. Artefact: `results/label_audit_s2tld.json`.
**SoT class IDs** (aligned with Bosch-4):

| ID | Name   | Notes                          |
|----|--------|--------------------------------|
| 0  | off    |                                |
| 1  | green  |                                |
| 2  | red    |                                |
| 3  | yellow | VOC `wait_on` / `wait` → yellow |

---

## 1. Prepare

```bash
python scripts/prepare_s2tld.py \
  --input /mnt/data8tb/huydq/datasets/raw/s2tld_720 \
  --output /mnt/data8tb/huydq/datasets/s2tld \
  --val-ratio 0.15 --seed 0
```

Output: `images/{train,val}`, `labels/{train,val}`, `data.yaml` with quoted names (`'off'`).

Val split uses **index set** (not `id(tuple)`), so `n_val ≥ 1` when pairs exist.

---

## 2. Audit procedure

```bash
python scripts/audit_yolo_labels.py \
  --data-root /mnt/data8tb/huydq/datasets/s2tld \
  --expected-nc 4 \
  --expected-names off,green,red,yellow \
  --out results/label_audit_s2tld.json

python scripts/viz_yolo_labels.py \
  --data-root /mnt/data8tb/huydq/datasets/s2tld \
  --out results/label_viz_s2tld --n 20
```

Gate: JSON `pass=true` before S2TLD smoke / A6.

---

## 3. Config contract

- `configs/dataset/s2tld.yaml`: `num_classes: 4`, Bosch-aligned names
- `S2TLD_YOLO_MAP` / `harmonize_to_bosch("s2tld", cid)` = identity
- Unknown VOC class names are dropped at prepare time (counted in `dropped_unknown`)

---

## 4. Harmonize for A6

S2TLD ids already match Bosch → eval protocol can reuse Bosch checkpoint class heads directly.  
Do not mix VisDrone into primary A6 metrics (stress only).
