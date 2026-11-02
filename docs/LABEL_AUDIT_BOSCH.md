# Label Audit — Bosch BSTLD (DatasetNinja → YOLO)

**Date**: 2026-10-12  
**Verdict**: **PASS** — Ultralytics train labels match DatasetNinja source 1:1.  
**Source of truth (SoT) class IDs** (locked; do not reorder after P0.6 checkpoints):

| ID | Name   |
|----|--------|
| 0  | off    |
| 1  | green  |
| 2  | red    |
| 3  | yellow |

Production train path: `data/bosch/data.yaml` + `labels/*.txt` only.  
Legacy PascalCase maps (`Green`/`RedLeft`/…) are **not** used by Ultralytics.

---

## 1. Histogram (source vs YOLO)

| Split | Source boxes | YOLO boxes | off | green | red | yellow | Empty label files |
|-------|--------------|------------|-----|-------|-----|--------|-------------------|
| train | 10755        | 10755      | 726 | 5421  | 4164| 444    | 1940              |
| test  | 13486        | 13486      | 442 | 7569  | 5321| 154    | 1187              |

- Class titles in `meta.json`: `green`, `off`, `red`, `yellow` (lowercase).
- Unknown / dropped classes: **0**.
- Image↔label pairing: train 5093 / test 8334 — no missing or extra stems.
- Empty labels = images with zero objects (background); **kept on purpose**.

---

## 2. Coordinate spot-check

Sample `train/463670` (size 1280×720 in JSON):

| Source (JSON → normalized) | YOLO label line |
|----------------------------|-----------------|
| `3 0.402344 0.365278 0.010937 0.027778` | `3 0.402344 0.365278 0.010937 0.027778` |
| `1 0.464062 0.364583 0.007812 0.026389` | `1 0.464062 0.364583 0.007812 0.026389` |

Automated audit (`scripts/audit_bosch_labels.py`) requires abs error &lt; 1e-5 on N random boxes.

All annotation `size` fields observed: **100% 1280×720**.

---

## 3. `data.yaml` contract

```yaml
nc: 4
names:
  0: off
  1: green
  2: red
  3: yellow
```

`configs/dataset/bosch.yaml` `class_names` must match this list.  
`legacy_bstld_yaml_mapping` (PascalCase + directional) is only for original Bosch YAML loaders — not Ultralytics `names`.

---

## 4. Sequence / leakage

| Split | Sequence tags |
|-------|---------------|
| train | 7 bag sequences via `ann.tags` (100% tagged) |
| test  | DatasetNinja `ann.tags` / `meta` empty; assigned synthetic `bstld_test` |

Official BSTLD test is **one consecutive drive** (8334 frames under `rgb/test/`, no bag folders).  
`prepare_bosch.py`: `ann.tags` → else `meta/{stem}.png.json` → else (test only) `bstld_test`.

`sequence_splits.json`: train 7 bags ∩ `{bstld_test}` = ∅ → **`has_leakage=false`**, test ≠ `unknown`.  
Stem name overlap train∩test = 321 (numeric stems reused; not sequence leakage).

---

## 5. Manual viz checklist

Run: `python scripts/viz_bosch_labels.py --data-root data/bosch --n 24 --out results/label_viz`

| Check                         | Status |
|-------------------------------|--------|
| ≥20 images reviewed           | **PASS** (24 images in `results/label_viz/`) |
| Includes yellow / off / tiny  | **PASS** (sampler prefers class 0/3 + tiny area) |
| Boxes align with lights       | **PASS** (spot-check; matches JSON coords) |
| Class colors match SoT        | **PASS** (off/green/red/yellow palette) |

---

## 6. Automation

```bash
python scripts/audit_bosch_labels.py \
  --source ../bstld-DatasetNinja \
  --data-root data/bosch \
  --out results/label_audit_bosch.json
# exit 0 = PASS
```

Local run 2026-10-12: **PASS** → `tinylight-mamba/results/label_audit_bosch.json`.

Gate: `scripts/smoke_train.sh`, `scripts/sol1_train.sh`, and `scripts/run_queue_sol1.sh` run audit before train when data is present.

---

## 7. Sol1

| Item | Result |
|------|--------|
| Path | `/mnt/data8tb/huydq/datasets/bosch` |
| Source ann | `/mnt/data8tb/huydq/datasets/bstld-DatasetNinja` (ann JSON synced for audit) |
| Audit | **PASS** 2026-10-12 — hist 1:1, spot 50/50, `data.yaml` SoT OK |
| Artefact | `results/label_audit_bosch_sol1.json` (local copy) |

---

## 8. Full-box re-audit (2026-10-15)

**Verdict: do not re-download.** Labels on the tree that was trained match DatasetNinja box-for-box. Ablation checkpoints are a separate failure (see `docs/RESULTS.md`).

Command (sol1):

```bash
python scripts/audit_bosch_labels.py \
  --source /mnt/data8tb/huydq/datasets/bstld-DatasetNinja \
  --data-root /mnt/data8tb/huydq/datasets/bosch \
  --out results/label_audit_bosch_full.json \
  --spot-n 0
```

`spot-n 0` skips the sample and compares every box (`full_compare`).

| Check | Train | Test |
|---|---|---|
| Images paired | 5093 / 5093 | 8334 / 8334 |
| Boxes expected = YOLO | 10755 = 10755 | 13486 = 13486 |
| Class mismatches | 0 | 0 |
| Coord mismatches (tol 1e-5) | 0 | 0 |
| Max abs coord error | 5e-7 | 5e-7 |
| Dropped for width or height &lt; 0.001 | 0 | 0 |
| Image size vs JSON | 0 mismatches, all 1280×720 | 0 mismatches |
| Duplicate YOLO lines | 0 | 4 (same boxes exist in the JSON, so the match still holds) |

Stem names shared by train and test: **321**. MD5 of the image bytes: **0 identical, 321 different**. Reused numeric ids are not the same frame copied into both splits.

`data.yaml` `names` are `off, green, red, yellow`. `val: images/test` makes the training curve a test-set score. That is a protocol choice, not a broken label file.

### Color check (not a reason to re-download)

`scripts/viz_bosch_labels.py` wrote enlarged crops under `results/label_viz_audit/crops/` and a 60-box hue/value probe (brightest 20% of pixels inside each box, OpenCV hue 0–180):

| Class | n | Median hue | Median value |
|---|---|---|---|
| off | 60 | 43.8 | 83.5 |
| green | 60 | 67.0 | 186.0 |
| red | 60 | 25.3 | 237.5 |
| yellow | 60 | 28.0 | 132.8 |

Drawn boxes: `off` sits on a dark housing (a lit lamp beside it was outside the box); `yellow` is a yellow lamp; `green` is a green lamp; `red` is the orange-red upper lamp typical of this camera. Red and yellow hues overlap, so hue alone does not separate those two classes. Brightness does separate `off` from the lit classes. A 5×8 px distant red box is too small to judge color by eye; that is the tiny-object problem, not a swapped id.

Re-download only if a future sync drops `ann/` or images, or if a new full compare shows class or coordinate mismatches. A size-filter gap would be fixed by regenerating labels from the DatasetNinja tree already on disk (this run dropped 0 boxes).
