# A6 Cross-domain

Train on Bosch (nc=4), evaluate on LISA / S2TLD / BDD-TL after label audit PASS.

## Harmonize protocol (required)

Raw class ids are **not** comparable across datasets:

| Source | nc | Map → Bosch-4 |
|--------|----|-----------------|
| Bosch  | 4  | identity |
| LISA Roboflow | 3 go/stop/warning | `harmonize_to_bosch("lisa", id)` → green/red/yellow |
| S2TLD  | 4  | identity (`wait_on` already folded to yellow at prepare) |

Use `tinylight_mamba.data.class_map.harmonize_to_bosch`.  
Never report mAP that mixes LISA nc=3 heads against Bosch nc=4 without remapping (or color-agnostic subset).

VisDrone / AI-TOD: **stress only** — do not fold into primary A6 table.

## Label gates

```bash
python scripts/audit_yolo_labels.py --data-root data/lisa \
  --expected-nc 3 --expected-names go,stop,warning \
  --out results/label_audit_lisa.json

python scripts/audit_yolo_labels.py --data-root data/s2tld \
  --expected-nc 4 --expected-names off,green,red,yellow \
  --out results/label_audit_s2tld.json
```

Secondary smoke: `SMOKE_SECONDARY=1 bash scripts/smoke_train.sh` (refuses if `pass!=true`).

## Prepare

```bash
# LISA: use Roboflow YOLO export as-is (nc=3). CSV path only if re-exporting.
# S2TLD:
python scripts/prepare_s2tld.py \
  --input /path/to/s2tld_raw --output data/s2tld --val-ratio 0.15
```

## Eval (after Bosch best.pt)

```bash
python -m tinylight_mamba.evaluate \
  --model results/b0/.../weights/best.pt \
  --config configs/model/b0_yolo26.yaml \
  --data-root data/lisa \
  --dataset-name lisa \
  --output-dir results/a6_lisa

python -m tinylight_mamba.evaluate \
  --model results/b0/.../weights/best.pt \
  --data-root data/s2tld \
  --dataset-name s2tld \
  --output-dir results/a6_s2tld
```

For LISA, either:
1. Remap GT labels to Bosch-4 before val (preferred for head reuse), or
2. Report color-agnostic AP (detect-only) — document which protocol in RESULTS.md.

## Smoke 1-epoch LISA (Bosch-pretrained)

Only when `label_audit_lisa.json` has `pass=true`:

```bash
python -m tinylight_mamba.train \
  --config configs/model/b0_yolo26.yaml \
  --dataset-config configs/dataset/lisa.yaml \
  --data-root data/lisa \
  --output-dir results/_smoke_lisa \
  --fast-dev-run --seed 0 --no-tinylight-loss
```
