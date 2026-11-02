# TinyLight / LUMEN-Mamba report

24-page Vietnamese PDF, 960×540 pt, based on the visual language of `Slide (6).pdf` in the repository root. Cover/end are unnumbered; body is 1/22–22/22. PDF: `output/pdf/TinyLight_LUMEN_Report.pdf` from the repository root.

## Rebuild

From the repository root, with Python 3.12 and reportlab, pillow, matplotlib, pdfplumber, pypdf installed:

```bash
python reports/tinylight_lumen/build_report.py
python reports/tinylight_lumen/validate_report.py
```

On this workstation:

```bash
PYTHONPATH=/usr/lib/python3/dist-packages /home/yue/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 reports/tinylight_lumen/build_report.py
PYTHONPATH=/usr/lib/python3/dist-packages /home/yue/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 reports/tinylight_lumen/validate_report.py
```

Fonts, extracted template logos/background, original scene and annotation are included. Rebuild reads only the frozen JSON snapshot and included assets; no SSH, new evaluation, training or dataset download occurs. The PDF is predominantly vector text/tables/diagrams; the chart and photograph are raster assets. Original template logos and dataset photograph retain their respective ownership/licensing.

## Data freeze

`data/server_snapshot.json`: captured 2026-11-02 18:50:27 +07:00, using read-only SSH. Contains per-run metrics/status/manifests, current baseline table and split report, plus SHA256 of server source JSON bytes. `data/derived.json`: benchmark mean/sample std recomputed from individual shared scorer files; seed0 LUMEN metrics. All units in the snapshot are 0–1; slide tables use percentages, changes use percentage points.

The benchmark now includes all three Mamba-YOLO-T seeds. LUMEN seed1 baseline/Mamba were RUNNING; CNN seed1 was queued. No partial seed1 metric is reported. Results from test/100ep and validation/30ep are separate. No latency rankings or unsupported Mamba FLOPs are presented.

Important audit finding: the actual shared scorer loads bounding boxes in ORIGINAL image coordinates before size bucketing. This differs from an older prose contract describing resized coordinates. Slide 8 documents actual scoring semantics; the report does not silently change or recompute experiment metrics.

## QA and sources

`qa/reference/`: all 24 reference pages rendered. `qa/final/`: all final pages rendered. `qa/layout_checks.json`: paragraph bounds. `qa/validation.json`: automated acceptance checks. `SOURCES.md`: page/source map and references. `data/source_code/`: code snapshot used for architecture and scorer interpretation.

Research implementation is untouched. This report does not claim novelty, SOTA, statistical significance for a single seed, or an improvement from LUMEN.
