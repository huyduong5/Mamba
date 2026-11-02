# Sources and interpretation ledger

Snapshot root on sol1: `/mnt/data8tb/huydq/projects/tinylight-mamba`. JSON source paths and SHA256 are stored in data/server_snapshot.json. Captured at 2026-11-02 18:50:27 +07:00.

| Pages | Evidence |
|---|---|
| 1–3, 6, 9, 16, 21, 24 | Visual style and user-provided author/institution from repository Slide (6).pdf; original logos/background extracted with pdfimages |
| 4 | Included Bosch/DatasetNinja train image 100018.png and original annotation; deterministic first filename and first-object crop, not predictions |
| 5, 10, 23 | Primary paper URLs below; conceptual summaries, no transferred COCO score claims |
| 7 | Server Bosch splits/split_report.json, shared metric n_images; local LABEL_AUDIT docs for secondary dataset roles |
| 8 | Verified server ap_by_bucket.py::load_gt: original image W,H; local matching source snapshot; size_bucket.py bounds |
| 11, 17 | Model configs, result provenance and LUMEN manifests; historical recipe documentation |
| 12 | docs/RESULTS.md decision log 2026-10-15 to 2026-10-29; prior invalid checkpoints excluded |
| 13–15 | Included LUMEN model.py and blocks.py; active manifests use nwd_lambda=0 |
| 18 | Individual final_test metrics_scorer.json; Mamba-T metrics.json explicitly marked score_predictions.py; means/std computed anew |
| 19–20, 22 | Completed LUMEN seed0 val_shared metrics and status. Baseline/Mamba seed1 RUNNING; CNN seed1 pending in known worker sequence |

## Primary literature checked 2026-11-02

1. Wang et al., Mamba YOLO: A Simple Baseline for Object Detection with State Space Model. https://arxiv.org/abs/2406.05835
2. Huang et al., LocalMamba: Visual State Space Model with Windowed Selective Scan. https://arxiv.org/abs/2403.09338
3. Yu and Wang, MambaOut: Do We Really Need Mamba for Vision? https://arxiv.org/abs/2405.07992 (CVPR 2025 proceedings publication; preprint 2024).
4. Wang et al., A Normalized Gaussian Wasserstein Distance for Tiny Object Detection. https://arxiv.org/abs/2110.13389
5. Akyon et al., Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection. https://arxiv.org/abs/2202.06934

## Scientific limitations

Mamba-YOLO-T random initialization differs from COCO-pretrained YOLO. Three-seed benchmark means are descriptive; no new significance claims are made. LUMEN has one completed seed and its CNN control is not formally parameter-matched. Shared-GPU latency is not dedicated-device inference performance. LUMEN GFLOPs=0 in the export is invalid/unavailable and intentionally omitted. Optional NWD exists in code but has not produced a reported LUMEN ablation. No cross-domain performance or event-camera claim is made.
