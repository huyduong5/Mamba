# Research Changelog

> File này được yêu cầu tạo từ Phase P0.1 (`PROJECT_SPEC.md` Mục 5), dùng để ghi mọi thay đổi
> so với Research Contract đã khoá.

---

## [2026-10-12] AS-NWD loss + hybrid_h stack + metrics ap_by_bucket — Approved

- **Mục thay đổi**: Loss P6, kiến trúc P5E hybrid, evaluate metrics schema.
- **Trước**: NWD skeleton chưa hook train; `hybrid_h` ≈ B5 shallow; `ap_by_bucket` hardcode 0; NeckVSS/DynamicRF chưa vào registry.
- **Sau**:
  1. **AS-NWD**: \(C=\mathrm{clip}(\kappa\sqrt{wh},C_{min},C_{max})\) + optional dual InnerIoU; spec `docs/LOSS_ASNWD.md`; `train.py --loss-config` / `model.loss: tinylight` gọi `apply_tinylight_loss_overrides` (criterion bbox patch khi Ultralytics API cho phép).
  2. **hybrid_h**: ShallowSSG(P2+P3) + LocalSSG(P3) + NeckVSS(P4) + DynamicRF→SPPF; YAML/registry tách khỏi `b5_shallow_ssg`.
  3. **Metrics**: `evaluate.py` tính `ap_by_bucket` thật, efficiency timing, `--context-transform`, `--extra-eval`.
  4. **A6**: LISA nc=3 / S2TLD nc=4 + `harmonize_to_bosch`; secondary smoke gated by audit JSON `pass=true`.
- **Lý do**: Kế hoạch Label→Metric→Arch→Loss; tiêu chí (a) cần bucket AP; không claim TinyLight loss khi chỉ set hyp.
- **Ảnh hưởng đến kết quả đã có**: không đổi Bosch class id; B0 đang train vẫn hợp lệ. Run hybrid/loss phải dùng output-dir mới.
- **Trạng thái**: **Approved 2026-10-12**.

---

## [2026-10-12] LISA / S2TLD label contracts — Approved

- **Mục thay đổi**: Dataset contracts cho A6.
- **Trước**: LISA config nc=6 vs Roboflow export nc=3; S2TLD raw VOC chưa YOLO.
- **Sau**: LISA SoT khoá **nc=3 go/stop/warning** (`LABEL_AUDIT_LISA.md`); S2TLD `prepare_s2tld.py` → Bosch-aligned 4-class, `wait_on→yellow` (`LABEL_AUDIT_S2TLD.md`); `class_map.harmonize_to_bosch`.
- **Lý do**: Tránh metric vô nghĩa khi so LISA id với Bosch id.
- **Ảnh hưởng**: không đụng Bosch SoT / checkpoint đang train.
- **Trạng thái**: **Approved 2026-10-12**.

---

## [2026-10-12] Bosch label contract locked (DatasetNinja / YOLO SoT) — Approved

- **Mục thay đổi**: Class ID / `data.yaml` names cho Bosch BSTLD (Ultralytics train path).
- **Trước**: Hai bảng song song — `prepare_bosch.py` lowercase (`off/green/red/yellow`) vs legacy PascalCase + directional trong `annotation_normalize.py` / `bosch_dataset.py` / `configs/dataset/bosch.yaml` `class_mapping` (dễ hiểu nhầm là Ultralytics names).
- **Sau**:
  1. SoT khoá: `0=off, 1=green, 2=red, 3=yellow` trong `tinylight_mamba/data/class_map.py`.
  2. Production train chỉ tin `data/bosch/data.yaml` + `labels/*.txt`.
  3. `BSTLD_ORIGINAL_MAP` / `legacy_bstld_yaml_mapping` chỉ cho loader YAML Bosch gốc — **không** dùng cho DatasetNinja / Ultralytics.
  4. Audit tự động: `scripts/audit_bosch_labels.py` (+ gate trong smoke/sol1 train).
- **Lý do**: Audit 2026-10-12 xác nhận histogram + tọa độ YOLO khớp DatasetNinja 1:1; cần đóng băng contract trước khi tin mAP sol1.
- **Ảnh hưởng đến kết quả đã có**: không đổi thứ tự class — checkpoint đang train trên sol1 vẫn tương thích.
- **Trạng thái**: **Approved 2026-10-12**. Chi tiết: `docs/LABEL_AUDIT_BOSCH.md`.

---

## [2026-10-12] Scope expansion P5–P7 — Approved (roadmap TinyLight-Mamba)

- **Mục thay đổi**: Research Contract mở rộng sau core evidence B0–B4; thêm multi-dataset, architecture layers, custom loss.
- **Trước (v4)**: Bosch-only core; một SSG gate; không custom loss; A6 BLOCKED đến khi có dataset 2.
- **Sau**:
  1. **Datasets**: Bosch vẫn core; thêm LISA/S²TLD + BDD100K-TL subset cho A6; VisDrone/AI-TOD chỉ stress multi-scale (tách metric).
  2. **Architecture layers (P5)**: sau Phase 4 go/no-go — SS2D/cross_scan → ShallowSSG(P2+P3) → LocalSSG → optional neck VSS → hybrid `TinyLight-Mamba-H`.
  3. **Loss (P6)**: composite `L_TinyLight` = NWD/InnerIoU + VFL + DFL + size-aware weighting; ablation từng thành phần.
  4. **Deploy**: production `.py` (anti-fuse layer wrap) + sol1 Linux server scripts.
  5. **Docs**: rename research plan → `TinyLight_Mamba_Research_Plan.md`; archive meta-reviews.
- **Lý do**: roadmap Cleanup → Server → kiến trúc hoàn chỉnh; vẫn giữ matched-capacity + criteria (a)–(e) cho core; mở rộng có kiểm soát từng lớp.
- **Ảnh hưởng đến kết quả đã có**: không — chưa có Research-Done runs.
- **Trạng thái**: **Approved 2026-10-12**.

---

## [2026-08-09] v4 Research Restructure — Approved (research audit bởi chuyên gia CV)

- **Mục thay đổi**: Toàn bộ Research Contract (PROJECT_SPEC Mục 5, semua Mục) + Implementation Plan
- **Trước (v3)**: 2 dataset core (Bosch + DTLD), Mamba-1/S6 engine, scale P3/P4/P5, A6 4 experiment A/B/C/D, tiêu chí (a) yêu cầu "cả Bosch & DTLD"
- **Sau (v4)**:
  1. **Dataset**: Bosch BSTLD là dataset core **duy nhất** cho P0-P1. Dataset test thứ 2 (TBD) chỉ dùng cho A6 cross-domain eval. DTLD → P2.3 nếu có.
  2. **Engine**: Mamba-2 (SSD, nhanh hơn 2-8x) là engine mặc định thay cho Mamba-1/S6. Thêm P2.8 (Ablation Mamba-1 vs Mamba-2 vs Mamba-3, P2 stretch).
  3. **Scale**: Thêm P2 (YOLO26 small-object head, stride ~4) vào A1 ablation. Scale khả dụng: P2/P3/P4/P5.
  4. **Resolution**: Khuyến nghị image_size ≥ 960 (lý tưởng 1280) để tránh mất tiny object khi resize.
  5. **Tiêu chí (a)**: Sửa từ "nhất quán cả Bosch & DTLD" thành "≥2 split của Bosch" (cho đến khi có dataset test thứ 2).
  6. **A6 Cross-domain**: Đơn giản hoá từ 4 experiment A/B/C/D → 2 experiment A (Bosch/Bosch) + B (Bosch/Test-Dataset). Ở trạng thái BLOCKED-ON-RESOURCE cho đến khi có dataset test.
  7. **YOLO26 context**: Ghi nhận STAL (Small-Target-Aware Label Assignment) đã có sẵn — SSG là bổ sung trên nền đó.
  8. **Đổi tên file Implementation Plan**: `TinyLight_Mamba_Implementation_Plan_v3.md` → `TinyLight_Mamba_Implementation_Plan.md` (bỏ suffix, đây là bản chính thức).
- **Lý do**: Research audit toàn diện (`RESEARCH_REVIEW_v4.md`, 2026-08-09) — phát hiện 3 blocker và 3 major issue cần sửa để dự án khả thi và cập nhật với SOTA.
- **Ảnh hưởng đến kết quả đã có**: không ảnh hưởng — dự án hiện ở pre-P0, chưa có run nào được thực thi.
- **Trạng thái**: **Approved** — đã áp dụng vào toàn bộ tài liệu.

---

## [2026-07-24] Đề xuất bổ sung từ review "Cải thiện Mamba.md" — Proposed, not yet approved

- **Mục thay đổi**: `PROJECT_SPEC.md` Mục 5 item 2 (định nghĩa size bucket) và item 4 (danh sách ablation A1-A7 khoá cứng)
- **Đề xuất 1**: Thêm **A9 — Robustness Benchmark** (gaussian_noise/motion_blur/jpeg_compression/brightness/contrast/gamma/rain/fog, mỗi loại ≥3 severity), ưu tiên **P2 (stretch)** — hiện đang bị `CONTEXT.md`/Implementation Plan v3 xếp nhầm thành **P0.13 bắt buộc**; cần retroactive-fix về đúng vị trí P2 hoặc xin duyệt giữ P0 một cách tường minh.
- **Đề xuất 2**: Thêm **A10 — Sensitivity d_state × expand** (d_state ∈ {8,16,32,64}, expand ∈ {1,2,4}, làm chung 1 lưới, không tách 2 ablation riêng), ưu tiên **P2 (stretch)** — hiện đang bị xếp nhầm thành **P1.13**.
- **Đề xuất 3**: Fine-grained Tiny sub-bucket (0-8/8-12/12-16/16-20px) — **CHỈ dùng exploratory/phân tích bổ trợ, KHÔNG thay thế** bucket 4 mức (Tiny/Small/Medium/Large) đã khoá trong báo cáo tiêu chí (a)-(e). Hiện đang ở **P1.8** trong checklist mà chưa có entry này — coi entry này là xác nhận hồi tố, không phải xin duyệt mới.
- **Đề xuất 4**: Ablation Gate Placement (Before/Inside/After Neck) — **P2**, cần xác nhận rõ ràng trước khi chạy rằng đây vẫn là "chèn gate tại điểm nối cố định có sẵn của neck", KHÔNG phải redesign neck (tránh vi phạm Non-goal ở `PROJECT_SPEC.md` Mục 8). Hiện đang ở **P2.6**.
- **Lý do**: review evaluation từ ChatGPT (`Cải thiện Mamba.md`, 2026-07-23), được phân loại lại bởi `EVAL_REVIEW_INTEGRATION.md` (2026-07-24) là Nhóm B (đụng Research Contract, cần duyệt) — nhưng `CONTEXT.md`/Implementation Plan v3 đã đưa thẳng cả 4 mục vào checklist chính thức mà không qua bước ghi changelog này trước. Entry này là bước khắc phục hồi tố (retroactive).
- **Ảnh hưởng đến kết quả đã có**: không ảnh hưởng — dự án hiện ở pre-P0, chưa có run nào được thực thi.
- **Trạng thái**: **chờ người phụ trách duyệt**. Cho tới khi duyệt: agent KHÔNG được code/chạy 4 mục trên như một phần core pipeline P0/P1/P2. Các phần khác của P0 (P0.1-P0.12) không bị chặn bởi entry này.

---

## [YYYY-MM-DD] <mẫu — sao chép khi cần thêm thay đổi mới>

- **Mục thay đổi**: <tham chiếu đúng mục trong research plan/project spec>
- **Trước**: ...
- **Sau**: ...
- **Lý do**: ...
- **Ảnh hưởng đến kết quả đã có**: <cần chạy lại run nào không, hay không ảnh hưởng>
- **Trạng thái**: <Proposed, not yet approved | Approved YYYY-MM-DD bởi <ai> | Rejected — lý do>


## 2026-10-31 — Complete Mamba-YOLO-T seed coverage (user requested)

User explicitly requested completion of missing models on both sol1 GPUs. Overrides the 2026-10-24 budget decision to stop Mamba-YOLO-T at one seed. Added detached workers for existing final runs seed 1 and 2, same 100 epochs / 1536 / batch 2 / random initialization as seed 0. Workers wait for idle GPUs, then train, score val and test, and refresh the baseline table. At launch both are WAITING_FOR_GPU; no new results claimed. Existing successful runs and checkpoints preserved. Snapshot: `results/sol1_20261031/`.


### Cập nhật 2026-10-31 22:12 (giờ Việt Nam)

Theo yêu cầu chạy ngay khi còn VRAM, đã bỏ điều kiện GPU rảnh hoàn toàn, dùng ngưỡng 11.000 MiB trống như launcher Mamba hiện có, batch 2. Hai worker đã chuyển RUNNING: GPU0 seed1 worker PID454542, train PID455347; GPU1 seed2 worker PID454543, train PID455341. Giữ nguyên các tiến trình PAR. Thông tin WAITING_FOR_GPU trước đó là trạng thái lịch sử.

## 2026-11-03 — Proposed: LUMEN-Detail, chưa triển khai/train

Theo yêu cầu khảo sát Internet và lập kế hoạch cải thiện, bổ sung `experiments/lumen_mamba/docs/IMPROVEMENT_RESEARCH_PLAN_20261103.md` cùng ledger16 nguồn. Ứng viên dự kiến thêm F2→F3 detail residual trong folder mới `experiments/lumen_detail_v1/`, giữ backbone/head pretrained; mở context/loss theo gate. Interface F2/F3/F4 khác v0 F3/F4, cần version riêng và kiểm graph/params. Không thay code hiện hành, metric, promotion threshold hoặc checkpoint. Không tuyên bố novelty/SOTA. Stop rule v0 tiếp tục có hiệu lực; đây là kế hoạch một giả thuyết mới, không tự động escalation100ep.


## 2026-11-05 — Nhánh loss baseline NWD0.1

Khởi chạy isolated `experiments/lumen_loss_v1`: YOLO26n baseline pretrained + smooth AdditiveNWD0.1, 1536/b2/30ep, seeds0/1/2, shared validation scorer; GPU0 seeds0→2 (worker445999), GPU1 seed1 (worker446000). GPU AMP synthetic loss/gradient PASS. Chưa có kết quả và chưa khẳng định cải thiện. Không mở test, không nâng cấp kiến trúc v0/v1 thất bại. Source snapshot và launch metadata lưu trên server `results/launch_20261105/`.


### 2026-11-05 21:37 +07 — Kiểm tra tiếp tục
Seed0/1 NWD đã scored; seed2 đang epoch14/30, worker445999 và train985523 còn hoạt động. Không khởi chạy trùng. 9 run v0 và 6 run Detail đều đã scored. Tiny AP50 NWD seed0/1=52.39/52.38%, thấp hơn baseline cùng seed53.07/53.30%. Chờ seed2 trước kết luận ba seed. Snapshot: reports/lumen_loss_trial_20261105/progress_2137.json.


## 2026-11-06 — Hoàn tất screening NWD và tổng hợp 18 run
NWD seed2 SUCCESS 00:20 +07. Đủ ba seed: tiny52.22±0.29%, mAP50 61.41±0.52%; native52.48±1.23%,62.45±0.43%. NWD giảm0.26pp tiny và1.04pp overall; không mở100ep/lambda sweep. Đã đóng băng snapshot18run, thống kê paired và per-class tại reports/lumen_progress_20261106/{snapshot.json,summary.json,SUMMARY.md}; tái lập bằng aggregate.py. Chưa khởi chạy train mới; bước tiếp theo audit lỗi/assignment trước nhánh mới.


## 2026-11-06 — Recipe v2 phase1/2 thực thi
Tạo experiments/lumen_recipe_v2, PHASE_PLAN.md. Audit4374train/719val: không path/content SHA256 overlap, không lỗi label theo kiểm tra hiện tại; chưa kiểm near duplicate/sequence. Train class instances off511/green4679/red3623/yellow371;5773/9184 đối tượng sqrt(area)<16px. GPU1 worker1730656 chạy diagnostic TRAIN-only32images, YOLO26n native1536/b2/100ep, no augmentation. Đây không phải independent validation, không tính mục tiêu80%, không dùng checkpoint này cho benchmark. GPU0 thiếu VRAM nên không mở job. Snapshot audit tại reports/lumen_recipe_v2_20261106.


## 2026-11-07 — Hue-only recipe ablation
Diagnostic32 TRAIN-only hoàn tất: shared mAP50=98.8851%,mAP50–95=85.5766%; không phải benchmark độc lập. Khởi chạy GPU1 worker2006166: hue0 seeds0→1→2, native YOLO26n pretrained gốc,30ep1536b2, tái sử dụng args baseline từngseed và chỉ thay hsv_h0.015→0 (cộng output/device). Contract đóng băng tại experiments/lumen_recipe_v2/docs/HUE0_CONTRACT.md. GPU0 thiếu VRAM nên không mở job. Shared scorer validation sau từng run; không test, không dùng checkpoint memorize.
