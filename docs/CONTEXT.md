# CONTEXT.md — TinyLight-Mamba v4
### Tài liệu ngữ cảnh nhanh — ĐỌC FILE NÀY ĐẦU TIÊN, TRƯỚC MỌI PHIÊN LÀM VIỆC
### Đây là "bộ nhớ ngắn hạn" của dự án: tóm tắt, trạng thái, sự thật cần nhớ. Không thay thế 4 tài liệu chi tiết — chỉ định hướng nhanh rồi trỏ tới đúng chỗ cần đọc sâu.
### v4 (2026-08-09): Restructure cho thực tế dự án — Bosch là dataset core duy nhất, YOLO26 P2 scale, Mamba-2 làm engine mặc định.
### Tương thích với: `TinyLight_Mamba_Implementation_Plan.md` (v4, Mục 1–27)

---

## 0. CÁCH DÙNG FILE NÀY

File này là **living document** — cập nhật liên tục trong suốt vòng đời dự án (khác với `ContextMamba_Research_Plan_Final.md` và `PROJECT_SPEC.md`, vốn gần như cố định sau khi chốt). Mỗi khi agent bắt đầu một phiên làm việc mới:

1. Đọc Mục 1-2 (30 giây) để nhớ lại đang làm gì, đang ở đâu.
2. Đọc Mục 5 để biết quyết định nào đã chốt, không bàn lại.
3. Đọc Mục 6 để biết việc tiếp theo cần làm.
4. Chỉ khi cần chi tiết, mới mở `ContextMamba_Research_Plan_Final.md` (lý do khoa học), `PROJECT_SPEC.md` (nguyên tắc quyết định), hoặc `TinyLight_Mamba_Implementation_Plan.md` (code/API/lệnh chạy, gồm cả Mục 20-27 evaluation nâng cao) — xem bản đồ đầy đủ ở Mục 7.
5. **Sau khi hoàn thành bất kỳ task nào làm thay đổi trạng thái dự án, agent phải tự cập nhật Mục 2 và Mục 6 của file này** trước khi kết thúc phiên làm việc — nếu không, phiên làm việc kế tiếp (của agent khác hoặc chính agent này) sẽ mất định hướng.
6. **Không được coi P0 là "hoàn thành" chỉ vì P0.1-P0.8 đã tick** — P0.9-P0.12 (statistical significance, error analysis, failure gallery, complexity analysis — Implementation Plan Mục 20-23) là điều kiện cần bổ sung. P0.13 (Robustness Benchmark) đang ở trạng thái CHỜ DUYỆT trong `CHANGELOG_RESEARCH.md` — không chặn P0.6-P0.12 được coi là Research-Done nếu chưa duyệt.

---

## 1. TÓM TẮT 30 GIÂY

**Dự án**: TinyLight-Mamba — nghiên cứu thực nghiệm có kiểm soát về việc chèn một module Selective State Space (Mamba-2/SSD) vào detector YOLO26 để phát hiện traffic light siêu nhỏ (6–20px).

**Câu hỏi trung tâm (RQ)**:
> Selective state propagation nên áp dụng ở scale nào, theo scan strategy nào, và có thực sự khai thác context xung quanh vật thể siêu nhỏ — hay chỉ đơn thuần thêm capacity mô hình?

**Đây KHÔNG phải** một dự án "build detector tốt nhất". Đây là một dự án tạo **bằng chứng khoa học có kiểm soát**, dùng traffic light làm bài toán kiểm chứng. mAP tăng không phải mục tiêu cuối — bằng chứng rõ ràng, có rigor, trả lời đúng RQ mới là mục tiêu (xem `PROJECT_SPEC.md` Mục 1-2).

**Kể từ v4 (2026-08-09)**: sau research audit, cập nhật những thay đổi lớn:
- **Engine**: Mamba-2 (SSD, nhanh hơn 2-8x) thay Mamba-1/S6.
- **Scale**: Thêm P2 (YOLO26 small-object head) vào A1 ablation.
- **Dataset**: Bosch BSTLD là dataset core **duy nhất** cho P0-P1. Dataset test thứ 2 (TBD) chỉ dùng cho A6 cross-domain — đến khi có thì A6 ở trạng thái `BLOCKED-ON-RESOURCE`.
- **Resolution**: Khuyến nghị image_size ≥ 960 (lý tưởng 1280) để giữ tiny object không bị mất khi resize.
- **YOLO26 context**: STAL (Small-Target-Aware Label Assignment) đã có sẵn — SSG là bổ sung trên nền cơ chế tiny-object-aware đã có.

**Codebase nằm ở**: `tinylight-mamba/` (cấu trúc đầy đủ ở `TinyLight_Mamba_Implementation_Plan.md` Mục 1).

**Nền tảng kỹ thuật**: YOLO26 (Ultralytics, detector platform, paper arXiv:2606.03748) + `mamba-ssm` (state-spaces/mamba, Apache-2.0, Mamba-2/SSD làm engine chính) + Bosch BSTLD (dataset core duy nhất).

---

## 2. TRẠNG THÁI HIỆN TẠI CỦA DỰ ÁN

> **Cập nhật lần cuối**: 2026-08-09
> **Giai đoạn hiện tại**: P0.1 — đã dựng cây thư mục + codebase khung (52 files, 23 tests pass). Đang chờ dataset bosch để train thật.

### 2.1. Checklist trạng thái theo Phase (đối chiếu Implementation Plan Mục 13, v4)

```
Phase P0 (bắt buộc):
[ ] P0.1  — Dựng cây thư mục + env setup
[ ] P0.2  — Implement SSG + scan_order + gate_utils (dùng Mamba-2 engine)
[ ] P0.3  — Implement B1, B2 + param_flop_check
[ ] P0.4  — Wrapper tích hợp YOLO26 (bao gồm P2/P3/P4/P5 scale)
[ ] P0.5  — Data pipeline Bosch + size_bucket + leakage check
[ ] P0.6  — Train B0 baseline thật trên Bosch  ← MỐC KHOÁ Research Contract (xem Mục 5)
[ ] P0.7  — Ablation A1 (scale: P2/P3/P4/P5) — pilot 1 seed
[ ] P0.8  — Ablation A3, A4, A7 — multi-seed n=3
[ ] P0.9  — Statistical Significance Test (paired t-test, Wilcoxon, Cohen's d) cho A3/A4
[ ] P0.10 — Error Analysis (FP/FN theo nguyên nhân) trên B0 vs B3
[ ] P0.11 — Failure Case Gallery (6 nhóm, ≥8 ảnh/nhóm)
[ ] P0.12 — Complexity Analysis lý thuyết (Conv vs Attention vs Selective Scan)
[ ] P0.13 — Robustness Benchmark (8 corruption × severity) trên B0/B3  ⚠ CHỜ DUYỆT (CHANGELOG_RESEARCH.md)

Phase P1 (rất quan trọng — CHƯA bắt đầu khi P0 chưa xong hết, bao gồm P0.9-P0.12):
[ ] P1.1  — Ablation A2 (scan strategy)
[ ] P1.2  — Context Dependency Experiment (A5)          ← THỰC NGHIỆM QUAN TRỌNG NHẤT
[ ] P1.3  — Cross-domain evaluation (A6): Bosch → Test-Dataset  ⚠ BLOCKED-ON-RESOURCE (chưa có dataset test)
[ ] P1.4  — Efficiency metrics đầy đủ (gồm memory)
[ ] P1.5  — Visualization (A8)
[ ] P1.6  — Calibration (ECE + reliability diagram)
[ ] P1.7  — Occlusion Analysis
[ ] P1.8  — Fine-grained Tiny Bucket (0-8/8-12/12-16/16-20px)  ⚠ CHỜ DUYỆT (CHANGELOG_RESEARCH.md)
[ ] P1.9  — Day/Night/Weather Evaluation (theo condition_tags thật)
[ ] P1.10 — Gate Statistics (histogram/mean/var/entropy của σ(g))
[ ] P1.11 — Feature Visualization (t-SNE/UMAP/PCA)
[ ] P1.12 — PR Curve + F1
[ ] P1.13 — Ablation d_state (8/16/32/64) và expand (1/2/4)  ⚠ CHỜ DUYỆT (CHANGELOG_RESEARCH.md)

Phase P2 (stretch — CHƯA bắt đầu khi P1 chưa xong hết):
[ ] P2.1 — B5 (SSG đa scale)
[ ] P2.2 — B6 (YOLO11 + SSG)
[ ] P2.3 — Dataset thứ 3 (DTLD, Cityscapes TL++, hoặc BDD100K — nếu có)
[ ] P2.4 — Edge deployment
[ ] P2.5 — Ablation Sequence Length (20x20/40x40/80x80)
[ ] P2.6 — Ablation Gate Placement (Before/Inside/After Neck)  ⚠ CHỜ DUYỆT (CHANGELOG_RESEARCH.md)
[ ] P2.7 — Energy Consumption / TensorRT Benchmark / Jetson Deployment
[ ] P2.8 — Ablation Mamba-1 vs Mamba-2 vs Mamba-3 (engine version comparison)  [MỚI — v4]
```

**AGENT TASK bắt buộc**: mỗi khi hoàn thành 1 mục ở trên **và đạt Research-Done (không chỉ Code-Done — xem `PROJECT_SPEC.md` Mục 6)**, tick `[x]` và ghi thêm 1 dòng note ngắn (ví dụ: `P0.6 [x] — B0 trained Bosch, mAP50=xx.x, git commit abc123, 2026-08-01`). Không tick khi chỉ mới đạt Code-Done.

### 2.2. Blocker hiện tại

```
1. CHỈ CÓ 1 DATASET: Bosch BSTLD là dataset duy nhất hiện có.
   → P0-P1 train/eval hoàn toàn trên Bosch.
   → A6 (cross-domain) bị BLOCKED-ON-RESOURCE cho đến khi có dataset test thứ 2.
   → P1.3 tạm thời skip; các phần khác của P1 không bị ảnh hưởng.

2. 4 hạng mục Nhóm B CHỜ DUYỆT (đã ghi trong CHANGELOG_RESEARCH.md):
   - P0.13 Robustness Benchmark
   - P1.8 Fine-grained Tiny Bucket
   - P1.13 Ablation d_state/expand
   - P2.6 Gate Placement
   → Agent KHÔNG được code 4 mục này cho tới khi có xác nhận duyệt.

3. Chưa xác nhận GPU CUDA version trong môi trường build.
   → Cần kiểm tra trước P0.1.

4. Chưa rõ Bosch có nhãn occlusion/condition_tags gốc hay không.
   → Cần xác nhận trước P1.7/P1.9.
```

---

## 3. SỰ THẬT KHOA HỌC CẦN NHỚ LUÔN (condensed từ research plan)

| Thành phần | Nội dung cô đọng |
|---|---|
| **H0 (giả thuyết trung tâm)** | SSG cải thiện mAP Tiny nhiều hơn Large; lợi ích không biến mất khi so matched-capacity; lợi ích tăng khi context đầy đủ |
| **Tiêu chí (a)** | Δ mAP50(Tiny) − Δ mAP50(Large) ≥ 2.0 điểm, nhất quán trên ≥2 split của Bosch (sẽ mở rộng sang dataset test khi có) |
| **Tiêu chí (b)** | Vượt 1.0× std multi-seed (n=3) |
| **Tiêu chí (c)** | SSG vượt cả B1 (Attention-gate) và B2 (Conv-gate) matched-capacity, margin ≥1.0 mAP50 |
| **Tiêu chí (d)** | B3 (Mamba-2 selective) vs B4 (non-selective): ≥50% mức tăng biến mất khi bỏ selectivity |
| **Tiêu chí (e)** | Δ mAP(SSG−B0) trên Full context ≥ trên Context-masked, margin ≥1.0 mAP50 |
| **5 RQ** | RQ1 scale (A1) · RQ2 scan (A2) · RQ3 why/selectivity (A3,A4,A7) · RQ4 context (A5) · RQ5 generalization (A6) |
| **Novelty KHÔNG dựa vào** | "Đầu tiên kết hợp YOLO26+Mamba" — chỉ là điều kiện cần, không phải nội dung chính |
| **Novelty dựa vào** | Nghiên cứu có kiểm soát về scale (P2-P5)/scan/selectivity/context/generalization cho tiny-object SSM intervention |

**Nguồn đầy đủ**: `ContextMamba_Research_Plan_Final.md` Mục 2-4 (RQ+Contribution), Mục 3 (giả thuyết đầy đủ).

### 3.1. Chuẩn evaluation bổ sung (từ Evaluation Review + v4)

Tiêu chí (a)-(e) ở trên trả lời **RQ khoa học**. Nhưng để bằng chứng đó *thuyết phục được reviewer*:

| Câu hỏi reviewer | Trả lời bằng | Chi tiết kỹ thuật |
|---|---|---|
| Q1: Improvement có ý nghĩa thống kê không? | Statistical Significance Test | IP Mục 20 |
| Q2: Model sai ở đâu? | Error Analysis + Failure Case Gallery | IP Mục 21, 22 |
| Q3: Robust với điều kiện thực tế không? | Robustness Benchmark (CHỜ DUYỆT) | IP Mục 24 |
| Q4: Lợi ích từ Mamba-2 hay chỉ do tăng capacity? | matched-capacity B1/B2 (tiêu chí c) | IP Mục 4 |
| Q5: Mamba-2 vs Mamba-1/3? | Ablation A11 (P2 stretch, mới ở v4) | IP Mục 26 |

---

## 4. SỰ THẬT KỸ THUẬT CẦN NHỚ LUÔN

### 4.1. API Mamba-2 gốc (state-spaces/mamba) — engine mặc định

```python
from mamba_ssm import Mamba2
model = Mamba2(d_model=dim, d_state=64, d_conv=4, expand=2).to("cuda")
y = model(x)   # x: (B, L, C) -> y: (B, L, C), cùng shape
```

Cài đặt: `pip install causal-conv1d>=1.4.0 --no-build-isolation` rồi `pip install mamba-ssm --no-build-isolation`. Cờ `--no-build-isolation` **bắt buộc**.

### 4.2. Kiến trúc tổng quát

```
Ảnh (≥960px) → YOLO26 Backbone (không đổi) → [SSG tại scale Pk] → YOLO26 Neck/Head (không đổi) → Output
```

Scale khả dụng: **P2/P3/P4/P5** (thêm P2 — YOLO26 small-object head, stride ~4). Chỉ 1 module mới (SSG). Không dual-branch, không multi-scale fusion phức tạp, không temporal.

### 4.3. Baseline bắt buộc

```
B0: YOLO26 gốc (có thể dùng yolo26n-p2.yaml để tận dụng P2 head)
B1: + Attention-gate (matched-capacity với SSG, ±5%)
B2: + Plain-conv-gate (matched-capacity với SSG, ±5%)
B3: + SSG (Mamba-2, selective)      ← kiến trúc chính
B4: + SSG ép non-selective
```

### 4.4. Dataset

```
Bosch BSTLD  — dataset core DUY NHẤT cho P0-P1, đăng ký qua HCI Heidelberg
Test-Dataset — TBD (người dùng upload sau), chỉ dùng cho A6 cross-domain eval
DTLD         — nếu có trong tương lai, xếp vào P2.3 (stretch, dataset thứ 3)
```

Size bucket cố định (theo diện tích bbox, **ảnh đã resize** về kích thước train): `Tiny <16², Small 16²-32², Medium 32²-96², Large >96²`. **Không đổi**.

**Resolution**: Khuyến nghị `image_size ≥ 960` (lý tưởng 1280) — vì resize về 640 sẽ làm tiny object (6px) giảm còn ~3px, không thể detect được.

### 4.5. File/module trung tâm cần biết vị trí

```
src/tinylight_mamba/modules/ssg.py            — module chính (Mamba-2 engine, IP Mục 3.1)
src/tinylight_mamba/modules/scan_order.py     — 3 scan strategy (IP Mục 3.2)
src/tinylight_mamba/data/context_transform.py — Full/Local-crop/Context-masked (A5, IP Mục 6.4)
src/tinylight_mamba/param_flop_check.py       — verify matched-capacity ±5%
src/tinylight_mamba/logging_utils.py          — logging helper chung [run_id][LEVEL]
src/tinylight_mamba/eval_extra/               — statistics, error_analysis, failure_gallery, complexity_analysis, robustness, calibration, occlusion_eval, memory_profile
src/tinylight_mamba/viz/                      — gate_heatmap, gate_statistics, feature_embedding, gradcam
tests/                                         — unit tests bắt buộc pass trước mọi thực nghiệm (IP Mục 9)
tests/integration/                             — 5 integration tests: pytest -m integration (IP Mục 18)
results/{ablation_id}/.../metrics.json        — schema kết quả cố định — nguồn duy nhất cho số liệu báo cáo
results/{ablation_id}/.../status.json         — PENDING|RUNNING|SUCCESS|FAILED
docs/failure_log.md                            — nhật ký lỗi hạ tầng
docs/complexity_analysis.md                    — bảng Big-O Conv/Attention/Selective-Scan
CHANGELOG_RESEARCH.md                          — mọi thay đổi so với pre-registered criteria
configs/_yolo26_layer_map.yaml                — tự sinh bởi scripts/inspect_yolo26_layers.py
results/param_flop_report.json                — verify B1/B2 matched-capacity
```

**Nguồn đầy đủ**: `TinyLight_Mamba_Implementation_Plan.md` toàn bộ.

---

## 5. QUYẾT ĐỊNH ĐÃ CHỐT — KHÔNG BÀN LẠI TRỪ KHI CÓ THAY ĐỔI GHI TRONG `CHANGELOG_RESEARCH.md`

- Không làm temporal/video — chỉ static image.
- Không redesign backbone/neck YOLO26 — chỉ chèn 1 module gate.
- **Dataset core**: Bosch BSTLD (duy nhất). Dataset test thứ 2 (TBD) chỉ cho A6. Dataset thứ 3 (DTLD) chỉ khi P0+P1 xong.
- Ngưỡng tiêu chí (a)-(e) ở Mục 3 — cố định. Riêng (a): "≥2 split của Bosch" (thay vì "cả Bosch & DTLD").
- Size bucket cố định (Mục 4.4) — không đổi.
- n ≥ 3 seed cho mọi con số dùng làm bằng chứng chính.
- Gate heatmap/gate statistics chỉ là bằng chứng định tính bổ trợ — **không thay thế** Ablation A5.
- Ưu tiên A5 (context) và A6 (cross-domain) cao hơn B5/B6 (stretch).
- **Engine**: Mamba-2 (SSD) là mặc định, thay cho Mamba-1/S6.
- **Scale**: P2/P3/P4/P5 (thêm P2 cho tiny object).
- **Resolution**: image_size ≥ 960 (khuyến nghị 1280).
- Với n=3 seed, **Cohen's d và 95% CI là bằng chứng chính**, không dùng riêng `p_value`.

**Nếu agent thấy cần thay đổi bất kỳ điều nào ở trên**: ghi đề xuất vào `CHANGELOG_RESEARCH.md` mục "Proposed, not yet approved" trước (xem `PROJECT_SPEC.md` Mục 5, Mục 8).

---

## 6. VIỆC TIẾP THEO CẦN LÀM

> **Trạng thái hiện tại**: chưa có dòng code nào được viết. Tài liệu đã được audit và restructure (v4, 2026-08-09).

**Việc tiếp theo (theo đúng thứ tự P0)**:
1. `P0.1` — Dựng cây thư mục dự án theo đúng cấu trúc ở `TinyLight_Mamba_Implementation_Plan.md` (v4), viết `scripts/setup_env.sh` cài Mamba-2 engine.
2. Sau khi P0.1 đạt DONE WHEN (pytest chạy sạch trên logic thuần Python) → chuyển sang `P0.2` (implement SSG với Mamba-2).
3. Không được nhảy cóc sang P0.3 trở đi trước khi P0.1, P0.2 đạt Code-Done + có test pass.
4. Khi tới P0.8, lập tức nối tiếp bằng P0.9-P0.12 trên cùng bộ kết quả.

**Trước khi bắt đầu P0.1, agent nên**:
- Đọc `TinyLight_Mamba_Implementation_Plan.md` Mục 1-3 đầy đủ, và lướt nhanh Mục 20-24.
- Xác nhận môi trường có GPU CUDA khả dụng, ghi vào Mục 2.2 nếu không có.
- Xác nhận Bosch có cung cấp nhãn occlusion/condition_tags không.
- Đọc `RESEARCH_REVIEW_v4.md` để hiểu toàn bộ lý do thay đổi giữa v3→v4.

---

## 7. BẢN ĐỒ TÀI LIỆU — KHI NÀO ĐỌC GÌ

| Tình huống | Đọc file nào | Mục cụ thể |
|---|---|---|
| Mới bắt đầu phiên làm việc | `CONTEXT.md` (file này) | Toàn bộ, 5 phút |
| Cần biết *vì sao* một thiết kế tồn tại | `ContextMamba_Research_Plan_Final.md` | Tra theo Mục tương ứng |
| Không chắc nên làm gì khi 2 lựa chọn đều "hợp lý" | `PROJECT_SPEC.md` | Mục 7 (thứ tự ưu tiên ra quyết định) |
| Cần viết code cụ thể, tra API/cấu trúc file | `TinyLight_Mamba_Implementation_Plan.md` | Tra theo Mục tương ứng |
| Kết quả không như kỳ vọng, không chắc có nên đổi thiết kế | `PROJECT_SPEC.md` | Mục 2.4 (negative results), Mục 5 (research contract) |
| Sắp thay đổi một tiêu chí/ngưỡng đã chốt | `PROJECT_SPEC.md` Mục 5 + `CHANGELOG_RESEARCH.md` | Ghi log trước khi đổi |
| Cần biết đang ở phase nào, việc gì tiếp theo | `CONTEXT.md` (file này) | Mục 2, Mục 6 |
| Gặp lỗi khi chạy | `TinyLight_Mamba_Implementation_Plan.md` | Mục 17 (Fallback & Error Recovery) |
| Cần biết lý do thay đổi v3→v4 | `RESEARCH_REVIEW_v4.md` | Toàn bộ |

---

## 8. QUY TẮC KHÔNG ĐƯỢC VI PHẠM (rút gọn từ `PROJECT_SPEC.md` Mục 2)

1. Không nới ngưỡng matched-capacity ±5% để "cho qua" B1/B2.
2. Không cắt Ablation A5/A6 để làm baseline stretch (B5/B6) trước.
3. Không dùng gate heatmap/gate statistics thay cho Ablation A5 làm bằng chứng "SSM khai thác context".
4. Không thử nhiều seed rồi chỉ báo cáo seed "đẹp" (p-hacking).
5. Không đổi tiêu chí pre-registered sau khi đã thấy số liệu, trừ khi ghi `CHANGELOG_RESEARCH.md` trước.
6. Không âm thầm bỏ qua job FAILED — mọi job lỗi phải ghi vào `failed_jobs.log`/`docs/failure_log.md`.
7. Không ép logic error analysis để giảm số lượng nhóm `other` xuống 0.
8. Không lấy `p_value` một mình làm kết luận khi n=3 — luôn đọc cùng `cohens_d` và 95% CI.
9. Không trộn robustness corruption vào augmentation lúc train baseline.

---

## 9. GHI CHÚ VỀ VIỆC DUY TRÌ FILE NÀY

- Mục 1, 3, 4, 5, 7, 8 gần như cố định — chỉ sửa khi research plan/project spec/implementation plan thay đổi.
- Mục 2 (trạng thái) và Mục 6 (việc tiếp theo) **phải cập nhật sau mỗi phiên làm việc có thay đổi trạng thái**.
- Nếu phát hiện Mục 2/6 không khớp với trạng thái thực tế, **sửa lại ngay lập tức**.
- **v4 (2026-08-09)**: Toàn bộ file được restructure dựa trên `RESEARCH_REVIEW_v4.md` — các thay đổi chính: (1) Bosch là dataset core duy nhất, (2) Mamba-2 làm engine mặc định, (3) thêm P2 scale, (4) image_size ≥ 960, (5) sửa tiêu chí (a) thành "≥2 split của Bosch".
