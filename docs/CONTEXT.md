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

> **Kiểm tra trực tiếp sol1 2026-10-31**: bộ tuning hiện hành đã có metric; bảng final có 8 cấu hình, 22 run test (7 cấu hình × 3 seed + Mamba-YOLO-T seed 0). Đã xuất snapshot và báo cáo tại `results/sol1_20261031/REPORT.md`. Hai seed Mamba còn thiếu đã xếp hàng trên GPU 0/1, PID worker 454021/454022, trạng thái WAITING_FOR_GPU do hai GPU đang chạy dự án PAR. Các mục lịch sử bên dưới chưa được audit lại toàn bộ; không coi checklist cũ là trạng thái server hiện tại.

> **Cập nhật lần cuối**: 2026-10-12
> **Giai đoạn hiện tại**: Label→Metric→Arch→Loss plan đang triển khai. Bosch label PASS; LISA nc=3 + S2TLD YOLO contracts khoá; `ap_by_bucket` thật; `hybrid_h` ≠ B5; AS-NWD hook. B0 GPU1 sol1 không interrupt. Research-Done: chưa.

### 2.1. Checklist trạng thái theo Phase (đối chiếu Implementation Plan Mục 13, v4)

```
Phase P0 (bắt buộc):
[x] P0.1  — Dựng cây thư mục + env setup  (2026-10-12 cleanup + production py)
[x] P0.2  — Implement SSG + scan_order + gate_utils (dùng Mamba-2 engine)
[x] P0.3  — Implement B1, B2 + param_flop_check
[x] P0.4  — Wrapper tích hợp YOLO26 (BackboneGateLayer anti-fuse)
[x] P0.5  — Data pipeline Bosch + size_bucket + leakage check (61.57% tiny)
[ ] P0.6  — Train B0 baseline thật trên Bosch  ← MỐC KHOÁ Research Contract (xem Mục 5) — chạy trên sol1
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

**Nguồn đầy đủ**: `TinyLight_Mamba_Research_Plan.md` Mục 2-4 (RQ+Contribution), Mục 3 (giả thuyết đầy đủ).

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
- **Label contract locked (Bosch)** — không đổi id class sau P0.6: `0=off, 1=green, 2=red, 3=yellow` (DatasetNinja / YOLO). Chi tiết: `docs/LABEL_AUDIT_BOSCH.md`. Legacy PascalCase chỉ cho YAML Bosch gốc.
- **LISA SoT**: Roboflow YOLO **nc=3** `go/stop/warning` — `docs/LABEL_AUDIT_LISA.md`; A6 qua `harmonize_to_bosch("lisa", id)`.
- **S2TLD SoT**: VOC→YOLO Bosch-aligned 4-class; `wait_on→yellow` — `docs/LABEL_AUDIT_S2TLD.md`.
- **Loss contract**: AS-NWD (`docs/LOSS_ASNWD.md`); claim TinyLight loss chỉ khi train hook `tinylight_loss_hooked=True`.
- **hybrid_h**: ShallowSSG(P2+P3)+LocalSSG(P3)+NeckVSS+DynamicRF — **không** alias B5; run_id riêng.
- **Dataset core**: Bosch BSTLD. A6: LISA/S2TLD sau audit `pass=true`. VisDrone = stress only.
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

> **Ưu tiên sau phiên 2026-10-31**: theo dõi `/mnt/data8tb/huydq/projects/tinylight-mamba/results/completion_20261031/` trên sol1. Worker tự chạy Mamba-YOLO-T seed 1/2 (100ep, 1536, batch 2), val/test và cập nhật baseline_table khi GPU trống. Không khởi chạy trùng; tải lại bảng khi cả hai state SUCCESS. Nếu FAILED, đọc log trước khi retry. Yêu cầu người dùng chạy nốt thay thế quyết định 2026-10-24 dừng Mamba ở một seed.

> **Trạng thái hiện tại (2026-10-12)**: Plan code + local CPU smoke xong (audits PASS, hybrid/AS-NWD/LISA smoke, `ap_by_bucket` pipeline + metrics.json). Sol1 sync/eval B0 bị chặn DNS từ máy này — chạy `scripts/run_plan_remaining.sh sol1` khi SSH được.

**Thứ tự tiếp**:
1. Không kill B0 seed0/1 trên GPU1.
2. Khi có `best.pt`: `python -m tinylight_mamba.evaluate ...` → cập nhật `docs/RESULTS.md` từ `metrics.json`.
3. GPU slot trống: smoke `hybrid_h`; loss ablation AS-NWD 30ep (output-dir riêng, không ghi đè `results/b0/`).
4. Sau LISA/S2TLD audit JSON xanh trên sol1: A6 smoke (`SMOKE_SECONDARY=1`).
5. Research gate: chỉ tin mAP khi label PASS + `ap_by_bucket` thật + (nếu claim loss) AS-NWD ablation có số.

Xem `CHANGELOG_RESEARCH.md` entries 2026-10-12 (labels / AS-NWD / hybrid_h).

---

## 7. BẢN ĐỒ TÀI LIỆU — KHI NÀO ĐỌC GÌ

| Tình huống | Đọc file nào | Mục cụ thể |
|---|---|---|
| Mới bắt đầu phiên làm việc | `CONTEXT.md` (file này) | Toàn bộ, 5 phút |
| Cần biết *vì sao* một thiết kế tồn tại | `TinyLight_Mamba_Research_Plan.md` | Tra theo Mục tương ứng |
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


### Cập nhật 2026-10-31 22:12 (giờ Việt Nam)

Theo yêu cầu chạy ngay khi còn VRAM, đã bỏ điều kiện GPU rảnh hoàn toàn, dùng ngưỡng 11.000 MiB trống như launcher Mamba hiện có, batch 2. Hai worker đã chuyển RUNNING: GPU0 seed1 worker PID454542, train PID455347; GPU1 seed2 worker PID454543, train PID455341. Giữ nguyên các tiến trình PAR. Thông tin WAITING_FOR_GPU trước đó là trạng thái lịch sử.

## Phiên thiết kế 2026-11-01

Theo yêu cầu người dùng, tạo nhánh nghiên cứu riêng `experiments/lumen_mamba/` gồm literature ledger, PLAN P0–P7, prototype context adapter/NWD và cấu hình. Chưa có detector adapter/trainer end-to-end, chưa train/deploy server. Syntax/JSON pass; CPU tensor tests chưa chạy vì Python local thiếu torch. Tiếp theo: hoàn tất full-text prior-art audit, CUDA tests, trainer integration và P0 data contract. Không thay contract/tiến trình TinyLight hiện hành.

## Cập nhật triển khai LUMEN

Đã viết `experiments/lumen_mamba/src/lumen_mamba/{model,train,evaluate,profile}.py`, cấu hình baseline/CNN/Mamba/NWD và launcher scorer chung. CPU tests đã pass: gate/loss gradients, zero-adapter equivalence, loss trên cả hai branch, synthetic epoch → checkpoint → predict/eval. Môi trường local `/home/yue/miniconda3/envs/tinylight-mamba` có torch; ghi chú trước về thiếu torch chỉ đúng Python mặc định. Server validation dùng bản copy `/tmp/lumen-code-validation`, không thay pipeline cũ. Tiếp theo full-resolution pilot và scientific ablations, không tự coi model đã cải thiện.

LUMEN CUDA smoke trên sol1 PASS: real Mamba2 forward/backward, AMP, half checkpoint reload; dùng headdim8, use_mem_eff_path=False và CC=/usr/bin/gcc-12. Không nâng cấp package của server.

Correction: native JSON evaluation auto-installed faster-coco-eval through Ultralytics. Added YOLO_AUTOINSTALL=false for subsequent LUMEN commands. GPU synthetic train+NWD/reload/predict/eval completed PASS.

## LUMEN server launch 2026-11-01

Deployed to `/mnt/data8tb/huydq/projects/tinylight-mamba/experiments/lumen_mamba`. Full-resolution pilot 1536/batch2 passed for real Mamba2 (2373 MiB peak allocated) and CNN (2133 MiB). Started GPU0 worker592547 for mamba2_1536_b2_30ep_s0, GPU1 worker591107 for baseline_1536_b2_30ep_s0 then cnn_control_1536_b2_30ep_s0. 30 epochs, seed0, pretrained yolo26n, native loss, train_tune/val_seq, workers0. Existing PAR/Mamba-T jobs preserved. After training each worker scores validation with shared scorer; no test. Logs/source snapshot under results/launch_20261101 on server. Full convergence/accuracy not yet known.

## 2026-11-02 LUMEN continuation

All seed0 30ep runs completed with shared validation scores. Tiny AP50 baseline .5307, CNN .5323, Mamba .4993: no promotion. User requested use of free GPU capacity. Launched seed1 fixed-recipe confirmation on GPU0 (Mamba), GPU1 (baseline then CNN), logs experiments/lumen_mamba/results/launch_20261102 on sol1. No new loss/100ep run authorized by scientific gate; preserve negative result.

## 2026-11-02 — PDF report delivered

Created 24-slide Vietnamese report `output/pdf/TinyLight_LUMEN_Report.pdf` styled after repository `Slide (6).pdf`. Reproducible source/assets/frozen JSON/provenance/QA at `reports/tinylight_lumen/`. Snapshot 18:50 +07 includes three Mamba-YOLO-T seeds and LUMEN seed0; seed1 still running. All 24 pages rendered; page size/numbering/fonts/text bounds/numeric checks passed. Actual shared-scorer buckets use original image coordinates (documented explicitly); no model/training changes made. To update after seed1: take a new read-only snapshot and revise frozen report inputs, keeping test/validation separate.

2026-11-02 22:43: user requested running all remaining GPU jobs. Launched all three LUMEN screening seed2 runs on GPU0 (baseline/CNN/Mamba, separate workers/logs), keeping recipe batch2/1536/30ep unchanged. Seed1 workers preserved; CNN1 remains scheduled after baseline1. See experiments/lumen_mamba/docs/RUNS.md. Do not launch duplicate seed2 runs.

## 2026-11-03 15:00 (+07) — screening finished, two-GPU diagnostics

All 9 LUMEN screening trainings and validation scorings completed (three seeds per baseline/CNN/Mamba). Tiny class-aware AP50 mean±sample std (%): baseline 52.48±1.23, CNN 52.33±1.21, Mamba 50.95±1.17. Mamba remains below promotion gate. Historical instructions above about running seed1/seed2 are superseded; do not relaunch them. Mamba-YOLO-T completion seed1/seed2 states also SUCCESS.

User requested continuing on both GPUs. Running validation-only full/no_context/no_adapter inference diagnostics over all three CNN and Mamba seeds. GPU0 worker2924209 Mamba; GPU1 worker2924306 CNN. Server output `experiments/lumen_mamba/results/diagnostics_20261103/`. First full repeat must match stored metrics before each intervention sequence. Next: check worker failures/completion and aggregate paired diagnostic deltas; distinguish inference intervention from retrained ablation. Do not promote to 100ep or add loss based solely on free GPU capacity. Frozen screening snapshot and summary: `reports/lumen_progress_20261103/`.

## 2026-11-03 — diagnostics completed; next plan

All 18 CNN/Mamba full/no_context/no_adapter diagnostics SUCCESS. Last worker finished 15:06:28 +07. No remaining LUMEN diagnostic worker. Two GPUs were subsequently occupied by PAR at status check; do not confuse those processes with LUMEN. Mamba no_context−full tiny mean delta +0.07 pp, signs inconsistent across seeds; no evidence of stable context benefit. Plan saved at `experiments/lumen_mamba/docs/NEXT_PHASE_PLAN_20261103.md`: audit learned alpha/beta, params, checkpoint selection, feature contribution and train-only gradients; classify tiny errors before choosing one new hypothesis. Keep v0 negative result, no automatic100ep/NWD escalation. Snapshot+paired stats in `reports/lumen_progress_20261103/`. No new train launched in this planning turn.

## 2026-11-03 — paper-based improvement plan

Theo yêu cầu tìm paper/Internet, tạo kế hoạch `experiments/lumen_mamba/docs/IMPROVEMENT_RESEARCH_PLAN_20261103.md` (Phase0–7) và `reports/lumen_research_20261103/PAPER_LEDGER.md` (16 nguồn, mức đọc rõ ràng). Đề xuất LUMEN-Detail: audit trước; SAHI resolution baseline; local-only vs F2-detail; chỉ thêm matched CNN/Mamba khi detail qua gate; loss/assignment/aug thử riêng. Folder v1 mới chỉ được đặc tả, chưa tạo model/code train. Không có training mới trong phiên này. Prior-art MHS-VIT/LGHVSS/LocalMamba/HDMamba khiến claim “YOLO+Mamba+gate là mới” không có cơ sở. Xem changelog để biết interface mới được đề xuất.

## 2026-11-04 — LUMEN-Detail trial implementation and launch

Implemented `experiments/lumen_detail_v1/`: matched F3 local-only(hidden48,12945 adapter params) and F2→F3 pixel-unshuffle detail-only(hidden32,12769 params). Native YOLO26 criterion/head, residual beta0.01; original v0 untouched. CPU equivalence/gradient/reload and synthetic trainer integration passed. Server full1536/batch2 AMP pilots passed (1961.56/1990.74MiB peak allocation). Earlier session stopped after pilots, not full training.

User requested continuing. Started seed0 30ep trials on04/11/2026 at13:58:29(+07): GPU0 local worker4111413, GPU1 detail worker4111414. Server root `/mnt/data8tb/huydq/projects/tinylight-mamba/experiments/lumen_detail_v1`; logs/source snapshot `results/launch_20261104`. Workers score validation after completion. No test, no new loss or Mamba in this first controlled pair. Seed1/2 not queued yet; resume explicitly disabled pending E2E schedule verification. Preserve other PAR/PhysMamba workloads.

04/11/2026 14:00:52(+07) startup verification: local/detail are actually training epoch1/30 (~130/~122 of2187 batches), finite displayed loss, child PIDs4111443/4111444, ~2.3GiB reported model GPU memory each. See startup_status.json under reports/lumen_detail_trial_20261104. No accuracy result yet.

## 2026-11-05 — continue LUMEN-Detail remaining seeds

Seed0 both SUCCESS+shared val: local tiny .5076/map50 .61315682, detail tiny .5007/map50 .61107124; below baseline seed0. User requested continuing models. Launched fixed seed1/2 queues00:46(+07): GPU0 worker321479 detail1→local2; GPU1 worker321480 local1→detail2. Same30ep/1536/batch2/native loss. Server `experiments/lumen_detail_v1/results/launch_20261105/`, source archive + launch.json. No Mamba/context/loss additions; no test. Evaluate all three seeds before conclusion; preserve negative results. See detail_v1/docs/RUNS.md and reports/lumen_detail_trial_20261105/snapshot.json.

## 2026-11-05 — detail screening finished; tiled baseline running

All six detail_v1 train+validation runs completed30ep. Tiny class-aware AP50 mean local51.03%, detail51.11%, below baseline52.48%; no architecture promotion. User continued request handled by next planned resolution diagnostic, not duplicate training. `tiled_trial.py`/`tiled_worker.sh` deployed: GPU0 worker436788 baseline seeds0→2, GPU1 worker436789 seed1, launched13:26:57(+07). Full control must reproduce reference then tiled+full (640px tiles/512stride/input1536, class-aware merge.7,maxdet300), validation719 images. Source checkpoint hashes checked; no test. Results `experiments/lumen_detail_v1/results/tiled_20261105/`; aggregate after success. This is custom SAHI-inspired inference, not official library reproduction. Six-run metrics frozen under reports/lumen_detail_trial_20261105/.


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
