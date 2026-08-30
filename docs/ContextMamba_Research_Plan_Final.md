# TinyLight-Mamba: Selective-Scan Gate cho Tiny Traffic Light Detection
## Research Plan hoàn thiện — Mục tiêu: CVPR / ICCV / ECCV (A*) hoặc IEEE TITS
### Bản cập nhật v4 (2026-08-09) — điều chỉnh theo research audit: Bosch là dataset core duy nhất, YOLO26 P2 scale, Mamba-2 engine
### Bản viết lại (2026-07-24) — thay thế hoàn toàn bản "ContextMamba" đa nhánh trước đó

> **GHI CHÚ QUAN TRỌNG VỀ NGUỒN GỐC TÀI LIỆU**: Bản trước của tài liệu này (tên file cũ:
> `ContextMamba_Research_Plan_Final.md`, kiến trúc đa nhánh Local-Detail + Context-Branch + ACF,
> baseline gồm RT-DETR/DINO, dataset core gồm cả BDD100K, ngân sách 2×RTX 4090/10-12 tuần) đã
> được **thay thế hoàn toàn** bởi bản này, theo quyết định phạm vi ngày 2026-07-24: dự án đi theo
> hướng đơn giản hoá — **1 module Selective-Scan Gate (SSG)** chèn tại 1 scale của YOLO26, thay vì
> kiến trúc đa nhánh với Adaptive Context Fusion. Quyết định này được ghi nhận thay vì đặt trong
> `CHANGELOG_RESEARCH.md` vì đây là **thời điểm pre-registration ban đầu** (dự án đang ở pre-P0,
> chưa có run nào chạy) — `CHANGELOG_RESEARCH.md` chỉ ghi thay đổi *sau khi* Research Contract đã
> khoá (từ P0.6, xem `PROJECT_SPEC.md` Mục 5). Nội dung kiến trúc đa nhánh/CCGM/RT-DETR/DINO/BDD100K-core
> của bản cũ không còn giá trị tham chiếu và không nên dùng lại.
>
> **Số Mục trong tài liệu này được thiết kế khớp chính xác với mọi chỗ `CONTEXT.md`,
> `PROJECT_SPEC.md`, `TinyLight_Mamba_Implementation_Plan.md`, `EVAL_REVIEW_INTEGRATION.md`
> đã trích dẫn "research plan Mục X" — không cần sửa lại các trích dẫn đó ở 4 tài liệu kia.**

---

## 0. TÓM TẮT ĐIỀU HÀNH

TinyLight-Mamba là một nghiên cứu thực nghiệm có kiểm soát, dùng traffic light siêu nhỏ (6-20px,
Bosch BSTLD) làm bài toán kiểm chứng cho câu hỏi tổng quát hơn: **selective state-space
propagation (Mamba-2/SSD) nên áp dụng ở scale nào, theo scan strategy nào, và có thực sự khai thác
context xung quanh vật thể siêu nhỏ hay chỉ đơn thuần thêm capacity mô hình?**

Thiết kế cốt lõi: chèn **một module duy nhất** — Selective-Scan Gate (SSG) — vào một scale cụ thể
(P2, P3, P4, hoặc P5) của backbone YOLO26, dùng Mamba-2 (SSD, nhanh hơn Mamba-1/S6 từ 2-8x) làm
engine chính. Cộng residual qua channel gate học được. Không redesign backbone/neck. mAP tăng không phải mục tiêu cuối — bằng chứng có kiểm soát trả lời đúng RQ mới là
mục tiêu, dù câu trả lời là "có" hay "không" (xem `PROJECT_SPEC.md` Mục 1-2 cho triết lý đầy đủ).

So với hướng đi tham vọng hơn (kiến trúc đa nhánh, nhiều baseline transformer, 3 dataset core) đã
bị loại bỏ, bản kế hoạch này **đánh đổi độ phủ literature rộng lấy tính khả thi và rigor sâu cho
một cá nhân/nhóm nhỏ** — mọi baseline, ablation, tiêu chí đều được chọn để một người có thể tự
thực thi và kiểm chứng được đầy đủ trong ngân sách compute vừa phải, không giả định sẵn hạ tầng
2 GPU hay lịch trình phòng lab.

---

## 1. RESEARCH QUESTION & VỊ TRÍ TRONG LITERATURE

**Câu hỏi nghiên cứu:**
> Tiny Traffic Light Detection có rơi vào vùng mà selective state space modeling được kỳ vọng
> mang lại lợi ích (theo lý thuyết long-sequence/content-aware propagation của Mamba), và nếu có,
> SSM nên đảm nhận vai trò kiến trúc cụ thể nào — ở scale nào, theo scan-order nào, và lợi ích đó
> có phải do tính selective (input-dependent B/C/Δ) hay chỉ do việc thêm một module context bất kỳ?

**Tam giác định vị trong literature:**
- **Mamba (Gu & Dao, 2023)**: nền tảng lý thuyết selective SSM — long-range, content-aware,
  linear-time.
- **MambaOut (CVPR 2025)**: phản biện — SSM không cần thiết cho task không long-sequence/
  non-autoregressive (ImageNet classification), nhưng có thể cần cho task long-sequence (COCO
  detection, ADE20K segmentation). TinyLight-Mamba áp dụng chính phương pháp luận
  size/condition-stratified analysis mà MambaOut dùng để kết luận, cho một domain cụ thể
  (autonomous driving, tiny-object).
- **MV-YOLO (TGRS 2025)**: bằng chứng thực nghiệm SSM giúp small-object detection
  (VisDrone/DIOR/UCAS-AOD) qua MVM/MSAVM + CCGM (Context-Cue Guidance Module — top-down
  dynamic-upsample + conv fusion), nhưng **không cô lập được nguyên nhân**: kết quả của họ không
  phân biệt được "SSM thực sự cần" khỏi "thêm bất kỳ context module nào cũng được", và không kiểm
  chứng trực tiếp liệu module của họ có khai thác context xa hay chỉ tăng capacity cục bộ.

→ TinyLight-Mamba lấp đúng khoảng trống: **một task cực đoan về appearance-poverty** (6-20px) +
**hai thiết kế thực nghiệm cô lập nguyên nhân mà MV-YOLO thiếu** — (i) so sánh với baseline
**matched-capacity non-SSM** (B1 Attention-gate, B2 Conv-gate — cùng vai trò gate/residual như SSG,
chỉ khác cơ chế mixing) để tách "cần SSM" khỏi "cần thêm 1 module bất kỳ", và (ii) **Context
Dependency Experiment (Ablation A5, Mục 11)** — thao túng trực tiếp lượng context không gian sẵn
có tại thời điểm eval để kiểm tra xem SSM có thực sự dùng context xa hay không, thay vì chỉ suy
luận gián tiếp qua so sánh kiến trúc.

---

## 2. RESEARCH QUESTIONS TỔNG QUAN (RQ1-RQ5)

| RQ | Câu hỏi | Ablation trả lời | Thành phần code chính (Implementation Plan) |
|---|---|---|---|
| RQ1 | SSM nên áp dụng ở scale nào (P2/P3/P4/P5)? | A1 | `models/yolo26_wrapper.py`, config `model.scale` |
| RQ2 | Chiến lược scan nào (row_major/bidirectional/cross_scan)? | A2 | `modules/scan_order.py` |
| RQ3 | Lợi ích đến từ selectivity hay chỉ từ capacity? | A3, A4, A7 | `modules/attn_gate.py`, `modules/conv_gate.py`, `modules/ssg.py` (`force_non_selective`) |
| RQ4 | SSM có thực sự khai thác context không? **(quan trọng nhất)** | **A5** | `data/context_transform.py` |
| RQ5 | Có tổng quát hoá qua domain khác (Bosch → Test-Dataset) không? | A6 | `data/annotation_normalize.py`, config `dataset.train_domain`/`test_domain` |

Bảng này khớp 1-1 với `PROJECT_SPEC.md` Mục 3 (Bản đồ câu hỏi nghiên cứu ↔ thành phần code) — hai
tài liệu phải luôn đồng bộ, sửa 1 nơi phải sửa nơi kia.

---

## 3. GIẢ THUYẾT TRUNG TÂM (H0) & TIÊU CHÍ PRE-REGISTERED (a)-(e)

### H0 — Giả thuyết trung tâm

> SSG cải thiện mAP của traffic light Tiny nhiều hơn Large; lợi ích này **không biến mất** khi so
> sánh với baseline matched-capacity (không phải chỉ do thêm tham số/FLOPs); và lợi ích **tăng lên**
> khi mô hình có đủ context không gian xung quanh vật thể (không phải chỉ do overfit texture cục
> bộ).

H0 có 3 mệnh đề độc lập, mỗi mệnh đề cần bằng chứng riêng — **không mệnh đề nào có thể dùng làm
bằng chứng cho mệnh đề khác**:

1. "Tiny hưởng lợi nhiều hơn Large" → tiêu chí (a), (b) — bằng chứng: Ablation A3.
2. "Không biến mất khi matched-capacity" → tiêu chí (c) — bằng chứng: Ablation A4. Và cụ thể hoá
   thêm: "lợi ích đến từ *selectivity*, không chỉ từ *có SSM*" → tiêu chí (d) — bằng chứng:
   Ablation A7.
3. "Tăng khi có đủ context" → tiêu chí (e) — bằng chứng: **Ablation A5** (Mục 11).

### Tiêu chí support (định lượng, **quyết định trước khi chạy thí nghiệm, không đổi sau khi thấy
số liệu** — xem `PROJECT_SPEC.md` Mục 2.4, Mục 5 item 1):

```
(a) Δ mAP50(Tiny) − Δ mAP50(Large) ≥ 2.0 điểm mAP50
    - Δ mAP50(bucket) = mAP50(SSG=B3, bucket) − mAP50(B0, bucket)
    - Nhất quán trên ≥2 split của Bosch (và sẽ mở rộng sang dataset test thứ 2 khi có)

(b) Δ ở tiêu chí (a) vượt quá 1.0× std của multi-seed (n=3)
    - Tức: |Δ| > 1.0 × std([Δ_seed0, Δ_seed1, Δ_seed2])
    - Không dùng riêng p_value để kết luận khi n=3 nhỏ — luôn đọc cùng Cohen's d và 95% CI
      (xem Mục 12.C, Implementation Plan Mục 20)

(c) SSG (B3) vượt CẢ B1 (Attention-gate) VÀ B2 (Conv-gate) — 2 baseline matched-capacity
    (±5% params/FLOPs, verify bằng param_flop_check.py) — margin ≥ 1.0 điểm mAP50
    trên Bosch

(d) B3 (SSG, selective/Mamba-2) so với B4 (SSG ép non-selective):
    ≥ 50% mức tăng mAP (so với B0) biến mất khi bỏ selectivity
    - Công thức: [ΔmAP(B3) − ΔmAP(B4)] / ΔmAP(B3) ≥ 0.50

(e) Δ mAP(SSG−B0) trên context "Full" ≥ Δ mAP(SSG−B0) trên context "Context-masked"
    (Ablation A5, Mục 11), margin ≥ 1.0 điểm mAP50
    - Đây là bằng chứng trực tiếp duy nhất cho việc SSM "khai thác context" — KHÔNG được thay
      bằng gate heatmap σ(g) định tính (xem Mục 13.3)
```

Đây là nội dung đầy đủ mà `PROJECT_SPEC.md` Mục 5 item 1 gọi là "ngưỡng tiêu chí support (a)-(e),
research plan Mục 3" — Mục này chính là nguồn.

---

## 4. ĐÓNG GÓP KHOA HỌC & POSITIONING CHO PAPER

Không claim "Mamba mới cho detection" (đã có MV-YOLO). Claim chính xác, 3 tầng:

1. **Framework khoa học**: hypothesis-first (H0 + tiêu chí (a)-(e) pre-registered), không
   architecture-first — hiếm trong literature vision-Mamba.
2. **Hai thiết kế cô lập nguyên nhân mà MV-YOLO không có**:
   - So sánh matched-capacity với baseline non-SSM cùng vai trò gate (B1 Attention-gate, B2
     Conv-gate) — tách "cần SSM" khỏi "cần thêm 1 module context bất kỳ" (tiêu chí c), và selectivity
     ablation B3 vs B4 tách riêng "cần input-dependent B/C/Δ" khỏi "chỉ cần kiến trúc SSM nói
     chung" (tiêu chí d).
   - **Context Dependency Experiment (Ablation A5, Mục 11)** — thao túng trực tiếp lượng context
     không gian tại eval time, thay vì chỉ suy luận gián tiếp qua kiến trúc. Đây là đóng góp
     phương pháp luận sắc hơn cả "module swap" — kiểm chứng trực tiếp cơ chế, không chỉ so sánh
     kết quả cuối.
3. **Size/condition-stratified analysis làm bằng chứng chính**, theo đúng phương pháp luận
   MambaOut dùng để kết luận — áp dụng cho một tiny-object task cụ thể domain (autonomous driving)
   thay vì classification/generic detection.

**Câu literature-positioning cho phần Related Work (bắt buộc phải viết rõ)**: "CCGM (MV-YOLO) đã
thực hiện context guidance top-down qua dynamic-upsample + conv fusion trải khắp backbone; công
trình này không tái hiện chính xác CCGM, mà thay vào đó so sánh SSG với hai baseline
matched-capacity tổng quát hơn (attention-gate, conv-gate) đóng vai trò kiểm soát cho *bất kỳ* cơ
chế context/gating nào — và quan trọng hơn, bổ sung Ablation A5 (Context Dependency), một thực
nghiệm trực tiếp kiểm tra liệu cơ chế SSM có thực sự khai thác context hay không, điều mà MV-YOLO
không kiểm chứng." **Rủi ro cần chuẩn bị rebuttal**: reviewer có thể hỏi "vì sao không so sánh trực
tiếp với CCGM?" — câu trả lời chuẩn bị sẵn: claim khoa học chính (matched-capacity superiority +
context-exploitation) không phụ thuộc vào việc tái hiện chính xác 1 module cụ thể trong literature,
chỉ cần một baseline non-selective cùng vai trò gate là đủ để cô lập biến số selectivity.

---

## 5. DATASET CORE & ĐỊNH NGHĨA SIZE BUCKET

### 5.1. Dataset core (1 dataset chính, 1 dataset test TBD)

```
Bosch BSTLD  — dataset core DUY NHẤT cho train/eval P0-P1, đăng ký qua HCI Heidelberg
Test-Dataset — TBD (người dùng upload sau), chỉ dùng cho A6 cross-domain eval (zero-shot)
DTLD         — nếu có trong tương lai, xếp vào P2.3 (stretch, dataset thứ 3)
```

Dataset thứ 3 (Cityscapes TL++, BDD100K, hoặc LISA) chỉ được xem xét ở **P2 (stretch)**, sau khi
toàn bộ P0+P1 đạt Research-Done — xem `PROJECT_SPEC.md` Mục 8 (Non-goals) và
`CONTEXT.md`/Implementation Plan Mục 13 (P2.3).

### 5.2. Định nghĩa Size Bucket (cố định, theo diện tích bbox trên **ảnh gốc**, trước resize)

```
Tiny:   diện tích bbox ∈ [0, 16²)         =  [0, 256) px²
Small:  diện tích bbox ∈ [16², 32²)       =  [256, 1024) px²
Medium: diện tích bbox ∈ [32², 96²)       =  [1024, 9216) px²
Large:  diện tích bbox ∈ [96², ∞)         =  [9216, ∞) px²
```

**Lưu ý bắt buộc**: định nghĩa này tính theo **diện tích** (area = width × height của bbox), KHÔNG
phải cạnh tuyến tính (√area). Đây là 1 trong 6 mục của Research Contract khoá cứng ngay khi P0.6
bắt đầu (`PROJECT_SPEC.md` Mục 5 item 2) — trùng khớp chính xác với
`src/tinylight_mamba/data/size_bucket.py` (Implementation Plan Mục 6.1). Không đổi ngưỡng này,
kể cả khi có fine-grained tiny sub-bucket bổ sung cho mục đích phân tích (Mục 25.3 Implementation
Plan — sub-bucket đó là Nhóm B, cần duyệt riêng, xem `CHANGELOG_RESEARCH.md`).

### 5.3. Harmonization annotation (chỉ cần khi có dataset thứ 2, dùng cho A6)

- Hiện tại chỉ có Bosch: không cần harmonization cross-dataset cho P0-P1.
- Khi có dataset test thứ 2: chuẩn hoá quy ước bounding box (Bosch: bao vùng đèn sáng vs Dataset-Test có thể có quy ước khác) —
  mismatch này phải ghi vào `docs/annotation_mismatch_report.md`, dùng làm input cho Limitation.
- Chuẩn hoá class mapping: ghi vào `configs/_class_mapping.yaml`.

---

## 6. KIẾN TRÚC — SELECTIVE-SCAN GATE (SSG)

### 6.1. Luồng dữ liệu tổng quan

```
Ảnh → YOLO26 Backbone (KHÔNG đổi) → [SSG chèn tại scale Pk được chọn] → YOLO26 Neck/Head (KHÔNG đổi) → Output
```

Chỉ **một** module mới (SSG, dùng Mamba-2 engine) được chèn vào **một** (hoặc, cho B5 stretch,
đồng thời vài) scale cụ thể của backbone, trước khi feature đi vào neck. Không dual-branch,
không multi-scale fusion phức tạp, không context-propagation đệ quy qua các scale, không temporal.
Đây là điểm khác biệt lớn nhất so với hướng kiến trúc đa nhánh đã bị loại bỏ (xem ghi chú nguồn
gốc ở đầu tài liệu) — đơn giản hơn nhiều, nhưng vẫn đủ để kiểm chứng H0 nếu tiêu chí (a)-(e)
được thiết kế đúng.

**YOLO26 context**: YOLO26 đã có STAL (Small-Target-Aware Label Assignment) — cơ chế giúp tiny
object có positive label coverage tốt hơn. SSG là bổ sung trên nền cơ chế đó. Điều này vừa
là điểm mạnh (khởi tạo baseline B0 mạnh hơn cho tiny object), vừa là confound tiềm ẩn (có thể
ít room for improvement hơn). Ghi nhận trong paper để trung thực.

Scale khả dụng: **P2/P3/P4/P5**. P2 là YOLO26 small-object head (stride ~4) — đặc biệt phù hợp
cho bài toán tiny object (6-20px). `yolo26-p2.yaml` (YAML architecture, không có pretrained
weights) có thể được dùng cho B0 baseline.

### 6.2. Baseline B0-B6 — đặc tả đầy đủ

| # | Baseline | Vai trò | Matched-capacity? |
|---|---|---|---|
| B0 | YOLO26 gốc, không có gate/module nào chèn thêm | Baseline chính, mốc so sánh ΔmAP | — |
| B1 | YOLO26 + Attention-gate (CBAM-style), residual qua channel gate cùng pattern SSG | Kiểm tra tiêu chí (c) — "cần SSM hay cần bất kỳ context module nào" | Bắt buộc, ±5% với B3 |
| B2 | YOLO26 + Conv-gate (plain conv block, không có attention/gating nội tại) | Kiểm tra tiêu chí (c), đối chứng thứ 2 | Bắt buộc, ±5% với B3 |
| B3 | YOLO26 + SSG (Mamba-2/SSD, selective) | **Kiến trúc chính** | (tham chiếu) |
| B4 | YOLO26 + SSG ép non-selective | Kiểm tra tiêu chí (d) — selectivity ablation (A7) | Cùng tham số/FLOPs với B3 theo thiết kế (patch tại chỗ, không viết module riêng) |
| B5 (P2, stretch) | SSG đồng thời tại P3+P4+P5 | Khai thác multi-scale nếu 1 scale đơn đã chứng minh hiệu quả | — |
| B6 (P2, stretch) | YOLO11 + SSG (backbone swap) | Kiểm tra tổng quát hoá qua backbone khác | — |

B1/B2 phải verify matched-capacity ±5% params/FLOPs với B3 bằng `param_flop_check.py`
(Implementation Plan Mục 4.3) **trước khi** dùng làm bằng chứng chính — không được nới ngưỡng ±5%
để "cho qua" (`PROJECT_SPEC.md` Mục 2.1).

### 6.3. Lý do thiết kế (rationale)

- **Vì sao residual + channel gate thay vì thay thế hoàn toàn feature**: khởi tạo gate gần 0
  (`sigmoid(-4.0) ≈ 0.018`, xem `gate_utils.py`) để SSG không phá vỡ backbone đã pretrained ngay
  từ đầu training — residual path chiếm ưu thế lúc khởi tạo, gate học dần mức đóng góp phù hợp.
  Đây cũng là điều kiện để so sánh công bằng với B1/B2 (cùng pattern residual+gate, chỉ khác cơ chế
  mixing bên trong — biến số duy nhất thay đổi giữa B1/B2/B3 là *loại* module mixing).
- **Vì sao chỉ 1 scale (không phải toàn backbone)**: cô lập được câu hỏi RQ1 (scale nào phù hợp)
  mà không confound với "càng nhiều SSM càng tốt do capacity" — nếu chèn khắp backbone (như B2 của
  hướng cũ, "Mamba backbone-wide"), không thể tách gain do scale-cụ thể khỏi gain do tổng capacity
  tăng thêm ở nhiều nơi.
- **Vì sao B4 phải patch trực tiếp lên `Mamba2` gốc thay vì viết module thay thế**: nếu dùng một
  `nn.Conv1d` thay thế để mô phỏng "non-selective", số tham số/FLOPs sẽ khác B3, phá vỡ
  matched-capacity của chính phép so sánh nội bộ (d) — phải patch đúng trên cùng lớp Mamba-2
  (freeze/average-pool B(x)/C(x)/Δ(x)) để giữ nguyên kiến trúc, chỉ khác đúng 1 biến: selectivity.

---

## 7. SCAN STRATEGY (ABLATION A2) — CƠ SỞ KHOA HỌC

Ba chiến lược scan-order được ablate, vì thứ tự duyệt token 2D→1D ảnh hưởng trực tiếp đến việc
context "gần" theo không gian có thực sự "gần" theo chuỗi mà SSM xử lý hay không:

```
row_major:      flatten theo thứ tự hàng, 1 chiều duy nhất — baseline đơn giản nhất, nhưng token
                cùng cột xa nhau trong chuỗi dù gần nhau trong ảnh (nhược điểm lý thuyết rõ ràng).
bidirectional:  forward row-major + reversed row-major — giảm bất đối xứng hướng quét, chi phí
                gấp đôi (2 hướng).
cross_scan:     4 hướng kiểu VMamba (Liu et al., arXiv:2401.10166) — row-major, column-major, và
                2 chiều đảo ngược tương ứng — lý thuyết nắm bắt context 2D tốt nhất, chi phí gấp 4.
```

**Câu hỏi khoa học của A2**: liệu gain của SSG có nhạy với scan-order hay không. Nếu row_major đã
đủ tốt, đó là bằng chứng gain không đến từ việc "nắm bắt context 2D đúng hướng" mà từ cơ chế
selective nói chung — thông tin này cần thiết để diễn giải đúng kết quả A5 (không nhầm lẫn hiệu ứng
scan-order với hiệu ứng context-exploitation).

---

## 8. SELECTIVITY & MATCHED-CAPACITY — CƠ SỞ KHOA HỌC CHO TIÊU CHÍ (c), (d)

Thuật ngữ **Selectivity** (`PROJECT_SPEC.md` Mục 4 Glossary): tính chất B(x), C(x), Δ(x) phụ thuộc
input, đối lập với non-selective/S4/LTI (tham số cố định, không đổi theo input). Đây là điểm khác
biệt lý thuyết cốt lõi giữa Mamba-2 (selective) và các SSM non-selective — Mamba-2 có thể "chú ý" khác nhau vào
từng vị trí tuỳ nội dung, S4/linear-SSM thì không.

Hai phép so sánh độc lập, không thể thay thế cho nhau:
1. **SSG vs B1/B2 (Ablation A4)** — tách "có SSM nào đó" khỏi "không có module context nào". Nếu
   SSG không vượt B1/B2 matched-capacity, gain quan sát được ở B3 vs B0 chỉ là do thêm tham số/
   capacity, không phải do cơ chế SSM cụ thể.
2. **B3 vs B4 (Ablation A7)** — tách "selective (Mamba-2)" khỏi "non-selective nhưng vẫn là SSM".
   Nếu B4 giữ được phần lớn gain của B3, cơ chế SSM nói chung (không cần selectivity) đã đủ giải
   thích kết quả — làm suy yếu đáng kể claim về "selective state propagation" trong tên dự án.

Cả hai phép so sánh đều bắt buộc để H0 mệnh đề 2 (tiêu chí c, d) được coi là có bằng chứng đầy đủ.

---

## 9. DATASET PROTOCOL — CROSS-DOMAIN & HARMONIZATION

### 9.1. Tổng quan protocol thực nghiệm

Toàn bộ thực nghiệm chính (A3, A4, A7 core) chạy **in-domain** (train và test cùng dataset). Chỉ
Ablation A6 (RQ5, tổng quát hoá) thực sự train/test chéo dataset — xem 9.2.

### 9.2. Cross-domain evaluation (Ablation A6) — đơn giản hoá từ v4

Khi có dataset test thứ 2 (TBD), A6 chỉ cần chạy 2 experiment (thay vì 4 experiment A/B/C/D
trước đây — vì không có DTLD để train):

| Experiment | Train domain | Test domain | Vai trò |
|---|---|---|---|
| **A** | Bosch | Bosch | In-domain, mốc so sánh (đã có sẵn từ A3/A4, không chạy lại) |
| **B** | Bosch | Test-Dataset | Cross-domain zero-shot — câu hỏi chính của A6 |

Chỉ cần chạy B cho cả B0 và B3. A tái dùng checkpoint từ A3/A4.
Khi nào chưa có dataset test: A6 ở trạng thái `BLOCKED-ON-RESOURCE`.

### 9.3. Chống leakage (chia theo sequence/scene, không theo frame ngẫu nhiên)

Split theo `sequence_id`/`scene_id` — traffic light dataset thường có nhiều frame liên tiếp từ cùng
1 chuỗi lái xe, split ngẫu nhiên theo frame sẽ rò rỉ thông tin gần như giống hệt giữa train/test.
Sau khi split, `scripts/verify_leakage.py` (Implementation Plan Mục 6.3) phải xác nhận **không có
`sequence_id` nào xuất hiện đồng thời ở train và test** trước khi bất kỳ training job nào được phép
chạy.

---

## 10. BẢNG ABLATION ĐẦY ĐỦ (A1-A8)

| # | Ablation | Câu hỏi (RQ) | Bằng chứng cho tiêu chí | Multi-seed? |
|---|---|---|---|---|
| A1 | Scale (P2/P3/P4/P5 / P2_P3_P4_P5) | RQ1 | Chọn scale tối ưu cho các ablation sau | Pilot, 1 seed (P0.7) |
| A2 | Scan strategy (row_major/bidirectional/cross_scan) | RQ2 | Phụ trợ diễn giải A5 | n=3 (P1.1) |
| A3 | Size-stratified mAP (B0 vs B3) | RQ3 | (a), (b) | n=3 (P0.8) |
| A4 | B0 vs B1 vs B2 vs B3 (matched-capacity) | RQ3 | (c) | n=3 (P0.8) |
| **A5** | **Context Dependency (Full/Local-crop/Context-masked)** | **RQ4 — quan trọng nhất** | **(e)** | n=3 (P1.2) |
| A6 | Cross-domain (4 experiment A/B/C/D, Mục 9.2) | RQ5 | Tổng quát hoá, không gắn tiêu chí (a)-(e) trực tiếp | n=3 (P1.3) |
| A7 | B3 vs B4 (selectivity) | RQ3 | (d) | n=3 (P0.8) |
| A8 | Visualization (gate heatmap σ(g), Grad-CAM) | Bổ trợ định tính | KHÔNG thay thế A5 (xem Mục 13.3) | Không cần |

Bảng này là nguồn cho `Implementation Plan Mục 8` ("Tham chiếu bảng Ablation Mục 10 research plan
(A1–A8)") và cho toàn bộ `run_ablation.py` — mỗi ablation là 1 subcommand độc lập, biến thiên đúng
1 biến, giữ nguyên các biến đã chốt từ ablation trước (nguyên tắc "cô lập biến số").

---

## 11. CONTEXT DEPENDENCY EXPERIMENT (ABLATION A5) — THỰC NGHIỆM QUAN TRỌNG NHẤT

### 11.1. Vì sao đây là thực nghiệm quan trọng nhất

Mọi ablation khác (A1-A4, A6-A8) chỉ so sánh **kết quả cuối** giữa các kiến trúc — chúng cho biết
"kiến trúc nào tốt hơn" nhưng không trực tiếp chứng minh **cơ chế**: liệu SSG có thực sự "nhìn ra
xa" và dùng thông tin ngữ cảnh xung quanh vật thể, hay chỉ đang hoạt động như một bộ lọc cục bộ
tinh vi hơn (tương đương thêm capacity, không có gì đặc biệt về "propagation"). Ablation A5 là thực
nghiệm **duy nhất thao túng trực tiếp lượng context không gian sẵn có tại thời điểm eval** — đây là
cách kiểm chứng cơ chế mạnh hơn nhiều so với suy luận gián tiếp qua so sánh kiến trúc.

### 11.2. Ba biến thể context (đặc tả đầy đủ, khớp `context_transform.py`, Implementation Plan Mục 6.4)

```
Full:            Ảnh gốc, không đổi gì — mốc so sánh (context đầy đủ).

Local-crop:      Với mỗi bbox, cắt vùng lân cận với margin = margin_ratio (mặc định 2.0) ×
                 max(bbox_w, bbox_h) quanh tâm bbox, pad phần ngoài ảnh bằng giá trị mean-pixel
                 của ảnh — giới hạn bán kính context khả dụng, mô phỏng "không có context xa".

Context-masked:  Giữ nguyên kích thước ảnh gốc, che (gán giá trị mean-pixel) toàn bộ vùng NGOÀI
                 (bbox + safety_margin_px, mặc định 8px), giữ nguyên vùng bbox+margin — loại bỏ
                 tín hiệu context xa trong khi VẪN GIỮ kích thước/scale ảnh giống Full, tách biệt
                 hiệu ứng "thiếu context xa" khỏi hiệu ứng "ảnh nhỏ hơn/scale khác" (nhược điểm của
                 Local-crop nếu dùng đơn độc).
```

**Ràng buộc bắt buộc**: cả 3 biến thể phải dùng **cùng 1 giá trị fill** (mean-pixel per-image, không
phải hằng số cố định như 0 hoặc 127) — nếu Local-crop và Context-masked dùng giá trị fill khác
nhau, kết quả A5 sẽ nhiễu bởi confound giữa "thiếu context" và "giá trị pixel lạ", không thể kết
luận đúng theo tiêu chí (e).

### 11.3. Logic suy luận

Nếu SSG thực sự khai thác context: `ΔmAP(SSG−B0)` trên **Full** phải **lớn hơn đáng kể**
`ΔmAP(SSG−B0)` trên **Context-masked** (margin ≥1.0 mAP50, tiêu chí (e)) — vì khi context xa bị che,
SSG không còn gì để "lan truyền" thêm so với B0 (vốn cũng chỉ thấy vùng gần). Nếu 2 con số này gần
bằng nhau, bằng chứng cho thấy SSG **không** thực sự khai thác context xa — dù kết quả A3/A4 có thể
vẫn dương tính (gain đến từ nguồn khác, ví dụ regularization hoặc capacity cục bộ tinh vi hơn).

**Nguyên tắc bắt buộc**: gate heatmap σ(g) (Ablation A8, Mục 13.3) **không được dùng thay thế** kết
luận này — heatmap chỉ cho biết "gate mở mạnh ở đâu", không chứng minh được thông tin đó có thực sự
đến từ context xa hay không.

---

## 12. METRIC ĐÁNH GIÁ ĐẦY ĐỦ

**A. Accuracy**
- Precision, Recall, mAP50, mAP50:95
- mAP theo size bucket (Tiny/Small/Medium/Large, Mục 5.2) — bằng chứng chính H0
- mAP theo condition (day/night/... nếu dataset có metadata thật, không bịa) — bằng chứng phụ H0
- mAP theo occlusion status (nếu dataset có nhãn occlusion — nếu không, ghi `BLOCKED-ON-RESOURCE`)
- Per-class mAP (nếu có nhãn state màu đèn)

**B. Efficiency (đo thật bằng profiler, không "expected")**
- Params (M), GFLOPs — so với mọi baseline B0-B6, matched khi có thể (B1/B2 bắt buộc matched với B3)
- FPS, latency (có/không NMS) trên phần cứng huấn luyện
- Peak GPU memory (train/infer), activation memory
- Latency ước tính/đo trên edge (chỉ nếu có thiết bị — nếu không, ghi rõ là chưa đo, không suy đoán)

**C. Statistical rigor**
- Mean±std qua n=3 seed cho mọi con số dùng làm bằng chứng chính (A3, A4, A7 bắt buộc; A2, A5, A6
  cũng dùng n=3 vì đều liên quan tiêu chí/RQ chính)
- 95% CI (t-distribution, không phải normal, vì n=3 nhỏ) cho mọi Δ dùng làm bằng chứng
- **Kiểm định ý nghĩa thống kê bắt buộc bổ sung**: paired t-test và Wilcoxon signed-rank test giữa
  B0 và B3 (và B3 vs B1/B2 cho tiêu chí c, B3 vs B4 cho tiêu chí d) trên cùng seed, cùng với Cohen's
  d. Với n=3, `p_value` chỉ mang tính tham khảo — **Cohen's d và 95% CI là bằng chứng chính**, không
  dùng riêng `p_value` để kết luận "có/không có ý nghĩa" (chi tiết kỹ thuật ở
  `TinyLight_Mamba_Implementation_Plan.md` Mục 20).
- Effect size tối thiểu đã pre-registered ở Mục 3 — không đổi sau khi thấy kết quả.

**D. Qualitative (Ablation A8 — bổ trợ, xem Mục 13)**
- Heatmap σ(g) (context-reliance gate) theo channel/điều kiện ánh sáng
- So sánh detection box qua các baseline, tập trung case night/occluded

**E. Calibration (điểm cộng)**
- Reliability diagram, Expected Calibration Error (ECE, 15 bins mặc định) cho confidence score —
  quan trọng vì đây là bài toán an toàn (autonomous driving).

---

## 13. BẰNG CHỨNG ĐỊNH TÍNH & VISUALIZATION (ABLATION A8)

Ablation A8 cung cấp bằng chứng **bổ trợ, không phải bằng chứng chính** cho bất kỳ tiêu chí (a)-(e)
nào — vai trò của nó là giúp diễn giải trực quan kết quả từ A1-A7, không phải thay thế chúng.

- **Gate heatmap σ(g)**: trực quan hoá mức độ "mở" của channel gate theo vùng ảnh/điều kiện ánh
  sáng.
- **Gate statistics**: histogram/mean/variance/entropy của σ(g), so sánh batch nhiều object Tiny vs
  chỉ Large.
- **Feature embedding (t-SNE/UMAP/PCA)**: trực quan hoá feature trước/sau SSG.
- **Grad-CAM / occlusion sensitivity**: so sánh B0 vs B3 trên case khó (đêm/ngược sáng).

### 13.3. Nguyên tắc pre-registered — KHÔNG được vi phạm

**Gate heatmap σ(g) và mọi bằng chứng định tính ở Mục này chỉ là bằng chứng bổ trợ — KHÔNG được
dùng thay thế Ablation A5 (Mục 11) làm bằng chứng chính cho việc "SSM khai thác context"**. Đây là
nguyên tắc pre-registered, không thương lượng, được `TinyLight_Mamba_Implementation_Plan.md`
Mục 11.1 và `PROJECT_SPEC.md` Mục 2.3 nhắc lại. Lý do: heatmap cho biết gate mở mạnh ở đâu, nhưng
không chứng minh được thông tin dùng để mở gate đó có thực sự bắt nguồn từ context ở xa hay không —
chỉ Ablation A5 (thao túng trực tiếp context khả dụng) mới trả lời được câu hỏi nhân quả này.

---

## 14. CHECKLIST TRƯỚC KHI VIẾT PAPER/NỘP

- [ ] Mọi con số dùng làm bằng chứng chính (A3, A4, A7, A2, A5, A6) đã có multi-seed (n≥3) + CI +
      paired t-test/Wilcoxon + Cohen's d, không còn placeholder
- [ ] Bảng Params/GFLOPs/Latency/Memory đo thật cho mọi baseline B0-B4 (B5/B6 nếu đã chạy), không
      có chữ "expected"
- [ ] B1, B2 đã verify matched-capacity ±5% với B3, ghi trong `param_flop_report.json`, trước khi
      dùng làm bằng chứng cho tiêu chí (c)
- [ ] Ablation A5 (Context Dependency) đã chạy đủ 3 context × n=3 seed cho cả B0 và B3, kết luận rõ
      ràng theo tiêu chí (e)
- [ ] Ablation A2 (scan strategy) đã chạy, có kết luận rõ scan-order nào tốt nhất và tại sao, dùng
      để diễn giải đúng A5 (không nhầm hiệu ứng scan-order với hiệu ứng context-exploitation)
- [ ] H0 được đánh giá theo đúng ngưỡng tiêu chí (a)-(e) đã pre-registered ở Mục 3 (không đổi ngưỡng
      sau khi thấy số liệu)
- [ ] Related Work có câu positioning rõ ràng so với CCGM (MV-YOLO) — Mục 4, kèm chuẩn bị rebuttal
      cho câu hỏi "vì sao không so sánh trực tiếp CCGM"
- [ ] Limitation section trung thực nếu có kết quả không support H0 ở mệnh đề nào
- [ ] Annotation harmonization giữa Bosch và dataset test (khi có) được document rõ trong `docs/annotation_mismatch_report.md`
- [ ] Mọi con số có provenance đầy đủ (git commit, config hash, version thư viện —
      `metrics.json["provenance"]`)
- [ ] `CHANGELOG_RESEARCH.md` phản ánh đầy đủ mọi thay đổi so với bản pre-registered (Mục 3, Mục
      5.2) — nếu không có thay đổi, file vẫn ghi rõ "no changes"
- [ ] Code + checkpoint sẵn sàng release

---

## 15. RỦI RO & GIẢI PHÁP

| Rủi ro | Mức độ | Giải pháp |
|---|---|---|---|
| Kết quả không support H0 (bất kỳ mệnh đề nào) | Rủi ro khoa học cố hữu, không phải compute | Chuẩn bị narrative cho cả kịch bản positive/negative — cả hai đều publishable nếu rigor đầy đủ (tinh thần MambaOut, xem `PROJECT_SPEC.md` Mục 2.4) |
| Chỉ có 1 dataset (Bosch) — thiếu cross-domain | Trung bình (ảnh hưởng scope, không phải validity core) | Toàn bộ P0-P1 chạy in-domain trên Bosch; A6 ở trạng thái BLOCKED-ON-RESOURCE tới khi có dataset test thứ 2. Tiêu chí (a) dùng "≥2 split của Bosch" để có bằng chứng nội bộ |
| `mamba-ssm`/`causal-conv1d` build lỗi (thiếu `--no-build-isolation`) | Trung bình, dễ debug nếu biết trước | Cài đúng thứ tự Implementation Plan Mục 2.2, đây là lỗi phổ biến nhất khi tích hợp Mamba |
| B1/B2 không đạt matched-capacity ±5% sau nhiều vòng tune | Trung bình | KHÔNG nới ngưỡng — báo cáo số liệu thật, để người phụ trách quyết định (`PROJECT_SPEC.md` Mục 2.1) |
| NaN loss khi train B3/B4 (SSM nhạy với precision thấp) | Trung bình | Giữ tham số SSM ở fp32 nếu dùng AMP; abort tự động sau 3 step NaN liên tiếp, dump debug info (Implementation Plan Mục 17.5) |
| Không có dataset test thứ 2 cho A6 | Trung bình (chỉ ảnh hưởng RQ5) | A6 ở trạng thái BLOCKED-ON-RESOURCE. Mọi RQ khác (RQ1-RQ4) không bị ảnh hưởng |
| Thiếu thiết bị đo latency edge thật | Thấp — không phải trọng tâm của thiết kế này | Ghi rõ là chưa đo nếu không có thiết bị, không suy đoán số liệu |
| Đề xuất mở rộng (Robustness, Fine-grained bucket, d_state/expand, Gate Placement — Nhóm B) bị trì hoãn do chờ duyệt | Thấp cho core H0 | Không dùng việc chờ duyệt Nhóm B để chặn tiến độ core P0-P1 (xem `CHANGELOG_RESEARCH.md`) |

---

## 16. THỨ TỰ ƯU TIÊN THI CÔNG (P0/P1/P2)

Chi tiết đầy đủ, có checklist tick từng mục và điều kiện Done-When, đã có ở `CONTEXT.md` Mục 2.1 và
`TinyLight_Mamba_Implementation_Plan.md` Mục 13 — tài liệu này **không lặp lại** danh sách chi
tiết đó để tránh 2 nguồn có thể lệch nhau theo thời gian. Thứ tự ưu tiên khoa học tổng quát (lý do
đằng sau trình tự đó):

1. **A1 (scale) pilot trước** — cần biết scale tối ưu trước khi chạy multi-seed cho các ablation
   khác (A2, A5, A6 đều "cố định scale đã chọn từ A1").
2. **B0-B4 core (A3, A4, A7) với n=3 seed** — đây là bằng chứng trực tiếp cho H0 mệnh đề 1 và 2
   (tiêu chí a, b, c, d) — ưu tiên cao nhất vì là "xương sống" của toàn bộ claim.
3. **Rigor bổ sung cho reviewer A*** (statistical significance test, error analysis, failure case
   gallery, complexity analysis — Nhóm A, an toàn) — làm ngay sau khi có ≥3 seed từ bước 2, không
   chờ đến cuối dự án.
4. **A2 (scan strategy), A5 (Context Dependency — RQ4, ưu tiên cao nhất trong P1), A6 (cross-domain)**
   — đây là các ablation P1 "rất quan trọng", đặc biệt A5 vì nó là bằng chứng duy nhất cho tiêu chí
   (e). `PROJECT_SPEC.md` Mục 2.2 quy định rõ: ưu tiên hoàn thành A5/A6 đầy đủ multi-seed **trước
   khi** động vào B5/B6 (stretch), kể cả khi B5/B6 "dễ code hơn, cho kết quả nhanh hơn để demo".
5. **Stretch (P2)**: B5 (multi-scale SSG), B6 (YOLO11+SSG), dataset thứ 3, Robustness Benchmark,
   Sensitivity d_state/expand, Gate Placement, edge deployment — các mục Nhóm B trong nhóm này cần
   duyệt qua `CHANGELOG_RESEARCH.md` trước khi code (xem `EVAL_REVIEW_INTEGRATION.md` Mục 2).

---

## 17. KẾT LUẬN

TinyLight-Mamba, ở phiên bản đơn giản hoá này, đánh đổi độ phủ kiến trúc/literature của hướng đi
đa nhánh ban đầu để lấy một protocol thực nghiệm **khả thi cho một người thực thi độc lập, với rigor
đầy đủ cho venue A*/IEEE TITS**: một module duy nhất (SSG, Mamba-2 engine), 1 dataset core (Bosch,
với dataset test TBD cho cross-domain), 8 ablation cô lập đúng biến số (đặc biệt Ablation A5 —
Context Dependency Experiment — là đóng góp phương pháp luận sắc nét nhất, trực tiếp kiểm chứng
cơ chế thay vì chỉ so sánh kiến trúc), và một bộ tiêu chí pre-registered (a)-(e) không đổi sau
khi thấy số liệu. Điểm quyết định thành công không nằm ở độ phức tạp kiến
trúc, mà ở việc **giữ đúng kỷ luật khoa học đã đặt ra** — đặc biệt là không bỏ qua matched-capacity
baseline (B1/B2), không nhầm lẫn bằng chứng định tính (A8) với bằng chứng chính (A5), và không để
các đề xuất mở rộng chưa duyệt (Nhóm B) làm trễ tiến độ core.
