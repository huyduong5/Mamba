# RESEARCH REVIEW & RESTRUCTURE — TinyLight-Mamba v4
### Chuyên gia nghiên cứu CV — Audit toàn bộ kế hoạch, phát hiện vấn đề, đề xuất sửa chữa
### Ngày: 2026-08-09

---

## 0. TÓM TẮT EXECUTIVE

Qua nghiên cứu toàn bộ 7 file .md, so sánh với thực tế GitHub/ArXiv/Ultralytics docs hiện tại  
(2026-08), tôi phát hiện **8 vấn đề nghiêm trọng** cần sửa. Trong đó:

- **3 vấn đề BLOCKER** (nếu không sửa, dự án không thể triển khai được)
- **3 vấn đề MAJOR** (ảnh hưởng nghiêm trọng đến tính khả thi/khoa học của dự án)
- **2 vấn đề MINOR** (cải thiện chất lượng, không chặn tiến độ)

---

## 1. BLOCKER #1: Dataset — Bosch là DUY NHẤT, không có DTLD

### Hiện trạng
Người dùng đã xác nhận rõ ràng: **chỉ có 1 bộ dataset là Bosch BSTLD**. DTLD chưa có  
và có thể không bao giờ có (đăng ký Uni Ulm có thể chậm/từ chối). Một bộ dataset khác  
sẽ được dùng cho test (người dùng sẽ upload sau).

Toàn bộ 7 file .md hiện tại đều tham chiếu "Bosch + DTLD" là 2 dataset core — A6  
cross-domain evaluation phụ thuộc nặng vào việc có cả 2 dataset.

### Giải pháp
1. **Dataset chính train/eval: Bosch BSTLD** — toàn bộ P0 train/in-domain eval trên Bosch.
2. **Cross-domain evaluation (A6)**: khi có dataset thứ 2, coi nó là **test-only**  
   (zero-shot từ Bosch → dataset mới), không cần train trên dataset mới.  
   → Đơn giản hoá: A6 không còn là "4 experiment A/B/C/D", mà chỉ còn là  
   "Bosch → Test-Dataset" (1 experiment). Khi nào chưa có dataset test, A6 ở  
   trạng thái `BLOCKED-ON-RESOURCE`.
3. **DTLD** nếu có sau này: dùng làm dataset thứ 3 (P2.3 stretch), không làm  
   điều kiện cho P0/P1.
4. **Tiêu chí (a) "nhất quán cả Bosch & DTLD"**: sửa thành "nhất quán trên  
   ≥2 split của Bosch" (ví dụ train-split-A/test-split-A và train-split-B/test-split-B)  
   cho đến khi có dataset thứ 2.

---

## 2. BLOCKER #2: YOLO26 có P2 scale cho small-object — kế hoạch thiếu

### Hiện trạng
- Implementation Plan chỉ xét scale P3/P4/P5 cho SSG chèn vào.
- Nhưng YOLO26 có `yolo26-p2.yaml` — **P2 detection head thiết kế riêng cho  
  small-object detection**. P2 có stride ~4, feature map kích thước 160×160 ở input  
  640, phù hợp cho tiny object (6-20px).
- STAL (Small-Target-Aware Label Assignment) đã có sẵn trong YOLO26 — đây là  
  cơ chế giúp tiny object được assign positive label tốt hơn.

### Hệ quả
- Nếu chỉ ablate SSG ở P3/P4/P5 mà bỏ qua P2, có thể bỏ lỡ scale tối ưu nhất  
  cho tiny object.
- STAL có thể là confound: nếu YOLO26 đã cải thiện tiny object detection qua  
  label assignment, SSG có thể ít room for improvement hơn. Đây là điều cần  
  ghi nhận trong analysis.

### Giải pháp
1. **Thêm P2 vào danh sách scale cho A1 (scale ablation)**: P2/P3/P4/P5  
   (4 scale, trước đây là 3).
2. **Ghi nhận STAL như một yếu tố context** trong Research Plan: YOLO26 đã  
   có cơ chế cải thiện tiny-object detection, SSG là bổ sung *trên nền đó*.
3. **Cân nhắc**: dùng `yolo26n-p2.yaml` (YAML architecture, không có pretrained  
   weights) cho B0 baseline — tận dụng P2 head cho tiny object.

---

## 3. BLOCKER #3: Mamba đã có Mamba-2 (SSD, nhanh hơn 2-8x) và Mamba-3 — kế hoạch dùng Mamba-1 cũ

### Hiện trạng
- Implementation Plan dùng `from mamba_ssm import Mamba` — đây là Mamba-1 (S6).
- Tính đến 2026-08, `mamba-ssm` đã có:
  - **Mamba-2** (`mamba_ssm.Mamba2`, `d_state=64/128`, SSD algorithm, 2-8x  
    nhanh hơn). Paper: Dao & Gu, ICML 2024.
  - **Mamba-3** (`mamba_ssm.Mamba3`, `d_state=128`, MIMO mode, headdim,  
    chunk_size). Paper: Lahoti et al., arXiv 2603.15569.
- Dùng Mamba-1 ở 2026 sẽ bị reviewer hỏi "tại sao không dùng Mamba-2/3?"

### Hệ quả
- Paper có thể bị coi là lạc hậu về mặt kỹ thuật nếu chỉ dùng Mamba-1.
- Mamba-2 nhanh hơn, phù hợp hơn cho deployment-oriented task.

### Giải pháp
1. **Dùng Mamba-2 làm mặc định cho SSG** (thay vì Mamba-1). API gần giống:
   ```python
   from mamba_ssm import Mamba2
   model = Mamba2(d_model=dim, d_state=64, d_conv=4, expand=2)
   ```
2. **Thêm A11 (stretch/P2)**: Ablation Mamba-1 vs Mamba-2 vs Mamba-3 để  
   so sánh tác động của phiên bản SSM.
3. **Update tài liệu**: mọi chỗ ghi "S6" → "Mamba-2 (SSD)" hoặc ghi rõ  
   "dùng Mamba-2 làm engine mặc định, Mamba-1 để so sánh ablation".
4. **Lưu ý**: `Mamba2` không có `force_non_selective` như Mamba-1 — cần  
   thiết kế lại B4 (non-selective) cho Mamba-2 nếu dùng.

---

## 4. MAJOR #1: Naming inconsistency — "TinyLight_Mamba_Implementation_Plan.md" vs file thực tế

### Hiện trạng
- Nhiều file tham chiếu đến `TinyLight_Mamba_Implementation_Plan.md` nhưng  
  file thực tế là `TinyLight_Mamba_Implementation_Plan_v3.md`.
- CONTEXT.md header nói "Tương thích với Implementation Plan.md" nhưng  
  không có file nào tên đó.

### Giải pháp
- Đổi tên file thành `TinyLight_Mamba_Implementation_Plan.md` (bỏ `_v3` suffix),  
  hoặc sửa tất cả references. Tôi đề xuất **đổi tên file** thành không có suffix  
  vì đây là phiên bản chính thức duy nhất.

---

## 5. MAJOR #2: Kế hoạch "matched-capacity non-selective patch" quá mơ hồ

### Hiện trạng
- Implementation Plan Mục 3.1 có hàm `_apply_non_selective_patch` với  
  `raise NotImplementedError`.
- Đây là **phần khó nhất về mặt kỹ thuật** của dự án, nhưng chưa có spec cụ thể.
- Nếu dùng Mamba-2 (thay vì Mamba-1), cơ chế non-selective còn khác nữa.

### Giải pháp
- Viết spec cụ thể hơn cho non-selective patch (xem Mục 4.3 IP).
- Với Mamba-2: có thể dùng flag `deterministic=True` hoặc freeze B/C/Δ projection  
  weights + average-pool input trước khi đưa vào projection.
- Nếu quá phức tạp, cân nhắc phương án: B4 có thể là 1 module hoàn toàn riêng  
  (non-selective SSM, cùng param count) thay vì patch — nhưng phải verify kỹ  
  param count vẫn matched.

---

## 6. MAJOR #3: Thiếu consideration về image resolution ảnh hưởng đến tiny object

### Hiện trạng
- Config base.yaml dùng `image_size: 640`. Nhưng với object 6-20px, resize  
  về 640 có thể làm object càng nhỏ hơn hoặc biến mất.
- Bosch BSTLD ảnh gốc là 1280×720 — nếu resize về 640×640, tiny object  
  (6px) chỉ còn ~3px, gần như không detect được.
- Size bucket định nghĩa trên "ảnh gốc" (Mục 5.2 Research Plan), nhưng  
  model train trên ảnh đã resize → mismatch.

### Giải pháp
1. **Train ở resolution cao hơn**: `image_size: 1280` hoặc ít nhất giữ tỉ lệ gốc  
   (rectangular training của Ultralytics, `rect=True`).
2. **Hoặc** định nghĩa size bucket trên ảnh đã resize, không phải ảnh gốc — nếu  
   thay đổi, phải ghi vào CHANGELOG_RESEARCH.md.
3. **Khuyến nghị**: giữ input 1280 (hoặc ít nhất 960) cho mọi experiment — vì  
   đây là bài toán tiny object, resolution là yếu tố quyết định.

---

## 7. MINOR #1: Không có spec cho việc handle class imbalance

### Hiện trạng
- Traffic light thường là minority class trong ảnh autonomous driving.
- Không có đề cập đến class weights, focal loss, hay sampling strategy.

### Giải pháp
- YOLO26 đã có built-in mechanisms (STAL, Progressive Loss). Ghi nhận  
  rằng ta dùng default training recipe của YOLO26, không thêm custom  
  class-balancing trừ khi kết quả B0 cho thấy cần thiết.

---

## 8. MINOR #2: `codebase.md` quá sơ sài, CONTEXT.md chưa có ngày cập nhật thực tế

### Hiện trạng
- `codebase.md` chỉ có 1 dòng link GitHub.
- CONTEXT.md Mục 2 có `[AGENT: điền ngày giờ thực tế...]` chưa được điền.

### Giải pháp
- Điền ngày thực tế vào CONTEXT.md.
- Mở rộng `codebase.md` thành danh sách các codebase tham chiếu đầy đủ.

---

## 9. TỔNG HỢP THAY ĐỔI CẦN ÁP DỤNG

### A. Thay đổi cấu trúc (affects all files)

| # | Thay đổi | File bị ảnh hưởng |
|---|---|---|
| 1 | Dataset core = Bosch (train/eval P0) + Test-Dataset (TBD, chỉ dùng cho A6) | Tất cả |
| 2 | Bỏ DTLD khỏi danh sách core dataset. DTLD → P2.3 nếu có. | CONTEXT, Research Plan, IP, PROJECT_SPEC |
| 3 | Scale A1: P2/P3/P4/P5 (4 scale, thêm P2 cho tiny object) | IP, Research Plan, CONTEXT |
| 4 | Mamba-2 làm engine mặc định; Mamba-1 là ablation A11 (P2) | IP, Research Plan |
| 5 | Sửa tiêu chí (a): "≥2 split của Bosch" thay vì "cả Bosch & DTLD" | Research Plan, CONTEXT |
| 6 | image_size tối thiểu 960, khuyến nghị 1280 | IP, CONTEXT |
| 7 | Đổi tên IP file: `_v3` → bỏ suffix | File rename |
| 8 | Cập nhật tất cả cross-references | Tất cả |

### B. Thứ tự sửa file

1. `CONTEXT.md` — cập nhật dataset, scale, model version, ngày tháng
2. `ContextMamba_Research_Plan_Final.md` — sửa dataset core, tiêu chí (a), thêm P2, Mamba-2
3. `TinyLight_Mamba_Implementation_Plan_v3.md` → `TinyLight_Mamba_Implementation_Plan.md` — sửa toàn bộ
4. `PROJECT_SPEC.md` — cập nhật glossary, non-goals
5. `EVAL_REVIEW_INTEGRATION.md` — cập nhật reflect changes
6. `CHANGELOG_RESEARCH.md` — ghi lại toàn bộ thay đổi
7. `codebase.md` — mở rộng

---

## 10. KẾT LUẬN

Bộ tài liệu hiện tại RẤT TỐT về mặt rigor khoa học — pre-registration,  
multi-seed, matched-capacity, context dependency experiment đều là những  
thiết kế xuất sắc. Tuy nhiên, nó được viết dựa trên giả định sai về  
tài nguyên thực tế (có cả Bosch + DTLD) và chưa cập nhật với  
state-of-the-art (YOLO26 P2 scale, Mamba-2/3).

Sau khi áp dụng các thay đổi trên, dự án sẽ:
1. **Khả thi** với chỉ 1 dataset (Bosch)
2. **Hiện đại** (Mamba-2, YOLO26 P2)
3. **Nhất quán** (không còn broken references)
4. **Sẵn sàng cho P0.1** (bắt đầu code)

**Khuyến nghị**: trước khi bắt đầu code P0.1, approve các thay đổi trên,  
đặc biệt là việc dùng Mamba-2 làm engine và bỏ DTLD khỏi core.
