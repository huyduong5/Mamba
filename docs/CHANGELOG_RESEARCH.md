# Research Changelog

> File này được yêu cầu tạo từ Phase P0.1 (`PROJECT_SPEC.md` Mục 5), dùng để ghi mọi thay đổi
> so với Research Contract đã khoá.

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
