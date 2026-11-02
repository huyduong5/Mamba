# EVAL_REVIEW_INTEGRATION.md — TinyLight-Mamba
### Đối chiếu `Cải thiện Mamba.md` (review ChatGPT) + `ContextMamba_Research_Plan_Final.md` với bộ tài liệu đã chốt
### Viết bởi: rà soát kỹ thuật độc lập — mục tiêu: cho AI Agent một hướng dẫn tích hợp KHÔNG vi phạm Research Contract
### Ngày rà soát: 2026-07-24
### Cập nhật v4 (2026-08-09): Đã có research audit toàn diện, các thay đổi lớn được ghi trong `RESEARCH_REVIEW_v4.md` và `CHANGELOG_RESEARCH.md`.

---

## 0. KẾT LUẬN NHANH

1. **`Cải thiện Mamba.md` không match với bộ tài liệu đã chốt.** Không phải vì nội dung sai — phần lớn đề xuất trong đó *hợp lý về mặt khoa học* — mà vì nó:
   - Tự đặt priority (P0/P1/P2) **độc lập, không tham chiếu** thứ tự ưu tiên đã pre-registered ở `Research Plan` Mục 16 và `PROJECT_SPEC.md` Mục 7.
   - Đề xuất thay đổi trực tiếp vào **Research Contract đã khoá** (`PROJECT_SPEC.md` Mục 5) mà không qua quy trình `CHANGELOG_RESEARCH.md` — cụ thể là định nghĩa size bucket và danh sách ablation A1-A7.
   - Không phân biệt "bổ sung an toàn" (mở rộng cái đã có) với "thay đổi phạm vi" (cần xin duyệt) — hai loại này agent phải xử lý khác nhau (xem `PROJECT_SPEC.md` Mục 2.1, 2.2, 8).
   - **AI Agent không được áp dụng checklist đó nguyên văn.** Phải lọc qua bộ phân loại ở Mục 2 tài liệu này trước.

2. **`ContextMamba_Research_Plan_Final.md` cơ bản khớp với `CONTEXT.md`/`PROJECT_SPEC.md`** — khoảng hở "Error analysis thiếu vị trí trong Phase" nêu ở bản nháp trước của tài liệu này **đã được giải quyết** khi `CONTEXT.md`/`Implementation Plan` được nâng lên v3 (xem Mục 1 bên dưới, đã cập nhật trạng thái "ĐÃ VÁ").

3. **[CHƯA VÁ — phát hiện ở rà soát 2026-07-24, cần hành động ngay]** Bảng phân loại Nhóm A/B/C/D ở Mục 2 bên dưới **chưa từng được đối chiếu lại với những gì `CONTEXT.md`/Implementation Plan v3 đã thực sự ghi vào checklist**. Kết quả: 4 dòng phân loại **Nhóm B** (Robustness §2.5, Fine-grained bucket §3.3, d_state/expand §4.1-4.2, Gate Placement §4.4) — vốn yêu cầu dừng lại ghi `CHANGELOG_RESEARCH.md` và chờ duyệt trước khi code — **đã bị v3 đưa thẳng vào checklist chính thức** dưới dạng P0.13 (bắt buộc, thậm chí chặn cả việc coi P0 hoàn thành), P1.8, P1.13, P2.6, không có bất kỳ cờ "chờ duyệt" nào. Đây là vi phạm trực tiếp `PROJECT_SPEC.md` Mục 8. Đã sửa: `CONTEXT.md` (checklist + Mục 2.2 + Mục 9), Implementation Plan (Mục 24, 25.3, 26), và tạo `CHANGELOG_RESEARCH.md` với entry hồi tố "Proposed, not yet approved" cho cả 4 mục. **Không dùng bảng phân loại ở Mục 2 dưới đây như thể nó đã được đồng bộ với checklist thực tế — luôn kiểm tra chéo với `CONTEXT.md`/Implementation Plan hiện hành trước khi tin tưởng bảng này.**

---

## 1. [ĐÃ VÁ Ở v3 — KHÔNG CÒN HÀNH ĐỘNG CẦN LÀM] MISMATCH: `Research Plan` Mục 16 vs `CONTEXT.md` Mục 2.1

> **Cập nhật 2026-07-24**: mục này ban đầu (bản review trước khi có Implementation Plan v3) phát hiện Error Analysis không có vị trí trong checklist Phase. Khi `CONTEXT.md`/`Implementation Plan` được nâng lên v3 (tích hợp `Cải thiện Mamba.md`), Error Analysis đã được xếp vào **P0.10** (không phải P1) — xem `CONTEXT.md` Mục 2.1 và `Implementation Plan` Mục 13, 21. Đây là vị trí cuối cùng, chính thức. **Không được thêm `P1.6 — Error analysis` như patch đề xuất ban đầu bên dưới** — làm vậy sẽ (a) tạo task trùng lặp với P0.10 đã có, và (b) đụng số thứ tự `P1.6`, vốn đã được `CONTEXT.md` v3 dùng cho **Calibration** (xem `Implementation Plan` Mục 25.1). Giữ lại nội dung gốc bên dưới chỉ để tham khảo lịch sử, **không thực thi**.

| Nguồn | Nội dung |
|---|---|
| `Research Plan` Mục 16, Priority P1, item 12 | "Error analysis." — liệt kê là nghĩa vụ P1, cùng cấp với A2, A5, A6 (ở bản research plan gốc, trước khi có review evaluation) |
| `CONTEXT.md` v3 Mục 2.1, Phase P0 | **P0.10 — Error Analysis** (đã có, xem `Implementation Plan` Mục 21) — không còn nằm ở P1 |
| `CONTEXT.md` v3 Mục 2.1, Phase P1 | P1.6 hiện đã dùng cho **Calibration**, không phải Error analysis |

~~**Patch cần áp dụng vào `CONTEXT.md` Mục 2.1** (thêm vào cuối khối Phase P1):~~ *(không áp dụng — đã lỗi thời, xem ghi chú "ĐÃ VÁ" ở trên)*

```
[ ] P1.6 — Error analysis (FP/FN theo taxonomy cố định — xem Mục 3.2 tài liệu này để lấy taxonomy chuẩn)
```

---

## 2. PHÂN LOẠI TỪNG ĐỀ XUẤT CỦA `Cải thiện Mamba.md`

Nguyên tắc phân loại (áp dụng đúng `PROJECT_SPEC.md` Mục 7 — thứ tự ưu tiên khi mơ hồ):

- **Nhóm A — An toàn, bổ sung ngay**: mở rộng một mục *đã có* trong Research Plan (không đổi ngưỡng, không đổi định nghĩa, không thêm biến thí nghiệm mới ngoài A1-A8). Agent được code luôn, không cần xin duyệt.
- **Nhóm B — Cần xin duyệt trước (`CHANGELOG_RESEARCH.md` → "Proposed, not yet approved")**: đụng vào Research Contract đã khoá (`PROJECT_SPEC.md` Mục 5) — đổi định nghĩa size bucket, hoặc thêm ablation/biến số mới ngoài A1-A7 (A8 bổ trợ). Agent **không được tự ý code và chạy như một phần core pipeline** (`PROJECT_SPEC.md` Mục 8).
- **Nhóm C — Đúng hướng nhưng bị gắn sai priority**: nội dung hợp lệ, nhưng review gắn "P0" sai chỗ — theo Research Contract, P0 hiện tại **đã cố định** là B0-B4 + A1 + A3 + A4 + A7 (`Research Plan` Mục 16). Không được chèn thêm việc mới vào P0 và làm trễ baseline.
- **Nhóm D — Ngoài phạm vi / cần feasibility check trước khi hứa**: phụ thuộc dữ liệu/metadata mà Bosch/DTLD có thể không có, hoặc đã trùng với stretch có sẵn.

### 2.1. Bảng phân loại chi tiết

| # trong review | Đề xuất | Priority review gán | Phân loại đúng | Lý do / hành động |
|---|---|---|---|---|
| 2.1 | Statistical significance test (paired t-test, Wilcoxon, p-value, Cohen's d) | P0 | **Nhóm A**, nhưng đặt vào **P1 sớm** (ngay sau khi có ≥3 seed B0-B4, tức sau P0.8) | Đây là mở rộng của `Research Plan` Mục 12.D (đã có mean±std+CI) — KHÔNG đổi ngưỡng (a)-(e), chỉ thêm phép kiểm định đi kèm. Không vi phạm Research Contract. Nhưng cần dữ liệu multi-seed đã có (P0.8) mới tính được → không thể là P0 tuyệt đối, phải xếp ngay sau P0.8, trước P1.1. **[Ghi chú đối chiếu 2026-07-24]**: v3 xếp mục này là **P0.9** (trong Phase P0, không phải P1) — khác nhãn Phase so với đề xuất ở đây, nhưng thứ tự thực thi thực tế giống hệt (ngay sau P0.8, trước P1.1) nên đây chỉ là khác biệt về nhãn Phase, KHÔNG phải xung đột cần sửa — không giống 4 dòng Nhóm B khác ở bảng này. |
| 2.2 | Error Analysis (FP/FN taxonomy) | P0 | **Nhóm A** — **đã tích hợp là P0.10** ở v3 (không còn ở Mục 1 dạng "chờ vá") | Dùng taxonomy ở Mục 3.2 tài liệu này. Vị trí chính thức, cuối cùng là **P0.10** (`Implementation Plan` Mục 21) — review gán "P0" là đúng, bản nháp trước của tài liệu này từng đề xuất chuyển xuống P1 nhưng đề xuất đó **không được áp dụng**; giữ nguyên P0 vì đây là điều kiện cần trước khi coi B0-B3 đủ rigor (`CONTEXT.md` Mục 0.6). |
| 2.3 | Failure Case Gallery | P0 | **Nhóm A** — **đã tích hợp là P0.11** ở v3, đi kèm ngay sau Error Analysis (P0.10) vì dùng chung dữ liệu phân loại FP/FN | Không đổi ngưỡng/tiêu chí, chỉ là artefact trực quan hoá của 2.2. Không cần changelog. Vị trí chính thức: `Implementation Plan` Mục 22, `CONTEXT.md` P0.11. |
| 2.4 | Complexity Analysis (Big-O Conv/Attention/SSM) | P0 | **Nhóm A**, thuộc phần **viết Method** (Research Plan Mục 6.3), không phải thực nghiệm mới | Đây là lập luận lý thuyết, không tốn compute, không cần chạy job. Có thể thêm ngay vào Mục 6.3 của Research Plan như một đoạn giải thích — không ảnh hưởng lộ trình P0-P2. |
| 2.5 | Robustness Benchmark (noise/blur/JPEG/rain/fog) | P0 | **Nhóm B** — cần xin duyệt | Đây là **trục thực nghiệm hoàn toàn mới**, không nằm trong A1-A8 đã pre-registered (`PROJECT_SPEC.md` Mục 5 item 4 khoá danh sách ablation). Phải ghi đề xuất "Proposed, not yet approved" trong `CHANGELOG_RESEARCH.md` trước, đề xuất xếp là **A9, ưu tiên P2 (stretch)** — không phải P0, vì tốn thêm compute đáng kể và không phục vụ trực tiếp RQ1-RQ5 (`PROJECT_SPEC.md` Mục 3). |
| 3.1 | Environment-wise Evaluation (Day/Night/Rain/...) | P1 | **Nhóm D** — feasibility check trước | Chỉ làm được nếu Bosch/DTLD có metadata điều kiện — `Research Plan` Mục 12.B đã dự trù điều này ("nếu dataset có metadata"). Không hứa trước; agent phải verify metadata tồn tại (ghi vào `docs/failure_log.md` hoặc note riêng nếu thiếu) trước khi đưa vào lộ trình. |
| 3.2 | Occlusion Analysis | P1 | **Nhóm D** — feasibility check trước | Cùng lý do 3.1 — cần annotation occlusion level, không chắc Bosch/DTLD có. |
| 3.3 | Fine-grained Tiny Bucket (chia 0-8/8-12/12-16/16-20px) | P1 | **Nhóm B** — cần xin duyệt | **Đụng trực tiếp Research Contract đã khoá**: `PROJECT_SPEC.md` Mục 5 item 2 khoá cứng định nghĩa size bucket (Tiny/Small/Medium/Large, `Implementation Plan` Mục 6.1). Không được tự ý chia nhỏ bucket Tiny rồi dùng làm bằng chứng chính. Nếu muốn làm: ghi vào `CHANGELOG_RESEARCH.md`, và chỉ dùng phân tích chi tiết này làm **bằng chứng bổ trợ/exploratory**, không thay thế bucket 4 mức đã pre-registered trong báo cáo tiêu chí (a)-(e). |
| 3.4 | Calibration (ECE, Reliability Diagram) | P1 | **Nhóm A**, xếp **P1**, độc lập, không ảnh hưởng tiêu chí (a)-(e) | Bổ sung metric mới nhưng không thay ngưỡng nào đã có — an toàn. Có thể thêm vào Mục 12 Research Plan như mục con mới ("F. Calibration"). |
| 3.5 | PR Curve / F1 | P1 | **Nhóm A**, P1 | Mở rộng của Mục 12.A (Accuracy) đã có Precision/Recall — chỉ thêm cách trực quan hoá, không đổi ngưỡng. |
| 3.6 | Memory Benchmark (Peak GPU/Activation/Training memory) | P1 | **Nhóm A**, P1, gộp vào `Implementation Plan` Mục 10 field `efficiency` | Mở rộng tự nhiên của `efficiency` object đã có trong schema `metrics.json` (`params_m`, `gflops`, `fps`, `latency_*`) — chỉ cần thêm field, **không đổi field cũ** (đúng nguyên tắc `Implementation Plan` Mục 0: "không tự ý đổi tên biến/field đã định nghĩa"). Thêm field mới (ví dụ `peak_gpu_mem_mb`), không xoá field cũ. |
| 3.7 | Feature Visualization (t-SNE/UMAP/PCA) | P1 | **Nhóm A**, P1, gộp vào Ablation A8 (`viz/`) | A8 đã là "bổ trợ định tính" theo `PROJECT_SPEC.md` Mục 2.3 — thêm t-SNE vào cùng nhóm bổ trợ này là hợp lệ, miễn **không dùng để thay thế A5** làm bằng chứng chính cho "context" (nguyên tắc pre-registered, không thương lượng — đã nêu rõ ở `Research Plan` Mục 13.3 gốc và `CONTEXT.md` Mục 5). |
| 3.8 | Gate Statistics (histogram/mean/variance/entropy của σ(g)) | P1 | **Nhóm A**, P1, gộp vào A8 | Cùng lý do 3.7 — mở rộng tự nhiên của gate heatmap đã có, vẫn chỉ là bằng chứng bổ trợ, không thay A5. |
| 4.1 | Ablation d_state (8/16/32/64) | P1 | **Nhóm B** — cần xin duyệt | Ablation hyperparameter mới ngoài A1-A8 đã khoá. Đề xuất xếp là **A10, P2 (stretch)** nếu được duyệt — vì đây là sensitivity study, không trực tiếp trả lời RQ1-RQ5, và tốn thêm nhiều lần train. |
| 4.2 | Ablation expand (1/2/4) | P1 | **Nhóm B** — cùng lý do 4.1, gộp chung đề xuất A10 (sensitivity study d_state × expand) | Không tách thành 2 ablation riêng để đỡ nổ tổ hợp thực nghiệm — nếu duyệt, làm chung 1 lưới nhỏ. |
| 4.3 | Ablation Sequence Length (20×20/40×40/80×80) | P1 | **Nhóm B**, nhưng thực chất **đã trùng với A1 (scale P3/P4/P5)** | P3/P4/P5 ở input 640×640 tương ứng độ dài chuỗi khác nhau rồi (do stride 8/16/32) — đây **không phải ablation mới**, chỉ là cách đọc lại kết quả A1 đã có theo trục "sequence length" thay vì "scale". Không cần thí nghiệm mới, chỉ cần báo cáo lại L_k (đã có trong `Research Plan` Mục 6.3) cạnh kết quả A1. |
| 4.4 | Gate Position (Before/Inside/After Neck) | P2 | **Nhóm B**, và **cảnh báo xung đột Non-goal** | `PROJECT_SPEC.md` Mục 8 (Non-goals) quy định: "Không redesign backbone/neck YOLO26 — chỉ chèn 1 module gate tại 1 hoặc vài scale cụ thể." Thử nhiều vị trí quanh neck có thể bị xem là bắt đầu redesign neck. Nếu muốn làm (P2, sau khi P0+P1 xong), phải ghi rõ trong `CHANGELOG_RESEARCH.md` rằng đây vẫn là "chèn gate tại các điểm nối cố định của neck có sẵn", không phải sửa cấu trúc neck, để tránh vi phạm Non-goal. |
| 5 (log Training Time, GPU Util, Energy, Seed, Git commit, Config Hash) | — | **Nhóm A — đã có sẵn, không phải đề xuất mới** | `Implementation Plan` Mục 10 (`provenance`: git_commit, version) + Mục 17 (log fallback) + Mục 19 (logging standard) đã cover phần lớn. Chỉ thiếu "Energy" — nếu muốn đo, thêm field optional vào `efficiency`, để `null` nếu không đo được (theo quy tắc Mục 10 IP: field không áp dụng thì để null, không xoá field). |

---

## 3. NỘI DUNG CẦN CHÈN VÀO TỪNG TÀI LIỆU GỐC (bản vá cụ thể)

### 3.1. Vá `CONTEXT.md` (Mục 2.1) — đã nêu ở Mục 1 tài liệu này

Thêm `P1.6 — Error analysis` vào cuối khối Phase P1.

### 3.2. Vá `ContextMamba_Research_Plan_Final.md` Mục 12 (Metrics) — thêm 2 mục con mới, KHÔNG xoá mục cũ

```
F. Statistical significance (mở rộng mục D — Statistical rigor):
   - Paired t-test hoặc Wilcoxon signed-rank test giữa B0 và B3 trên cùng seed.
   - Báo cáo p-value và Cohen's d cạnh mean±std đã có — KHÔNG thay thế tiêu chí (a)-(e)
     Mục 3, chỉ bổ sung bằng chứng thống kê đi kèm.
   - Áp dụng SAU khi có đủ n=3 seed (P0.8), không chặn trước baseline.

G. Error taxonomy (chi tiết hoá "Error analysis" Mục 16 P1 item 12):
   False Positive: tail light / reflection / street lamp / traffic sign
   False Negative: too tiny / heavy occlusion / night / motion blur / backlight
   Báo cáo tần suất theo từng nhóm, cắt theo size bucket đã có (Mục 5) — KHÔNG
   tạo bucket mới, chỉ phân loại lỗi trong 4 bucket Tiny/Small/Medium/Large hiện có.
```

Thêm vào Mục 6.3 (giải thích kiến trúc), đoạn lý thuyết về complexity — không tạo thực nghiệm mới:

```
Chi phí lý thuyết (bổ sung lập luận Method, không cần thí nghiệm riêng):
  Conv k×k:        O(k² · H · W)
  Self-Attention:  O((H·W)²)
  Selective Scan:  O(H·W)          — tuyến tính theo số token, giải thích
                                      vì sao SSG không tăng chi phí đột biến
                                      khi mở rộng scan_strategy (Mục 7).
```

Thêm 1 dòng vào Mục 10 (bảng Ablation), đánh dấu rõ **đề xuất, chưa duyệt**:

```
| A9 (đề xuất, CHƯA DUYỆT) | Robustness: noise/blur/JPEG/rain/fog | Độ bền ngoài
  phân bố huấn luyện | P2 — chỉ làm sau khi P0+P1 Research-Done, cần ghi
  CHANGELOG_RESEARCH.md trước khi code |
| A10 (đề xuất, CHƯA DUYỆT) | Sensitivity: d_state × expand | Trade-off
  compute/accuracy của module SSG | P2 — tương tự A9 |
```

### 3.3. Mẫu entry cần ghi vào `CHANGELOG_RESEARCH.md` (Nhóm B) — TRƯỚC khi code bất kỳ mục nào trong nhóm này

```markdown
## [YYYY-MM-DD] Đề xuất bổ sung từ review "Cải thiện Mamba.md" — Proposed, not yet approved

- **Mục thay đổi**: PROJECT_SPEC.md Mục 5 item 2 (size bucket) và item 4 (danh sách ablation)
- **Đề xuất 1**: Thêm A9 — Robustness Benchmark (noise/blur/JPEG/rain/fog), P2 stretch
- **Đề xuất 2**: Thêm A10 — Sensitivity d_state × expand, P2 stretch
- **Đề xuất 3**: Fine-grained Tiny sub-bucket (0-8/8-12/12-16/16-20px) — CHỈ dùng
  exploratory, KHÔNG thay thế bucket 4 mức đã khoá trong báo cáo tiêu chí (a)-(e)
- **Đề xuất 4**: Gate Position ablation (before/inside/after neck), P2 — cần xác nhận
  không vi phạm Non-goal "không redesign neck" (PROJECT_SPEC Mục 8) trước khi chạy
- **Lý do**: review evaluation từ ChatGPT (Cải thiện Mamba.md, 2026-07-23) — các mục
  này không nằm trong Research Contract gốc
- **Ảnh hưởng đến kết quả đã có**: không ảnh hưởng — đây là bổ sung P2, không sửa
  ngưỡng/tiêu chí/kết quả B0-B4 đã chạy
- **Trạng thái**: chờ người phụ trách duyệt trước khi agent code bất kỳ mục nào ở trên
```

---

## 4. CHECKLIST HÀNH ĐỘNG CHO AI AGENT (đúng thứ tự, không đảo)

1. ~~Vá `CONTEXT.md` Mục 2.1 — thêm `P1.6 — Error analysis`~~ **[KHÔNG LÀM — ĐÃ LỖI THỜI]**: `CONTEXT.md`/`Implementation Plan` v3 đã tự tích hợp Error Analysis vào **P0.10**, không phải P1.6. Bước này của checklist thuộc bản review trước khi có v3; xem ghi chú "ĐÃ VÁ Ở v3" tại Mục 1. Không thực thi bước này để tránh tạo task trùng và đụng số P1.6 (đã dùng cho Calibration).
2. Tiếp tục lộ trình P0 hiện tại **không đổi thứ tự**: P0.1 → P0.13 như `CONTEXT.md` Mục 6 đã ghi (đã gồm cả P0.9-P0.13 tích hợp từ review). Không chèn thêm bất kỳ mục nào khác từ review vào giữa P0 ngoài những gì đã có trong v3.
3. Sau khi P0.8 xong (B0-B4 multi-seed): thêm Statistical significance test (2.1 review) + Complexity Analysis (2.4 review, chỉ viết Method, không cần job) — **Nhóm A, không cần duyệt**.
4. Trong Phase P1, thực hiện P1.1-P1.5 theo đúng thứ tự đã có, cộng thêm P1.6 (Error Analysis + Failure Case Gallery gộp chung, dùng taxonomy ở Mục 3.2). Calibration/PR-curve/Memory-benchmark/Feature-viz/Gate-statistics (3.4-3.8 review) có thể làm song song P1 vì không phụ thuộc thứ tự — **Nhóm A**.
5. **Trước khi động vào bất kỳ mục Nhóm B nào** (Robustness A9, Sensitivity A10, Fine-grained bucket, Gate Position): ghi entry vào `CHANGELOG_RESEARCH.md` theo mẫu Mục 3.3, và dừng chờ duyệt — không tự ý code và chạy như một phần core pipeline (`PROJECT_SPEC.md` Mục 8).
6. Với Environment-wise Evaluation và Occlusion Analysis (Nhóm D): trước tiên kiểm tra metadata thực tế của Bosch/DTLD (annotation fields), ghi kết quả kiểm tra (có/không có metadata) vào `docs/failure_log.md` hoặc note riêng — chỉ đưa vào lộ trình nếu metadata tồn tại.
7. Khi báo cáo bất kỳ số liệu nào từ Mục 3-4 ở trên, tuân theo format báo cáo `PROJECT_SPEC.md` Mục 10 (Code-Done vs Research-Done, không cường điệu).
