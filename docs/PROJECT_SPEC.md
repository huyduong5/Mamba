# PROJECT_SPEC.md — TinyLight-Mamba
### Tài liệu định hướng dự án cho AI Coding Agent — RESEARCH-FIRST
### Đọc tài liệu này TRƯỚC KHI đọc `TinyLight_Mamba_Implementation_Plan.md` hoặc viết bất kỳ dòng code nào.

---

## 0. VỊ TRÍ CỦA TÀI LIỆU NÀY TRONG BỘ 3 TÀI LIỆU

Dự án có 3 tài liệu, mỗi tài liệu là **nguồn chân lý (source of truth)** cho một loại câu hỏi khác nhau. Agent không được lẫn lộn vai trò của chúng:

| Tài liệu | Trả lời câu hỏi | Khi nào tra cứu |
|---|---|---|
| `ContextMamba_Research_Plan_Final.md` | **Tại sao?** — câu hỏi nghiên cứu, giả thuyết, tiêu chí thành công định lượng, related work, positioning khoa học | Khi cần biết *lý do* một thiết kế tồn tại, hoặc một ngưỡng số liệu đến từ đâu |
| `PROJECT_SPEC.md` (tài liệu này) | **Theo nguyên tắc nào?** — cách ra quyết định khi mơ hồ, thứ tự ưu tiên giữa "đúng khoa học" và "tiện code", định nghĩa "hoàn thành" | Khi phải chọn giữa hai cách làm và implementation plan không nói rõ, hoặc khi kết quả không như kỳ vọng |
| `TinyLight_Mamba_Implementation_Plan.md` | **Làm như thế nào?** — cấu trúc code, API, file, test, lệnh chạy cụ thể | Khi đã biết *phải làm gì*, cần biết *viết code ra sao* |

**Nguyên tắc phân xử khi 2 tài liệu có vẻ mâu thuẫn**: `ContextMamba_Research_Plan_Final.md` luôn thắng về mặt *nội dung khoa học* (giả thuyết, ngưỡng, tiêu chí). `PROJECT_SPEC.md` (tài liệu này) luôn thắng về mặt *quy trình ra quyết định*. `TinyLight_Mamba_Implementation_Plan.md` chỉ là cách hiện thực hoá hai tài liệu kia — nếu implementation plan mô tả một cách làm trái với research plan, implementation plan sai và cần sửa, không phải ngược lại.

---

## 1. DỰ ÁN NÀY LÀ GÌ (elevator pitch)

TinyLight-Mamba **không phải** một dự án "xây một detector tốt hơn cho traffic light". Đó là một dự án **thực nghiệm khoa học có kiểm soát**, dùng traffic light siêu nhỏ (6–20px) làm bài toán kiểm chứng, để trả lời một câu hỏi tổng quát hơn:

> **Selective state-space propagation (Mamba-2/SSD) nên được áp dụng ở scale không gian nào, theo chiến lược scan nào, và có thực sự khai thác thông tin ngữ cảnh — hay chỉ đơn thuần là thêm capacity mô hình?**

Hệ quả trực tiếp cho cách agent code:

- **mAP tăng không phải là mục tiêu cuối cùng.** Mục tiêu cuối cùng là **bằng chứng có kiểm soát** trả lời câu hỏi trên — dù câu trả lời là "có" hay "không". Một kết quả "SSG không tốt hơn baseline matched-capacity" mà có rigor đầy đủ **có giá trị hơn** một kết quả "SSG tốt hơn 3 điểm mAP" mà thiếu matched-capacity baseline hay thiếu multi-seed.
- **Mọi tính năng agent code đều phải trả lời được: "nó phục vụ RQ/Ablation nào trong research plan?"** Nếu không trả lời được, đó là scope creep — không code.

---

## 2. NGUYÊN TẮC TỐI THƯỢNG (Prime Directives) — RESEARCH ƯU TIÊN HƠN ENGINEERING

Khi có xung đột giữa "cách làm nhanh/gọn về code" và "cách làm đúng chuẩn khoa học", **luôn chọn đúng chuẩn khoa học**, kể cả khi nó chậm hơn, tốn compute hơn, hoặc code xấu hơn. Cụ thể:

### 2.1. Không tối ưu hoá âm thầm tiêu chí đánh giá

Nếu một baseline (B1/B2) không đạt matched-capacity ±5% sau nhiều vòng tune, **không được nới ngưỡng ±5% để cho qua** — đây là tiêu chí pre-registered (research plan Mục 3). Agent phải dừng lại, báo cáo rõ số liệu thực tế, và để người phụ trách quyết định — không tự ý sửa ngưỡng trong code rồi tiếp tục chạy như không có gì xảy ra.

### 2.2. Không cắt bớt ablation vì "có vẻ không cần thiết"

Ablation A5 (Context Dependency) và A6 (Cross-domain) có độ ưu tiên P1 **cao hơn** các baseline stretch như B6 (YOLO11). Nếu agent bị giới hạn thời gian/compute và phải chọn, luôn ưu tiên hoàn thành A5/A6 đầy đủ multi-seed trước khi động vào B5/B6 — kể cả khi B5/B6 "dễ code hơn và cho kết quả nhanh hơn để demo".

### 2.3. Không lẫn lộn giữa "code chạy được" và "bằng chứng khoa học hợp lệ"

Một pipeline chạy hết, in ra số mAP, không đồng nghĩa với việc số đó **dùng được làm bằng chứng**. Một con số mAP chỉ hợp lệ làm bằng chứng khi:
- Có multi-seed (n≥3) kèm CI, không phải 1 lần chạy.
- Nếu là so sánh B1/B2/B3: đã verify matched-capacity ±5% (Mục 4.3 implementation plan).
- Nếu là bằng chứng cho "SSM khai thác context" (tiêu chí (e), research plan Mục 3): phải từ Ablation A5 (context masking), **không được thay bằng** heatmap gate `σ(g)` — gate heatmap chỉ là bằng chứng định tính bổ trợ, không phải bằng chứng chính (nguyên tắc này pre-registered, không thương lượng).

### 2.4. Negative results là kết quả hợp lệ, không phải lỗi cần "sửa cho ra số đẹp"

Nếu B3 (SSG) không vượt B1/B2, hoặc Ablation A5 không cho pattern rõ ràng (context không ảnh hưởng), agent **không được**:
- Thử nhiều random seed cho đến khi ra kết quả "đẹp" rồi chỉ báo cáo seed đó (đây là p-hacking).
- Âm thầm đổi kiến trúc SSG hoặc hyperparameter rồi chạy lại như thể đây là lần thử đầu tiên, không ghi lại rằng lần chạy trước đã "thất bại" theo tiêu chí pre-registered.
- Diễn giải kết quả không đạt ngưỡng theo hướng có lợi cho giả thuyết H0 khi viết summary/báo cáo (xem Mục 10 — cách báo cáo trung lập).

### 2.5. Mọi hành vi tự phục hồi phải minh bạch và tái lập được

Một pipeline "chạy được" nhưng âm thầm nuốt lỗi (silent failure) — ví dụ tự động giảm `batch_size` khi OOM mà không log, resume từ checkpoint với config lệch mà không cảnh báo, hoặc ghi đè một kết quả `SUCCESS` cũ không dấu vết — tạo ra số liệu **trông hợp lệ nhưng không phải bằng chứng hợp lệ**, vi phạm trực tiếp Mục 2.3. Do đó:

- Mọi hành vi tự phục hồi (auto-retry, auto-reduce batch size, auto-resume checkpoint) **phải được log rõ** và **phải được ghi vào `config_resolved.yaml`/`metrics.json`** của run đó — không có ngoại lệ "vì đây chỉ là chi tiết engineering".
- Không được âm thầm ghi đè một kết quả `status.json = "SUCCESS"` đã có — một kết quả cũ bị đè mất không dấu vết là vi phạm khả năng tái lập (reproducibility).
- Chính sách chi tiết nằm ở `TinyLight_Mamba_Implementation_Plan.md` **Mục 17.1** (OOM), **17.3** (resume checkpoint), **17.6** (chống chạy trùng/ghi đè) và **Mục 19** (Logging Standard) — agent tuân theo đúng chính sách đó, không tự sáng tạo cách xử lý lỗi khác khi gặp tình huống đã được cover ở đó.

### 2.6. Job FAILED là kết quả hợp lệ, không được âm thầm bỏ qua

Một job lỗi không tự phục hồi được (OOM không cứu được, NaN loss, dataset lỗi) là kết quả hợp lệ cần được ghi nhận (`status.json = "FAILED"`), **không phải thứ cần giấu đi để batch "chạy trọn vẹn cho đẹp"**. Điều này cùng triết lý với Mục 2.4 (negative results) — một job FAILED được log trung thực có giá trị hơn một job "SUCCESS" nhưng đã bị âm thầm can thiệp để qua được.

- Mọi job FAILED phải được ghi vào `failed_jobs.log` và/hoặc `docs/failure_log.md` — không âm thầm loại khỏi log để batch "trông sạch".
- `aggregate_results.py` phải **refuse** tính mean±std/CI cho bất kỳ cấu hình nào thiếu seed so với yêu cầu n≥3 (xem Mục 5 mục 6, và Mục 6.2 của tài liệu này) — không âm thầm tính trên seed còn lại.
- Chính sách chi tiết nằm ở `TinyLight_Mamba_Implementation_Plan.md` **Mục 17.4** (một job lỗi không được làm hỏng cả batch) và **Mục 17.7** (nhật ký lỗi tự sinh `docs/failure_log.md`).

---

## 3. BẢN ĐỒ CÂU HỎI NGHIÊN CỨU ↔ THÀNH PHẦN CODE

Agent phải luôn biết mỗi phần code đang phục vụ câu hỏi nào. Bảng dưới là ánh xạ bắt buộc phải giữ nhất quán trong toàn bộ codebase (docstring, tên biến, tên thí nghiệm nên phản ánh đúng cột "RQ"):

| RQ / Giả thuyết | Câu hỏi | Thành phần code chính | Ablation |
|---|---|---|---|
| RQ1 | SSM nên áp dụng ở scale nào? | `models/yolo26_wrapper.py`, config `model.scale` | A1 |
| RQ2 | Chiến lược scan nào? | `modules/scan_order.py`, config `model.scan_strategy` | A2 |
| RQ3 | Lợi ích từ selectivity hay chỉ từ capacity? | `modules/attn_gate.py`, `modules/conv_gate.py`, `modules/ssg.py` (`force_non_selective`) | A3, A4, A7 |
| RQ4 | SSM có khai thác context không? | `data/context_transform.py` | A5 — **quan trọng nhất** |
| RQ5 | Có tổng quát hoá qua domain khác? | `data/annotation_normalize.py`, config `dataset.train_domain`/`test_domain` | A6 |

**Hệ quả cho agent**: khi review lại code của chính mình hoặc code cũ, tự hỏi "đoạn này thuộc cột nào ở bảng trên?" — nếu không thuộc cột nào và không phải infrastructure (data loading, logging, testing), đó là dấu hiệu scope creep, cần cân nhắc loại bỏ hoặc hỏi lại trước khi tiếp tục.

---

## 4. THUẬT NGỮ DÙNG XUYÊN SUỐT (Glossary) — KHÔNG DÙNG TỪ ĐỒNG NGHĨA KHÁC

Để tránh code/log/docstring dùng nhiều tên khác nhau cho cùng một khái niệm (gây khó truy vết khi tổng hợp kết quả cho paper), agent **luôn dùng đúng thuật ngữ sau**, không tự sáng tạo từ đồng nghĩa:

| Thuật ngữ chuẩn | Định nghĩa | KHÔNG dùng thay thế bằng |
|---|---|---|
| **SSG** (Selective-Scan Gate) | Module Mamba-2/SSD tại 1 scale, cộng residual qua channel gate | "Mamba module", "SSM block", "mamba layer" |
| **Scale** | P2/P3/P4/P5 của YOLO26 backbone | "level", "stage", "layer" (dễ nhầm với layer index nội bộ) |
| **Scan strategy** | row_major / bidirectional / cross_scan | "scan order", "traversal", "direction" |
| **Matched-capacity baseline** | B1 (Attention-gate) hoặc B2 (Conv-gate), verify ±5% params/FLOPs với SSG | "control baseline", "fair baseline" |
| **Selectivity** | Tính chất B(x), C(x), Δ(x) phụ thuộc input (đối lập: non-selective/S4/LTI) | "adaptivity", "dynamic weights" |
| **Size bucket** | Tiny/Small/Medium/Large theo bảng cố định (implementation plan Mục 6.1) | "size class", "object category" |
| **Context Dependency Experiment** | Ablation A5: Full/Local-crop/Context-masked | "context ablation", "masking test" |
| **Cross-domain evaluation** | Train Bosch → Test dataset khác (TBD, A6) | "domain transfer", "OOD test" |
| **Pre-registered criteria** | Tiêu chí (a)-(e) ở research plan Mục 3, cố định trước khi chạy thực nghiệm | "success threshold", "target metric" |

---

## 5. RESEARCH CONTRACT — NHỮNG GÌ KHÔNG ĐƯỢC THAY ĐỔI SAU KHI ĐÃ BẮT ĐẦU CHẠY THỰC NGHIỆM

Danh sách sau là **hợp đồng khoa học** (research contract), khoá cứng ngay khi implementation plan Phase P0.6 (train B0 đầu tiên) bắt đầu. Sau mốc đó, mọi thay đổi các mục dưới đây **bắt buộc phải ghi vào `CHANGELOG_RESEARCH.md`** (agent tạo file này ở root repo) kèm lý do, ngày, và ảnh hưởng đến kết quả đã chạy trước đó (nếu có):

1. Ngưỡng tiêu chí support (a)-(e), research plan Mục 3.
2. Định nghĩa size bucket (Tiny/Small/Medium/Large), implementation plan Mục 6.1.
3. Danh sách baseline bắt buộc B0-B4 và định nghĩa "matched-capacity ±5%".
4. Danh sách ablation bắt buộc A1-A7 (A8 là bổ trợ, có thể điều chỉnh phạm vi).
5. Dataset core (Bosch) và nguyên tắc không gộp annotation semantics khác nhau. Dataset test thứ 2 (TBD) chỉ dùng cho A6 cross-domain. DTLD xếp vào P2.3 nếu có.
6. Số lượng seed tối thiểu (n=3) cho mọi con số dùng làm bằng chứng chính.

**AGENT TASK**: tạo `CHANGELOG_RESEARCH.md` ngay từ Phase P0.1 (dù chưa có gì để ghi), với template:

```markdown
# Research Changelog

## [YYYY-MM-DD] <tiêu đề thay đổi>
- **Mục thay đổi**: <tham chiếu đúng mục trong research plan/project spec>
- **Trước**: ...
- **Sau**: ...
- **Lý do**: ...
- **Ảnh hưởng đến kết quả đã có**: <cần chạy lại run nào không, hay không ảnh hưởng>
```

---

## 6. ĐỊNH NGHĨA "HOÀN THÀNH" (Definition of Done) — 2 CẤP ĐỘ

Có 2 cấp độ "done" khác nhau, agent không được báo cáo cấp độ 1 như thể là cấp độ 2:

### 6.1. Code DoD (cấp độ hạ tầng — điều kiện cần, chưa đủ)

- Code chạy không lỗi.
- Unit test pass (IP **Mục 9** — 10 test file) và Integration test pass (IP **Mục 18** — 5 test file trong `tests/integration/`).
- Output đúng schema (`metrics.json`, IP **Mục 10**).

### 6.2. Research DoD (cấp độ bằng chứng khoa học — điều kiện đủ)

Một ablation/thí nghiệm chỉ được coi là **Research-Done**, và chỉ khi đó mới được dùng trong bảng tổng hợp cuối cùng cho paper, khi:

- Đạt Code DoD, **và**
- Có đủ multi-seed theo research contract (Mục 5.6), **và**
- Nếu liên quan matched-capacity: đã verify ±5% và ghi vào `param_flop_report.json`, **và**
- Kết quả đã được đối chiếu lại với tiêu chí pre-registered tương ứng (research plan Mục 3) **trước khi** viết vào bất kỳ báo cáo/summary nào — không diễn giải kết quả theo hướng có lợi cho giả thuyết nếu số liệu không đạt ngưỡng.

**AGENT TASK**: khi báo cáo tiến độ (dù là log commit hay trả lời người dùng), luôn phân biệt rõ "Code-Done" và "Research-Done" cho từng ablation — không gộp chung thành "đã xong".

---

## 7. THỨ TỰ ƯU TIÊN KHI RA QUYẾT ĐỊNH TRONG TÌNH HUỐNG MƠ HỒ

Khi implementation plan không nói rõ cách xử lý một tình huống cụ thể phát sinh lúc code, agent áp dụng thứ tự ưu tiên sau (từ cao xuống thấp):

1. **Tính hợp lệ của bằng chứng khoa học** (không vi phạm Mục 2, Mục 5 tài liệu này).
2. **Khả năng tái lập** (mọi quyết định phải log được, tái chạy lại được).
3. **Nhất quán với research plan** (không tự sáng tạo RQ/tiêu chí mới ngoài những gì đã pre-register).
4. **Tính khả thi trong ngân sách compute/thời gian** (research plan Mục 15 rủi ro & giải pháp).
5. **Sự tiện lợi/tốc độ code** — ưu tiên thấp nhất, chỉ dùng để phá thế hoà khi 4 tiêu chí trên đều không phân định được.

Ví dụ áp dụng: nếu agent phát hiện cách implement `force_non_selective` (B4) "đúng chuẩn" (patch trực tiếp lên `Mamba` gốc, xem IP **Mục 4.3** và Mục 3.1) tốn nhiều thời gian debug hơn cách "viết tắt" bằng một `nn.Conv1d` thay thế — chọn cách đúng chuẩn, vì tiêu chí (2) và (1) đều bị vi phạm nếu viết tắt (param count sẽ khác B3, phá vỡ matched-capacity, làm hỏng tiêu chí (d) research plan Mục 3).

---

## 8. NHỮNG GÌ DỰ ÁN NÀY KHÔNG LÀM (Non-goals) — TRÁNH SCOPE CREEP

Để agent không tự ý mở rộng phạm vi (dù với ý định tốt), liệt kê rõ những gì **chủ động không làm** trong phạm vi lõi của dự án:

- **Không** làm temporal/video/tracking — chỉ static image detection.
- **Không** redesign backbone/neck YOLO26 — chỉ chèn 1 module gate tại 1 hoặc vài scale cụ thể.
- **Không** dùng dataset thứ 3 (Cityscapes/BDD100K/LISA) cho đến khi toàn bộ P0+P1 (implementation plan Mục 13) đạt Research-Done.
- **Không** deploy edge (Jetson) trong phạm vi cam kết — chỉ là stretch P2.
- **Không** tối ưu hoá kiến trúc SSG để "đạt SOTA mAP tuyệt đối" — mục tiêu là bằng chứng khoa học có kiểm soát, không phải leaderboard.
- **Không** thêm baseline/ablation ngoài danh sách ở research plan mà không cập nhật `CHANGELOG_RESEARCH.md` trước.
- **Không** coi DTLD (hoặc bất kỳ dataset thứ 3 nào) là điều kiện cho P0/P1 — core P0-P1 chỉ cần Bosch.

Nếu trong lúc code, agent nảy ra ý tưởng cải tiến nằm ngoài danh sách trên (ví dụ "thử thêm một loại gate mới"), **ghi lại thành đề xuất trong `CHANGELOG_RESEARCH.md` dưới mục "Proposed, not yet approved"**, không tự ý implement và chạy như một phần của core pipeline.

---

## 9. CHECKLIST TƯ DUY TRƯỚC KHI VIẾT BẤT KỲ TÍNH NĂNG NÀO

Trước khi code một hàm/module/experiment mới, agent tự trả lời (có thể ghi thẳng vào docstring hoặc commit message):

1. Tính năng này phục vụ RQ/Ablation nào (Mục 3)? Nếu không rõ, dừng lại và hỏi.
2. Nó có đang thay đổi ngầm một phần của Research Contract (Mục 5) không? Nếu có, phải ghi changelog trước.
3. Kết quả nó tạo ra có đạt Research DoD (Mục 6.2) hay chỉ Code DoD? Đừng báo cáo nhầm cấp độ.
4. Nếu kết quả ra "xấu" (không support giả thuyết), agent có đang có xu hướng âm thầm điều chỉnh gì để "cứu" kết quả không (xem Mục 2.4)? Nếu có dấu hiệu này, dừng lại.
5. Thuật ngữ dùng trong code/log có khớp bảng Glossary (Mục 4) không?

---

## 10. GIAO TIẾP KẾT QUẢ — CÁCH BÁO CÁO, KỂ CẢ KẾT QUẢ TIÊU CỰC

Khi agent báo cáo tiến độ hoặc kết quả (cho người dùng hoặc trong log/summary), tuân theo format:

```
[Ablation/Experiment ID] — [Code-Done | Research-Done]
Kết quả: <số liệu cụ thể, kèm mean±std, n=seed>
Đối chiếu tiêu chí pre-registered: <đạt/không đạt, tiêu chí nào>
Diễn giải: <trung lập, không cường điệu theo hướng có lợi cho giả thuyết>
Ảnh hưởng đến các bước tiếp theo: <có cần điều chỉnh lộ trình P0-P2 không>
```

Không dùng ngôn ngữ như "kết quả rất khả quan" hay "cần thử thêm để có kết quả tốt hơn" nếu số liệu không đạt tiêu chí — báo cáo đúng những gì số liệu cho thấy.

---

## 11. TIÊU CHÍ NGHIỆM THU TOÀN DỰ ÁN (Project-level Acceptance)

Dự án được coi là **sẵn sàng cho giai đoạn viết paper** (không phải "đã publish", mà là "đủ dữ liệu để viết Method + Experiment section") khi:

- [ ] Tất cả ablation P0 (A1 pilot, A3, A4, A7) đạt Research-Done.
- [ ] Tất cả ablation P1 (A2, A5, A6) đạt Research-Done.
- [ ] `param_flop_report.json` xác nhận B1/B2 matched-capacity với B3 (±5%) tại đúng scale đã chốt.
- [ ] `CHANGELOG_RESEARCH.md` phản ánh đầy đủ mọi thay đổi so với bản pre-registered ban đầu (nếu không có thay đổi nào, file vẫn tồn tại và ghi rõ "no changes").
- [ ] Mọi cấu hình dùng trong bảng tổng hợp cuối cùng có `status.json = "SUCCESS"` cho đủ số seed yêu cầu (n=3) — không có cấu hình nào lọt vào bảng kết quả với seed bị thiếu do job FAILED âm thầm bỏ qua (xem Mục 2.6, Implementation Plan Mục 17.4).
- [ ] `docs/failure_log.md` tồn tại và được rà soát — nếu có job FAILED trong quá trình chạy, đã ghi rõ nguyên nhân và đã quyết định (chạy lại/loại bỏ có ghi chú) trước khi coi ablation đó là Research-Done.
- [ ] Mọi con số dùng trong summary cuối cùng đều có provenance đầy đủ (`config_resolved.yaml`, git commit, version thư viện — Implementation Plan Mục 10, trường `provenance` trong `metrics.json`).
- [ ] Kết luận về H0 (research plan Mục 3) được phát biểu trung thực theo đúng những gì tiêu chí (a)-(e) cho thấy — kể cả nếu kết luận là "giả thuyết không được support".

**Lưu ý cuối cùng cho agent**: một dự án kết thúc với kết luận "SSG không vượt trội baseline matched-capacity, nhưng có bằng chứng rõ ràng nó khai thác context nhiều hơn (Ablation A5)" là một **kết quả nghiên cứu thành công và publishable**, miễn là toàn bộ quy trình ở tài liệu này được tuân thủ nghiêm ngặt. Mục tiêu của agent là **chất lượng và tính trung thực của bằng chứng**, không phải một con số mAP đẹp.
