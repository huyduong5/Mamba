# Kế hoạch tiếp theo sau screening và chẩn đoán LUMEN

Ngày kiểm tra: 03/11/2026, giờ Việt Nam. Phạm vi: Bosch validation, LUMEN 30 epoch, ba seed 0/1/2. Đây là kế hoạch dựa trên kết quả đã hoàn tất; chưa khởi chạy đợt train mới trong phiên lập kế hoạch.

## 1. Kết quả đã kiểm tra

- 9/9 run train baseline/CNN/Mamba đã SUCCESS, đủ 30 epoch và có shared-scorer validation.
- 18/18 diagnostic inference đã SUCCESS, mỗi lượt 719 ảnh validation.
- GPU1 hoàn thành CNN diagnostic lúc 15:05:17; GPU0 hoàn thành Mamba diagnostic lúc 15:06:28 ngày 03/11/2026 (+07).
- Full repeat của từng checkpoint vượt qua kiểm tra tương thích với metric cũ, tolerance 1e-4. Không mở test.
- Checkpoint gốc giữ nguyên hash trước/sau diagnostic. Các can thiệp chỉ đổi alpha/beta trong bộ nhớ.
- Lúc kiểm tra, hai GPU đang có workload của dự án PAR: khoảng 8,7 GiB/GPU, utilization quan sát 100% và 76%. Đây là snapshot, không phải GPU còn rảnh chỉ vì còn VRAM.

### 1.1. Screening chính

Metric là Tiny **class-aware** AP50 từ `ap_by_bucket_cls.tiny`; không thay bằng class-agnostic AP. Mean ± sample std qua ba seed, đơn vị %.

| Model | Tiny AP50 | mAP50 |
|---|---:|---:|
| YOLO26n baseline | 52,48 ± 1,23 | 62,45 ± 0,43 |
| CNN adapter | 52,33 ± 1,21 | 62,11 ± 0,68 |
| Mamba adapter | 50,95 ± 1,17 | 61,42 ± 0,51 |

Mamba thấp hơn baseline trung bình **1,53 điểm phần trăm Tiny AP50** và **1,03 điểm mAP50**. Tiny delta Mamba−baseline theo seed lần lượt −3,14 / −1,08 / −0,36 điểm. Không seed nào vượt baseline theo chỉ số này. CNN vẫn chưa được chứng minh matched-capacity theo contract, nên chưa thể dùng nó để kết luận thuần túy về hiệu quả SSM so với convolution.

### 1.2. Can thiệp inference

`no_context`: alpha=0, giữ local correction. `no_adapter`: alpha=beta=0, giữ backbone/neck đã train cùng adapter. Delta dưới đây là **can thiệp − full**, tính theo cặp cùng checkpoint/seed.

| Model | Can thiệp | Delta Tiny theo seed 0/1/2 (điểm %) | Mean delta Tiny | Mean delta mAP50 |
|---|---|---|---:|---:|
| CNN | no_context | −0,17 / +0,27 / −2,34 | −0,75 | −0,85 |
| CNN | no_adapter | −0,26 / +0,30 / −2,47 | −0,81 | −0,88 |
| Mamba | no_context | −0,06 / −0,49 / +0,76 | +0,07 | +0,03 |
| Mamba | no_adapter | −0,07 / −0,49 / +0,89 | +0,11 | −0,01 |

Diễn giải:

1. Chưa có lợi ích context Mamba ổn định qua seed. Tắt context có ảnh hưởng nhỏ về trung bình, nhưng không bằng 0 ở mọi seed.
2. CNN có dấu hiệu phụ thuộc context hơn, song trung bình bị ảnh hưởng mạnh bởi seed2; không coi đó là bằng chứng tổng quát.
3. Tắt adapter sau train **không tương đương** train một baseline không adapter. Backbone/neck có thể đã thích nghi trong training.
4. AP thay đổi ít không chứng minh alpha bằng 0, gate chết hoặc Mamba không có gradient. Cần đo trực tiếp.
5. Can thiệp thay đổi phân phối feature; không suy ra quan hệ nhân quả đầy đủ về việc model hiểu bối cảnh.

Nguồn số liệu local:

- [Snapshot screening](../../../reports/lumen_progress_20261103/screening_snapshot.json).
- [Snapshot 18 diagnostic và learning curves](../../../reports/lumen_progress_20261103/diagnostic_snapshot.json).
- [Kết quả tổng hợp và paired deltas](../../../reports/lumen_progress_20261103/diagnostic_summary.json).
- [Script tái lập tổng hợp](../../../reports/lumen_progress_20261103/aggregate_diagnostics.py).

Script còn lưu paired effect size và khoảng Student-t mô tả qua 3 seed. Đây không phải CI bootstrap theo sequence hay bằng chứng thống kê mạnh. Không dùng độ rộng/độ hẹp của CI này để bỏ qua các hạn chế thiết kế.

## 2. Quyết định nghiên cứu

**Không chuyển LUMEN-v0 hiện tại sang 100 epoch hoặc ghép thêm NWD chỉ vì GPU còn bộ nhớ.** Promotion gate trước đây chưa đạt; giữ kết quả âm tính của v0.

Ưu tiên tiếp theo là một vòng chẩn đoán có giới hạn để phân biệt:

- Nhánh context được sử dụng ít do scale/gradient/optimization?
- Context hoạt động nhưng không giúp định vị hoặc nhận diện trạng thái?
- Sai số chính đến từ thiếu thông tin tiny, nhãn, assignment hoặc dữ liệu?

Chỉ mở một ứng viên mới sau khi có bằng chứng cho một giả thuyết cụ thể. Nếu không có, kết thúc nhánh Mamba-v0 và dùng baseline tốt hơn làm nền nghiên cứu tiếp.

## 3. Phase A — Khóa số liệu và đóng đợt hiện tại

**Trạng thái:** đã thực hiện phần tổng hợp trong phiên này.

- [x] Kiểm tra SUCCESS của 9 train và 18 diagnostic.
- [x] Đọc learning curves và manifest của chín run.
- [x] Lưu metric/source path/timestamp trong snapshot local.
- [x] Tính mean/std và paired intervention delta, đủ cả ba seed.
- [x] Xác nhận hai worker chẩn đoán đã kết thúc, không khởi chạy trùng.
- [ ] Bổ sung bảng kết quả vào báo cáo nghiên cứu chính nếu cần phát hành phiên bản mới; giữ nguyên bản PDF cũ như artifact lịch sử.

**Đầu ra:** bộ snapshot và bảng kết quả có thể tái lập. Không thay scorer, checkpoint hoặc test protocol.

## 4. Phase B — Audit contribution, gradient và lựa chọn checkpoint

**Ưu tiên cao nhất cho công việc kỹ thuật tiếp theo.** Dự toán công sức 0,5–1 ngày; thời gian GPU phải đo sau pilot.

### B1. Audit tham số và hợp đồng

- Đọc alpha/beta đã học của CNN và Mamba ở mọi seed, best và last nếu tồn tại.
- Đếm params tổng/adapter/local/context/gate; kiểm tra budget tăng ≤10% và matched adapter ±5% như kế hoạch gốc.
- Ghi rõ phần one-to-many/one-to-one, dtype của Mamba và trạng thái optimizer chứa đầy đủ tham số.
- Kiểm tra best.pt được chọn theo fitness nào, checkpoint epoch nào; không suy ra từ epoch đạt native mAP50 cao nhất vì hai tiêu chí có thể khác nhau.
- Kiểm tra resume có khôi phục lịch E2E mixing/update count hay không trước mọi thí nghiệm resume tương lai.

### B2. Contribution trên validation cố định

- Chọn tập ảnh bằng thứ tự/hash cố định trước khi xem đầu ra, phủ tiny và bốn trạng thái; lưu danh sách.
- Đo norm `alpha*G*C`, `beta*L`, F3 và tỷ số contribution/F3; báo median, p10/p90 theo ảnh và bucket nếu phù hợp.
- Đo phân bố gate và tỷ lệ gần 0/1; không gọi đó là calibrated uncertainty.
- Đo prediction drift/IoU/class-score change giữa full và can thiệp từ prediction JSON đã có, ưu tiên dùng lại dữ liệu thay vì inference lặp.
- Không dùng heatmap đơn lẻ để chứng minh context có ích.

### B3. Gradient diagnostic trên TRAIN

- Dùng vài batch train cố định; model clone, không optimizer.step, không ghi đè checkpoint.
- Ghi gradient norm của local, context mixer, gate, alpha/beta cùng native loss từng nhánh.
- Kiểm tra gradient hữu hạn và tỷ lệ gradient context so với các nhóm tham số.
- One-to-one dùng feature detach: kiểm chứng gradient backbone/adapter đi qua one-to-many như implementation, không coi đây là lỗi mặc định.
- Phân biệt “gradient khác 0” với “cập nhật hữu ích”. Muốn đo update norm phải có pilot riêng, không suy từ gradient thuần.

**Đầu ra:** `adapter_audit.json`, bảng params, contribution report, gradient report và manifest batch/ảnh.

**Điều kiện kết thúc:** chỉ kết luận nhánh bị bỏ qua hoặc bị lỗi khi có bằng chứng trực tiếp; nếu không tìm được lỗi, giữ nguyên kết luận v0 chưa cải thiện. Không tăng alpha, unfreeze hoặc đổi lịch loss bằng phỏng đoán.

## 5. Phase C — Phân tích nguyên nhân lỗi tiny

Dự toán công sức 0,5–1 ngày, phần lớn xử lý prediction có sẵn trên CPU.

### C1. Tách loại lỗi

- So baseline/CNN/Mamba theo cặp seed trên cùng validation.
- Thống kê FN, FP nền, nhầm trạng thái, duplicate và lệch box theo một quy tắc matching cố định.
- Báo riêng off/green/red/yellow và tiny/small; kiểm tra số GT để tránh suy từ nhóm quá ít mẫu.
- Thống kê kích thước GT ở ảnh gốc và sau resize/letterbox như hai đại lượng riêng.
- Với FP/FN ở ngưỡng confidence, cố định trước ngưỡng chẩn đoán và nói rõ kết quả phụ thuộc ngưỡng; AP vẫn dùng scorer chung.

### C2. Audit dữ liệu và assignment

- Kiểm tra train/val theo bag/sequence và overlap tên/hash ảnh.
- Audit nhãn box nhỏ, đèn tắt và các crop mơ hồ bằng tiêu chí lấy mẫu cố định.
- Ghi số positive/GT theo kích thước trên batch train, tách hai nhánh E2E.
- Kiểm tra hue/resize/augmentation có làm thay đổi thông tin màu hoặc loại mất GT tiny không.
- Không đổi nhãn, split hoặc augmentation âm thầm trong khi so với run cũ.

**Đầu ra:** `error_analysis.md`, bảng số lượng lỗi, tập ví dụ đúng/sai có quy tắc chọn và data/assignment audit.

**Điều kiện kết thúc:** xác định tối đa một giả thuyết ưu tiên. Nếu không có tín hiệu rõ, dừng mở rộng module, hoàn thiện báo cáo kết quả âm tính.

## 6. Phase D — Chọn nhánh tiếp theo theo bằng chứng

Không chạy đồng thời tất cả lựa chọn bên dưới.

| Bằng chứng từ Phase B/C | Hành động được đề xuất | Đối chứng bắt buộc |
|---|---|---|
| Lỗi nối module, optimizer hoặc gradient xác định được | Sửa lỗi tối thiểu, đánh dấu phiên bản mới, rerun giao thức cũ | Baseline/native và CNN tương thích |
| Module hoạt động nhưng context không hữu ích | Dừng Mamba-v0; không thêm attention/P2/NWD cùng lúc để cứu kết quả | Giữ toàn bộ kết quả v0 |
| Local correction có tín hiệu nhất quán | Thử local-only được train từ đầu như ứng viên mới | Baseline cùng protocol |
| Lỗi localization tiny chiếm ưu thế | Đề xuất nhánh loss trên baseline: native vs smooth additive NWD | Cùng head/assignment/aug; ba seed |
| Nhầm màu liên quan augmentation có bằng chứng | Một arm augmentation kiểm soát màu | Native baseline, loss giữ nguyên |
| Thiếu positive rõ ràng | Instrument và thiết kế assignment riêng trước | Không thay loss và assignment cùng lượt |

Nhánh baseline+NWD là **đề xuất mới tách khỏi promotion LUMEN**, chưa được khởi chạy hoặc coi là bước tự động của v0. Nếu chọn nó, ghi rationale/contract trước khi chạy và giữ hệ số hiệu dụng `box_gain*nwd_lambda` đúng code. Không dùng VFL utility cũ chưa sửa hoặc NWD sqrt không làm trơn trên stack server.

## 7. Phase E — Screening ứng viên mới có giới hạn

Chỉ thực hiện khi Phase D chọn được một ứng viên và đặc tả được khóa.

### E1. Khóa giao thức

- Xác định một thay đổi duy nhất, rationale, hyperparameter và metric chính trước train.
- Giữ train_tune/val_seq, resolution1536, batch2, native protocol còn lại; nếu cần đổi thì tạo baseline mới cùng thay đổi đó.
- Khởi tạo từ cùng pretrained, không dùng checkpoint tốt nhất của v0 để so với baseline train mới.
- Xác định seed0/1/2 từ trước, báo đủ các seed; tránh sweep nhiều cấu hình rồi chỉ giữ seed đẹp.
- Dùng output/version riêng và source/config/data/checkpoint hashes.

### E2. Pilot kỹ thuật

- CPU/CUDA forward/backward, empty positives, perfect-match loss, AMP và checkpoint reload.
- Pilot 3 epoch hoặc số step cố định để đo bộ nhớ và tốc độ; pilot không là bằng chứng cải thiện.
- Kiểm tra resume và worker lock; lỗi phải ghi FAILED, không tự bỏ qua.

### E3. Lịch hai GPU

| GPU0 | GPU1 |
|---|---|
| Control seed0 | Candidate seed0 |
| Candidate seed1 | Control seed1 |
| Control seed2 | Candidate seed2 |

Đảo phân công ở seed1 để giảm lệ thuộc thiết bị; không coi đây là loại bỏ mọi nhiễu do workload chia sẻ. Chỉ dùng lại baseline cũ khi code/giao thức hoàn toàn tương thích và việc tái sử dụng được ghi rõ; nếu thay trainer/assignment/aug hoặc sửa lỗi ảnh hưởng baseline, phải train control mới.

**Gate:** giữ tiêu chí đã khóa: tiny AP50 tăng ≥1,0 điểm so baseline và matched control áp dụng cho kiến trúc, overall giảm không quá 0,5 điểm, budget params/latency đạt. Đọc paired seed deltas và độ biến thiên; không lấy mean một mình làm bằng chứng. Đối với loss trên baseline, khóa tiêu chí phù hợp trong contract riêng trước chạy, không vay kết quả v0 để nới ngưỡng.

## 8. Phase F — Confirmation và báo cáo

Chỉ mở khi ứng viên qua screening.

- Khóa kiến trúc/loss/hyperparameter rồi chạy fresh 100 epoch × ba seed cho đối chứng và ứng viên cần thiết.
- Không nối một run30 thành100 rồi so với run100 fresh nếu lịch học khác.
- Profile latency khi GPU có khoảng đo độc quyền hoặc nhãn rõ shared workload; không dùng latency diagnostic hiện tại để xét gate ≤20%.
- Dùng test sau khi freeze; ghi rõ Bosch test đã được xem trong lịch sử. External holdout chỉ sau audit/harmonization.
- Báo mean/std, paired deltas, effect size và CI với hạn chế n=3; bootstrap theo sequence khi có đủ metadata.
- Cập nhật PDF và báo cáo loss nếu implementation thay đổi, giữ bản cũ cùng timestamp.

## 9. Ngân sách, dừng và lịch dự kiến

Learning curves hiện tại ghi 30 epoch khoảng 5,2–10,1 giờ/run trong điều kiện chia sẻ tài nguyên lịch sử. Đây không phải ETA đảm bảo cho ứng viên mới. Sáu run screening tương tự cần khoảng 31–60 GPU-giờ; nếu hai GPU khả dụng ổn định, wall time lý tưởng khoảng 16–30 giờ, cộng eval/pilot và thời gian chờ. Thay batch/resolution hoặc mức tranh chấp có thể làm thay đổi đáng kể.

- Phase A đã hoàn tất phần kiểm tra/tổng hợp.
- Phase B/C: dự toán 1–2 ngày công kỹ thuật; có thể ít hơn nếu dữ liệu sẵn, dài hơn nếu thiếu metadata. Đây không phải lịch tự động đã được đặt.
- Phase D: chốt sau audit, không hứa một kiến trúc chắc chắn cải thiện.
- Phase E/F: có điều kiện; không khởi chạy chỉ để dùng hết GPU.
- Dừng nhánh nếu không có giả thuyết mới hoặc ứng viên không qua gate; không đổi metric/seed/ngưỡng sau khi xem kết quả để tiếp tục sweep vô hạn.

**Việc thực hiện tiếp được ưu tiên:** B1 đọc alpha/beta/params và checkpoint selection, tiếp theo B2 contribution trên mẫu cố định, rồi C1 phân loại lỗi từ các prediction đã lưu. Đây là bước ít tốn GPU nhất nhưng trả lời trực tiếp vì sao thêm Mamba chưa mang lại lợi ích.
