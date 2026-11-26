# Recipe v2 — kế hoạch thực hiện có điều kiện

Mục tiêu nghiên cứu: hướng tới mAP50 ≥80% trên dữ liệu độc lập; không cam kết đạt. mAP50–95 và Tiny class-aware AP50 phải được báo cùng. Test Bosch đã từng được xem trong lịch sử, không xem là holdout hoàn toàn mới.

## Phase 1 — Audit
- [x] Cài kiểm tra nhãn, path overlap, exact SHA256 overlap giữa train_tune và val_seq.
- [x] Cài thống kê số đối tượng theo lớp và kích thước gốc.
- [x] Audit thực tế PASS các kiểm tra đã cài; không path/SHA256 overlap hoặc lỗi label.
- [ ] Kiểm metadata sequence và near-duplicate; SHA256 không thay thế được hai kiểm tra này.
- [ ] Phân loại lỗi prediction: định vị, bỏ sót, nhầm trạng thái. Khóa confidence/IoU dùng cho chẩn đoán và báo độ nhạy với threshold; không gọi confusion là AP.

## Phase 2 — Kiểm khả năng ghi nhớ
- [x] Cài chọn deterministic 32 ảnh chỉ từ TRAIN, phủ bốn lớp.
- [x] Cài YOLO26n pretrained native, 1536/b2/100ep/seed0, bỏ augmentation ngẫu nhiên, giữ AMP; thử nghiệm riêng.
- [x] Hoàn thành train và shared scorer TRAIN32: mAP50 98.89%, mAP50–95 85.58%; không phải validation độc lập.
- [ ] Kiểm learning curve, prediction và assignment nếu không fit tốt.

`val` trong YAML diagnostic trỏ cùng train32 để đo khả năng ghi nhớ. Điểm cao ở đây KHÔNG tính vào mục tiêu 80% độc lập, KHÔNG chọn model benchmark, KHÔNG nạp checkpoint diagnostic làm pretrained cho lượt đối chứng tiếp theo. Phải luôn ghi TRAIN-ONLY.

## Phase 3 — Recipe có đối chứng
- [ ] Từ audit chọn đúng một giả thuyết: crop/sampling hoặc augmentation màu, không thay đồng thời mọi thứ.
- [ ] Khóa config, nguồn dữ liệu, seed, budget, tiêu chí trước chạy; không biến một kết quả validation thành chứng minh nguyên nhân.
- [ ] Pilot tính đúng và tài nguyên; chạy control/candidate cùng lịch30ep.
- [ ] Nếu có tín hiệu, đủ3seed để đo paired delta; giữ cả run giảm.
- [ ] Không tự mở NWD lambda sweep hoặc nâng adapter thất bại lên100ep.

## Phase 4 — Teacher và distillation có điều kiện
- [ ] Pilot model pretrained lớn hơn nếu recipe nhỏ vẫn bị giới hạn; ghi chi phí.
- [ ] Teacher phải vượt đối chứng trên validation trước khi distill.
- [ ] Pseudo-label/distillation chỉ lấy train hoặc nguồn bổ sung đã audit, không dùng nhãn val/test.

## Phase 5 — Confirmation và báo cáo
- [ ] Freeze recipe; chạy fresh100ep3seed cùng đối chứng nếu qua screening.
- [ ] Đánh giá độc lập sau freeze; báo lịch sử sử dụng test, mean/sample std, AP từng lớp, Tiny AP và latency có điều kiện đo rõ ràng.

## Lịch hiện tại
GPU0 thiếu VRAM cho run an toàn lúc kiểm tra (khoảng1.7GB trống); GPU1 khoảng10GB trống. Worker diagnostic chạy GPU1 sau audit và đợi free VRAM≥8GB. Không can thiệp workload khác; không tự mở full-data training trước khi đọc diagnostic/audit.

Ngày07/11: mở thăm dò hue-only theo HUE0_CONTRACT.md; audit near-duplicate, sequence và phân loại lỗi vẫn chưa hoàn tất. Chưa kết luận hue là nguyên nhân.
