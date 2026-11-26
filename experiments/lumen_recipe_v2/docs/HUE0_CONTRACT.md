# Hue-only ablation — frozen 2026-11-07 before train

Diagnostic TRAIN32 đạt shared mAP50 98.8851%, mAP50–95 85.5766%. Model fit được tập nhỏ; không chứng minh generalization, không tính vào mục tiêu80% độc lập.

Giả thuyết mới: bỏ perturbation hue có thể giúp giữ tín hiệu trạng thái. Audit hiện có chưa chứng minh hue gây lỗi. Đây là phép thử thăm dò một yếu tố, không chọn vì biết kết quả.

- Native YOLO26n, pretrained gốc; không dùng checkpoint memorize.
- Mỗi seed0/1/2 đọc toàn bộ args.yaml baseline cùng seed; chỉ thay hsv_h0.015→0.0 và đường output/device.
- Giữ30epochs/1536/batch2, augmentation saturation/value/mosaic còn nguyên, cùng trainer/loss/selection.
- Train4374, validation719; không dùng test. Hash YAML và baseline args lưu manifest. GPU1 chạy seeds0→1→2; không tranh VRAM GPU0.
- Shared scorer: Tiny class-aware AP50 và overall mAP50; secondary mAP50–95, AP red/yellow/off/green, paired delta từng seed.
- Gate sang confirmation: mean tiny tăng≥1pp, overall giảm≤0.5pp, mean red/yellow mỗi lớp giảm≤1pp, ít nhất2/3seed tiny tăng. Nếu không đạt, không tự chạy100epochs/sweep tiếp.
- Không tự suy ra thành công từ một seed hay điểm TRAIN32. Không dùng n=3 làm bằng chứng thống kê mạnh.
- Worker dừng khi lỗi; đánh giá sau từng run; không ghi đè run cũ.
