# Thử nghiệm loss YOLO26n + smooth NWD 0.1

Khởi chạy 2026-11-05 14:01:59 +07 trên server sol1. Đây là nhánh thử nghiệm loss độc lập, không phải bước nâng cấp kiến trúc đã chứng minh hiệu quả.

- Model: YOLO26n pretrained, backend baseline, không adapter.
- Loss: native + AdditiveNWD với nwd_lambda=0.1; giữ nguyên triển khai smooth NWD hiện có trong lumen_mamba. Áp dụng cả one2many và one2one.
- Dữ liệu: Bosch data_tune.yaml; train_tune / validation theo split hiện có; không mở test.
- Giao thức: 1536 px, batch 2, 30 epoch, workers 0, seeds 0/1/2.
- GPU 0: seed 0 rồi seed 2. GPU 1: seed 1.
- Đối chứng: baseline native cùng giao thức đã hoàn tất. So sánh shared scorer validation, đặc biệt ap_by_bucket_cls.tiny và mAP50; không trộn native metric.
- Không suy ra NWD hữu ích từ việc tiled inference cải thiện. Đây là kiểm thử giả thuyết riêng; chưa có kết quả train của nhánh này.

## Kiểm chứng và lưu vết

GPU AMP synthetic forward/backward đã PASS: loss/gradient hữu hạn, cả hai nhánh bbox loss được wrap bằng AdditiveNWD. Kiểm tra này không thay thế kết quả train thật.

Server root: `/mnt/data8tb/huydq/projects/tinylight-mamba/experiments/lumen_loss_v1`.
Logs và PID: `results/launch_20261105/launch.json`, `gpu0.log`, `gpu1.log`, từng file `.train.log`/`.eval.log`. Bản chụp source trước khi chạy: `source.tar.gz`.

Worker tự đánh giá validation bằng scorer chung sau từng run. Khi thất bại worker dừng và ghi failed_jobs.log; không tự ghi đè hay train lại run có manifest. Kiểm tra checkpoint/log trước khi tiếp tục.

## Kết quả 06/11/2026
Đã hoàn tất cả ba seed và shared validation scorer. Tiny AP50=52.22±0.29%, mAP50=61.41±0.52%; thấp hơn baseline trung bình0.26pp và1.04pp. Không promote100epoch hoặc tự tăng lambda. Xem reports/lumen_progress_20261106/SUMMARY.md trong project local.
