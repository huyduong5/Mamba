# Evidence ledger — 01/11/2026

Đây là khảo sát có mục tiêu, không phải tuyên bố đã đọc mọi paper trên Internet. Đã truy cập full HTML Mamba-YOLO, LocalMamba, YOLOv12; các nguồn khác ở mức abstract/trang paper trừ khi ghi khác. Những số COCO/VisDrone không chuyển thành kỳ vọng Bosch. Chưa xác minh đầy đủ các paper mới 2026 và chưa đủ để khẳng định novelty.

| Nguồn sơ cấp | Điều có thể dùng | Quyết định và giới hạn |
|---|---|---|
| [Mamba-YOLO](https://arxiv.org/html/2406.05835v1), 2024 | ODSS, LocalSpatial và ResGated kết hợp local với SSM | Giữ local pathway; không thay backbone pretrained bằng random init chỉ để thêm Mamba. Phiên bản paper cần ghi rõ vì abstract/title các phiên bản khác nhau. |
| [LocalMamba](https://arxiv.org/html/2403.09338v1), 2024 | Window scan giảm khoảng cách token lân cận; chọn scan theo layer | Đối chứng window/axial; không coi axial hay window tự nó là novelty. |
| [Mamba-2 / SSD](https://arxiv.org/abs/2405.21060), 2024 | Engine selective SSM hiệu quả | Dùng engine thật; tốc độ 2–8x trong paper không phải đảm bảo tốc độ detector. |
| [MambaOut](https://arxiv.org/abs/2405.07992), CVPR 2025 | Gated CNN là đối chứng quan trọng để tách tác dụng SSM | Bắt buộc matched CNN; lợi ích detection không tự suy ra từ classification. |
| [NWD](https://arxiv.org/abs/2110.13389), 2021 | Khoảng cách Gaussian giảm nhạy cảm dịch chuyển box nhỏ | Chỉ thử loss bổ sung; không thay metric AP hoặc mặc định cải thiện vì AS-NWD hiện có đã thất bại. |
| [NWD-RKA](https://arxiv.org/abs/2206.13996), 2022 | Tiny object có vấn đề assignment và label noise | Đo số positive trước khi đổi loss. Kết quả anchor-based không chuyển nguyên xi sang YOLO end-to-end. |
| [SAHI](https://arxiv.org/abs/2202.06934), 2022 | Tiling tăng effective resolution | Baseline cạnh tranh có báo tổng latency và duplicate merging; không gọi là kiến trúc mới. |
| [YOLOv10](https://papers.neurips.cc/paper_files/paper/2024/file/c34ddd05eb089991f06f3c5dc36836e0-Paper-Conference.pdf), 2024 | End-to-end detection và assignment | Baseline mạnh đã có trên Bosch; khi đổi assignment phải kiểm tra cả nhánh huấn luyện. |
| [YOLOv12](https://arxiv.org/html/2502.12524v1), 2025 | Area attention và R-ELAN | Baseline attention thực tế; chọn base bằng val mới, không chọn theo test đã xem. |
| [Traffic Light Detection by Integrating Feature Fusion and Attention](https://www.mdpi.com/2079-9292/12/17/3727), 2023 | Liên quan trực tiếp Bosch, fusion/attention | Search xác định nguồn; full page bị 429, chưa dùng chi tiết kiến trúc làm bằng chứng. |
| [Learning deep feature fusion for traffic light detection](https://www.sciencedirect.com/science/article/pii/S2307187723001293), 2023 | Kết hợp feature cho traffic light | Đã đọc metadata/abstract; score công bố không so trực tiếp do khác split/protocol. |

## Bằng chứng trong repo ưu tiên hơn suy đoán từ paper

Đọc `docs/RESULTS.md`, `docs/PROJECT_BRIEF.md`, `results/sol1_20261031/REPORT.md`. YOLOv10n tiny AP50 0.6103; YOLO12n 0.6078; YOLO26n1536 0.5850; Mamba-T seed0 0.3822. Đây là test đã quan sát, không dùng chọn biến thể mới. P2 offpath, GMSPPF, các loss đã không được giữ qua val gate. Gate/loss từng không vào model thật; cần test persistence và gradient. B1–B4 legacy không chứng minh selective propagation.

LGHVSS và Persistence có PDF local nhưng chưa đọc kỹ toàn văn trong phiên này; không trình bày đóng góp của chúng như đã được xác minh. Persistence dùng event camera, không chuyển topology loss sang RGB tĩnh nếu thiếu giả thuyết/nhãn phù hợp.

## Research gap có điều kiện

Đề xuất kiểm chứng: local feature xác định đèn và màu, context coarse giúp nhận dạng cấu trúc xung quanh, reliability gate giảm ảnh hưởng context không phù hợp. Cần tìm tiếp các cụm “context gated traffic light”, “dual path local global Mamba”, “uncertainty gated fusion small object”, “counterfactual context detection” và đối chiếu equations/code trước khi viết claim first/novel. Novelty ứng viên nằm ở cơ chế giao tiếp + kiểm chứng robustness ngữ cảnh cho traffic lights, không ở phép cộng CNN+Mamba.

## Cập nhật 03/11/2026 — khảo sát phục vụ v1

Xem [ledger16 nguồn mới](../../../reports/lumen_research_20261103/PAPER_LEDGER.md) và [kế hoạch cải thiện](IMPROVEMENT_RESEARCH_PLAN_20261103.md). Đã đọc phương pháp/experimental setup MHS-VIT từ PLOS và các phần liên quan của LocalMamba/HDMamba HTML; đọc các bảng ablation LGHVSS từ PDF local. Không claim đã tái lập paper.

Correction cho entry “Learning deep feature fusion for traffic light detection”: nguồn đúng https://www.sciencedirect.com/science/article/pii/S2307187723000676, DOI10.1016/j.jer.2023.100066; journal issue March2024. Link PII cũ trong bảng phía trên không nên dùng cho tiêu đề này.

Đã có prior art Mamba cho đèn tín hiệu và fusion local/global. Novelty của v1 chưa xác định. LUMEN-v0 hoàn tất3 seed nhưng không qua promotion gate; đề xuất detail-first là nhánh mới có điều kiện, không đổi diễn giải kết quả âm tính v0.
