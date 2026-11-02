# Kế hoạch LUMEN-Mamba

## 1. Mục tiêu và phạm vi

Mục tiêu là tăng class-aware tiny AP50/AP75 và giảm nhầm trạng thái đèn trong giới hạn compute đo được. Không bảo đảm vượt baseline. Nghiên cứu độc lập với preregistration cũ; thay đổi contract cũ không được thực hiện ngầm. Input RGB tĩnh, Bosch 4 class off/green/red/yellow; không temporal, không cần event camera.

Vấn đề cần phân biệt: thiếu pixels, thiếu positive assignment, sai localization, nhầm màu/off, context gây shortcut. Không dùng thêm module để giải quyết mọi lỗi cùng lúc. Tăng resolution đã cải thiện overall nhưng chưa cải thiện tiny rõ; full Mamba random-init là confound lớn.

## 2. Kiến trúc ứng viên v0

Base thí nghiệm nhân quả: YOLO26n pretrained và pipeline đang dùng. YOLOv10n/12n là external baselines; port sang base khác chỉ sau khi giả thuyết có tín hiệu. Không dùng test xếp hạng để chọn base/recipe.

Luồng: ảnh → backbone pretrained → F3/F4/F5 → neck/head hiện hành. Một adapter tại F3 nhận đồng thời F3 và F4. Không thêm P2 head ở v0.

- Local: L = DWConv3x3(F3); giữ F3 nguyên qua identity residual. Local branch học correction, không thay toàn bộ feature.
- Context: U = Conv1x1(F4) với hidden=64; scan theo hàng và cột, hai hướng mỗi trục, reset state mỗi hàng/cột. Mỗi sequence chỉ dài W4 hoặc H4, không nối các ảnh/row thành một sequence. Mamba-2 shared weights ở v0; d_state=16, expand=2, headdim=8 cần smoke với phiên bản được pin.
- Chiếu context về C3 rồi bilinear resize đúng H3,W3. Không suy luận stride chỉ từ tên layer; lấy feature map và kiểm tra cấu trúc thật.
- G = sigmoid(Conv1x1([L,C,abs(L-C)])); đầu ra từng vị trí/channel. F3' = F3 + alpha*G*C + beta*L, alpha,beta=0.01 ban đầu, có ablation gate hằng số và bỏ local correction.
- Không gọi G là uncertainty calibrated. Muốn claim uncertainty phải thêm validation calibration riêng, chứng minh G giảm khi context bị nhiễu.
- Giao tiếp hai scale, bảo toàn chi tiết trên đường identity là giả thuyết; context có thể làm FP tăng và sẽ bị loại nếu gate không giúp.

Ở input 1536 vuông, stride8 là 192² token và stride16 là 96². Bốn hướng coarse tương đương 4×9216 token-pass, so với 4×36864 ở fine. Đây chỉ là số token, chưa gồm projection/activation/bandwidth; không tuyên bố giảm latency 4x. Axial scan một block chưa truyền toàn cục mọi cặp pixel; cần hai block tuần tự nếu muốn mở phạm vi, chỉ thử khi v0 pass.

Budgets đề xuất: ≤10% params tăng cho ứng viên, so với matched controls ±5% params của adapter; latency tăng ≤20% đo GPU độc quyền, batch1, cùng dtype/resolution. Đây là contract nhánh mới, không phải nới ±5% contract cũ. Nếu vượt: hidden32, ít hướng hoặc loại module; không thay ngưỡng sau khi thấy kết quả.

## 3. Loss theo từng bước

L0 giữ nguyên criterion detector và assignment. Kiểm tra loss thực sự nằm trong model sau trainer rebuild và cả head branch nếu có. Không giả định YOLO26 có DFL giống YOLOv8; chỉ giữ term mà version thật đang dùng.

L1 optional: L = L_native + lambda * sum(q_i*r_i*(1-exp(-d_i/C)))/max(sum(q_i*r_i),eps).

Với positive i, box ở pixel xywh sau letterbox: d² = dx²+dy²+(dw²+dh²)/4; tính d=sqrt(d²+eps)-sqrt(eps) để gradient hữu hạn ở box trùng. C=12.8 cố định là điểm bắt đầu từ NWD, chưa chắc tối ưu Bosch. r_i=clamp(16/sqrt(w_gt*h_gt),0.5,2), detach; q_i là target quality hiện hành, detach. Chỉ positive, empty batch trả zero differentiable. Thử lambda=0.1 rồi 0.3 trên val, không thay IoU metric và không thay assigner cùng lượt.

L2 optional khi confusion off có bằng chứng: class reweight nhẹ tính từ TRAIN (clip [0.5,2]), đối chứng sampling-only; không bật focal/VFL/reweight cùng lúc. HSV hue mạnh có thể đổi nhãn trạng thái: audit augmentation và giữ hue nhẹ/0 cho arm kiểm chứng; không viết rule phân loại chỉ theo màu.

Nếu thiếu positives: instrument số positive/GT theo bucket trước; assignment experiment riêng, cần giữ one-to-one/one-to-many contract. Không triển khai custom assignment trước khi L0 và kiến trúc pass.

## 4. Phase và task nhỏ

### P0 — khóa bằng chứng và dữ liệu (0.5–1 ngày kỹ thuật)
- [x] Tạo thư mục độc lập, ledger và giả thuyết.
- [ ] Đọc toàn văn các paper trực tiếp về traffic light, LGHVSS; lập bảng module/ablation/license/reproduction, tìm prior art của gate.
- [ ] Audit Bosch split bằng bag/sequence; hash manifest, label map, source code, env và checkpoint.
- [ ] Audit lỗi baseline: FP/FN, off confusion, size histogram sau letterbox, positive/GT, brightness thực đo.
- [ ] Do test Bosch đã xem nhiều lần: đóng băng phát triển trên val, ghi test reused là benchmark tham khảo; chọn external holdout chưa xem cho xác nhận generalization.
Output: evidence ledger + data_contract.json + diagnostic report. Gate: labels/splits pass, không đo score lỗi.

### P1 — thiết kế thành module có kiểm chứng (1–2 ngày)
- [x] Prototype context gate và loss độc lập.
- [ ] CPU tensor tests rồi CUDA Mamba2 forward/backward, AMP, odd dimensions, batch1/2, no NaN.
- [ ] Implement adapter bằng subclass trainer/model trong thư mục mới; chèn sau backbone xây dựng, trước optimizer creation. Không sửa global registry/monkeypatch xuyên dự án.
- [ ] Assert optimizer chứa tất cả parameter adapter; lưu config, module version, state dict.
- [ ] Checkpoint reload cho output tương đương, fuse/export không làm mất adapter; predict phải dùng loader riêng.
- [ ] Baseline with adapter disabled phải tương đương base cùng weights/input.
Gate: gradient nonzero, persistence pass, 50 batch CUDA ổn định. CPU fallback không được dán nhãn Mamba.

### P2 — smoke và profile (0.5–1 ngày + GPU)
- [ ] Overfit 16–32 ảnh gồm off/yellow và tiny, verify giảm loss và recall tăng.
- [ ] Smoke 1 epoch mọi arm; batch/VRAM đo peak_allocated và reserved.
- [ ] Benchmark 50 warmup +200 iterations, cuda synchronize, median/p95, end-to-end preprocessing/NMS tách rõ.
- [ ] Pin dependency từ server env chạy được, không upgrade env đang train Mamba seed1/2.
Gate: không OOM, budget pass, không có silent fallback hoặc gate mất.

### P3 — screening kiến trúc, 30 epochs seed0 (GPU time phải đo từ P2)
A0 base; A1 local correction; A2 coarse CNN + gate; A3 coarse axial Mamba + gate; A4 A3 gate hằng; A5 coarse attention + gate matched budget. Dùng cùng pretrained, split, batch effective, optimizer, aug, head. So A3 vs A2/A5 để quy tác dụng SSM; A3 vs A4 để quy gate. Local/context-only là ablation bổ sung nếu tín hiệu tồn tại.
- [ ] Chạy từng cặp trên GPU0/1, output run_id riêng; không chạy lại SUCCESS.
- [ ] Không mở sweep hàng chục module; test chưa được gọi.
- [ ] Promotion: tiny AP50 ≥ +1.0 điểm trên val so A0 và matched control, overall giảm không quá 0.5 điểm, params/latency pass. Ngưỡng nhánh mới phải freeze trước chạy.
- [ ] Thêm seed1 xác nhận screening trước chốt winner; nếu không vượt noise, stop/ghi negative result.

### P4 — loss và augmentation có đối chứng
- [ ] Winner L0 vs L1(lambda0.1), chỉ mở lambda0.3 nếu stability tốt; so với base+L1 để kiểm interaction.
- [ ] Audit hue/off; chỉ một augmentation arm có giả thuyết từ P0.
- [ ] Nếu loss không thắng, giữ native. Không ép gộp vào tên model.
Gate: gains vượt seed noise, per-class off không hy sinh red/yellow đáng kể; báo mọi arm.

### P5 — chứng minh cơ chế và chống shortcut
- [ ] Inference full/local-only/context-masked/context swapped; mask dựa GT chỉ dùng diagnostic, không sản phẩm.
- [ ] Giữ region đèn, thay surrounding với control cùng kích thước/năng lượng; ghi đây là distribution shift, không suy causal tuyệt đối.
- [ ] Đo AP và prediction drift, gate distribution, gradient local/context; heatmap chỉ bổ trợ.
- [ ] Đối chứng MambaOut-style CNN, permutation context, no gate. Không gọi CNN là nonselective SSM; nếu thử nonselective cần SSM implementation đúng riêng.
Gate: nếu context tăng shortcut và gate không giảm, loại gate/nhánh context, công bố negative finding.

### P6 — confirmation 100 epochs × seeds0,1,2
- [ ] Base, matched CNN, winner, loss winner chỉ khi khác: 9–12 runs; fresh initialization từ cùng pretrained, không chọn seed đẹp.
- [ ] Freeze architecture/loss/threshold trước test; eval once per checkpoint, lưu prediction và hash.
- [ ] Report mean/std, paired seed deltas, CI và effect size; n=3 không dựa p đơn độc. Bootstrap theo bag/sequence, không ảnh gần nhau giả độc lập; với ít bag phải nêu CI yếu.
- [ ] External LISA/S2TLD chỉ sau class harmonization; LISA không có off nên báo shared 3-class riêng, không biến missing class thành AP=0.
- [ ] So YOLOv10/12 với cùng train budget; SAHI là baseline accuracy/latency riêng. Distillation chỉ phase mở rộng, dùng teacher train-only, không chạy đồng thời kiến trúc/loss để tránh confound.
Gate: không claim SOTA nếu protocol khác paper, không claim novel nếu prior art chưa hoàn tất.

### P7 — đóng gói server và báo cáo
- [ ] scripts/train.py, evaluate.py, profile.py, export.py; CLI strict, manifest và resume từ last checkpoint đúng optimizer/scheduler.
- [ ] scheduler hai worker atomic claim, check active PID + free VRAM, không xoá failed output; failure reason/state và checkpoint giữ lại.
- [ ] Kết quả nằm experiments/lumen_mamba/results, không ghi vào results/sweeps hiện hành.
- [ ] README lệnh thực thi đã kiểm; checksum artifact, dependency lock, regression smoke.

## 5. Kế hoạch code còn lại

`data/contracts.py`: manifest/hash/label checks; `models/detector.py`: adapter trainer; `models/loader.py`: reload/predict; `losses/criterion.py`: native+NWD hook; `diagnostics/positives.py`: assignment tracing; `evaluation/context.py`: controlled perturbations; `evaluation/aggregate.py`: paired stats; `scripts/queue.py`: resume-safe scheduler. Chưa có các file này trong prototype, không được coi folder hiện tại là server-ready detector.

## 6. Chi phí và stop rule

Ước lượng bằng pilot: T = tổng(epochs × thời gian epoch của arm)+eval/profile. Hai GPU chỉ gần chia đôi khi không chia sẻ workload và cân bằng job. Lịch sử Mamba-T ~29h/100ep không phải ETA adapter. Giai đoạn kỹ thuật khoảng 4–7 ngày tùy lỗi tích hợp; thời gian GPU chưa xác định. Dừng sau P3 nếu SSM không vượt matched CNN; một model tốt có thể bỏ Mamba. Không thêm super-resolution sinh chi tiết đèn giả, multi-module kitchen sink hoặc temporal khi không có dữ liệu/contract.


## Implementation update
Trainer/model/loss/native evaluator/profile and shared-scorer launcher now implemented. CPU synthetic training, checkpoint reload and inference passed. Some earlier unchecked tasks remain deliberately open: full-size pilot, matched controls, context interventions and dataset manifests. README is the current implementation contract.
