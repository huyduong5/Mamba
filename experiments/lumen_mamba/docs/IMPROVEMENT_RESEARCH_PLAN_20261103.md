# Kế hoạch cải thiện TinyLight/LUMEN từ paper và bằng chứng thực nghiệm

**Ngày:** 03/11/2026. **Trạng thái:** đề xuất nghiên cứu cụ thể, chưa triển khai model v1 hoặc mở đợt train mới trong phiên này.

**Định hướng:** ưu tiên chi tiết của đèn nhỏ và chất lượng tín hiệu huấn luyện; chỉ giữ context Mamba nếu đo được lợi ích vượt đối chứng. Tên làm việc của ứng viên là **LUMEN-Detail**. Đây là tên nội bộ, không phải tuyên bố novelty hoặc model đã tốt hơn.

Kế hoạch này bổ sung thiết kế có nguồn paper cho [kế hoạch audit trước đó](NEXT_PHASE_PLAN_20261103.md). Giữ nguyên kết quả và stop rule của v0; không sửa hồi tố ngưỡng để coi v0 thành công. Danh mục 16 nguồn, mức đọc và giới hạn nằm tại [PAPER_LEDGER](../../../reports/lumen_research_20261103/PAPER_LEDGER.md).

## 1. Điểm xuất phát: vấn đề nào đã biết, vấn đề nào chỉ là giả thuyết?

### Bằng chứng đã có

| Recipe, 3 seed | Tiny class-aware AP50 | mAP50 |
|---|---:|---:|
| YOLO26n native | 52,48 ± 1,23% | 62,45 ± 0,43% |
| CNN adapter v0 | 52,33 ± 1,21% | 62,11 ± 0,68% |
| Mamba adapter v0 | 50,95 ± 1,17% | 61,42 ± 0,51% |

Tắt context Mamba khi inference có delta Tiny AP50 −0,06/−0,49/+0,76 điểm theo seed0/1/2; trung bình +0,07. Cả 18 diagnostic hoàn tất. Những số này không chứng minh gate chết, không chứng minh Mamba không học và không tương đương ablation train lại.

[Nguồn screening](../../../reports/lumen_progress_20261103/screening_snapshot.json); [nguồn diagnostic](../../../reports/lumen_progress_20261103/diagnostic_summary.json).

### Giả thuyết cần phân biệt

- **H1 — Thiếu chi tiết:** đường feature hiện tại chưa bảo toàn đủ tín hiệu nhỏ/màu ở F3. Cần histogram kích thước và lỗi theo scale; chưa xác nhận.
- **H2 — Context không được khai thác hiệu quả:** feature scale, vị trí chèn, scan hoặc gradient khiến correction ít hữu ích. Cần norm, gradient và paired ablation; AP gần nhau chưa đủ.
- **H3 — Supervision không phù hợp tiny:** thiếu positive, nhiễu box hoặc mismatch giữa loss/metric. Cần positive/GT và label audit.
- **H4 — Lỗi trạng thái do dữ liệu/augmentation:** phải có confusion và ví dụ theo quy tắc chọn; không mặc định hue là nguyên nhân.

Không gọi cả bốn là “nguyên nhân đã phát hiện”.

## 2. Kết hợp kiến thức từ paper theo vấn đề

| Vấn đề | Nguồn | Điều kế thừa | Thay đổi dự kiến trong dự án |
|---|---|---|---|
| Giữ chi tiết trước khi giảm resolution | [SPD-Conv](https://arxiv.org/abs/2208.03641), [traffic-light feature fusion](https://www.sciencedirect.com/science/article/pii/S2307187723000676) | Bảo toàn cấu trúc lân cận, đưa thêm feature sớm | Nhánh phụ F2→F3 bằng space-to-depth; không thay backbone pretrained ngay |
| Phân biệt lợi ích local với SSM | [Mamba-YOLO](https://arxiv.org/html/2406.05835v1), [MambaOut](https://arxiv.org/abs/2405.07992) | Local pathway và đối chứng bỏ SSM | Detail-only, matched CNN và Mamba dùng cùng giao diện |
| Giữ lân cận khi scan | [LocalMamba](https://arxiv.org/html/2403.09338v1) | Thứ tự token có ảnh hưởng | Chỉ nghiên cứu scan khác sau khi detail path có ích; không gọi reset-window là tái lập LocalMamba |
| Lệch không gian khi fusion | [DySample](https://openaccess.thecvf.com/content/ICCV2023/html/Liu_Learning_to_Upsample_by_Learning_to_Sample_ICCV_2023_paper.html) | Sampling theo nội dung | Arm thay riêng upsampler F4→F3 khi có bằng chứng alignment |
| Thiếu positive cho tiny | [RFLA](https://arxiv.org/abs/2208.08738), [NWD-RKA](https://arxiv.org/abs/2206.13996) | Xem assignment là một phần bài toán | Instrument trước; một arm assignment riêng nếu cần |
| Định vị nhạy với vài pixel | [NWD](https://arxiv.org/abs/2110.13389) | Khoảng cách hình học bổ sung | Smooth additive NWD, native loss giữ nguyên; không thay metric |
| Thiếu effective resolution | [SAHI](https://arxiv.org/abs/2202.06934) | Slice và merge prediction | Baseline inference trước khi tăng độ phức tạp model |
| Prior art trực tiếp cho traffic/Mamba | [MHS-VIT](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0325962), [LGHVSS](https://doi.org/10.1016/j.dsp.2026.106086), [HDMamba](https://arxiv.org/html/2609.23061v1) | Kiểm tra fusion, vị trí module và trade-off | Không ghép toàn bộ module của các bài; cần factorial ablation và kiểm novelty |

**Điểm cần sửa trong tư duy thiết kế:** “thêm context rộng hơn” không bảo đảm giúp đèn vài pixel. Đó là suy luận từ kết quả v0 và hướng khảo sát, chưa phải định luật chung. Không thể lấy mức tăng trên VisDrone hoặc AI-TOD làm mức tăng kỳ vọng trên Bosch.

## 3. Ứng viên kiến trúc: LUMEN-Detail

### 3.1. Phạm vi thay đổi tối thiểu

Giữ YOLO26n pretrained, neck/head native và label map. Tạo adapter mới tại đường skip F3, bổ sung đầu vào F2. Không thêm P2 detection head ở lượt đầu, không thay toàn bộ backbone và không dùng Mamba từ random init cho toàn mạng.

```mermaid
flowchart LR
 I[RGB] --> B[YOLO26n pretrained backbone]
 B --> F2[F2 stride 4]
 B --> F3[F3 stride 8]
 B --> F4[F4 stride 16]
 F2 --> D[Space-to-depth 2 / projection / local conv]
 F4 --> C[Optional matched CNN or Mamba context]
 C --> U[Resize or optional alignment]
 F3 --> A[Residual adapter]
 D --> A
 U --> A
 A --> N[Native neck]
 N --> H[Native head]
```

Đường F4/F5 và các nhánh neck khác vẫn tồn tại; sơ đồ chỉ biểu diễn luồng mới cần thử. Index node phải suy từ graph thực tế và assertion channel/stride, không đoán F2 bằng tên layer.

### 3.2. Nhánh chi tiết D

Với F2 có stride4 và F3 stride8:

\[
D=P_o\left(\operatorname{SiLU}\left(DWConv_{3\times3}\left(P_i(\operatorname{S2D}_2(F_2))\right)\right)\right).
\]

`S2D_2` là pixel-unshuffle, đổi \([B,C_2,H/4,W/4]\) thành \([B,4C_2,H/8,W/8]\). `P_i` giảm kênh về hidden32, `P_o` trả về số kênh F3. Hidden32 là lựa chọn khởi đầu được khóa trước train, không phải số tối ưu đã đo.

Ở input1536, F2 có lưới384² và F3 là192². Không scan Mamba trực tiếp trên F2 ở ứng viên đầu tiên. Rearrangement giữ các mẫu feature đầu vào, nhưng projection có thể nén mất thông tin; không gọi nhánh này là “khôi phục chi tiết” hay “lossless hoàn toàn”.

Arm detail-only:

\[
F'_3=F_3+\beta D,\qquad\beta_{init}=0.01.
\]

Giữ beta như tham số scalar học được để tương thích tinh thần residual v0. Chưa thêm norm/gate/loss phụ ở arm đầu để biết tác dụng của đường detail.

### 3.3. Đối chứng cần thiết cho nhánh detail

- A0: baseline, không adapter.
- A1: local-only từ F3, có số params gần A2; kiểm tra lợi ích đơn thuần từ convolution thêm.
- A2: detail-only từ F2 bằng S2D như trên.

So A2−A1 kiểm tra lợi ích thông tin scale sớm thay vì chỉ thêm capacity. Matching phải thực hiện trên tham số trainable của adapter, chênh lệch ≤5%; không thêm tham số chết chỉ để đạt số đếm. FLOPs/latency vẫn báo riêng vì cùng params không đồng nghĩa cùng chi phí.

Nhánh này cần sửa adapter API/graph save list, nằm ngoài interface v0 F3/F4; phải version riêng. Đây là đề xuất thay đổi có chủ đích được ghi trong changelog, không sửa model hiện hành âm thầm.

### 3.4. Context chỉ là giai đoạn sau

Nếu A2 có tín hiệu vượt A0/A1, thêm context vào **cùng nền detail**:

\[
C=\operatorname{Resize}\left(P_c(M(P_4(F_4)))\right),
\]

\[
G=\sigma(Conv_{1\times1}([D,C,|D-C|])),
\quad F'_3=F_3+\beta D+\alpha G\odot C.
\]

Arm A3 dùng context CNN; A4 dùng Mamba2 axial hiện tại. Giữ cùng upsampler bilinear, head, loss, init alpha/beta và protocol. Chọn độ rộng CNN trước khi đọc validation để match adapter params; không mặc định hidden bằng nhau đã matched.

Nếu A4 không thắng A3, giữ CNN hoặc detail-only. Không bắt buộc model cuối có Mamba vì tên đề tài. Nếu A4 thắng ổn định, mới mở một trong hai nhánh:

- **Scan arm:** sửa riêng cách scan theo lân cận; giữ các thành phần khác. Nếu reset state theo window, ghi đây là biến thể đề xuất khác LocalMamba; kiểm padding, masking, reverse và inverse permutation.
- **Alignment arm:** đổi riêng bilinear sang DySample hoặc một bản alignment được định nghĩa rõ; giữ mixer cố định. Không đồng thời thêm scan mới và upsampler mới.

Chỉ chọn một nhánh theo audit. Giới hạn một ứng viên bổ sung, không quét hàng chục tổ hợp.

### 3.5. Điểm mới có thể nghiên cứu, chưa thể tuyên bố

Câu hỏi có giá trị là: **đưa thông tin chi tiết sớm vào residual skip có giúp context trở nên hữu ích cho đèn nhỏ mà không làm mất tín hiệu trạng thái?** Đo tương tác detail×context bằng factorial design trên seed ghép cặp, không chỉ so model cuối với baseline.

Prior art đã có local/global, space-to-depth, gating và Mamba. Novelty nếu có phải nằm ở cơ chế được mô tả chính xác và bằng chứng tác dụng riêng trong protocol traffic light; cần audit full text/code thêm trước claim. Nếu nghiên cứu cho kết quả âm tính có kiểm chứng, vẫn phải giữ và báo cáo.

## 4. Loss: giữ nền ổn định, thử riêng sau kiến trúc

### L0 — mặc định

Ở implementation hiện tại `reg_max=1`:

\[
L_r=7.5L_{CIoU,r}+0.5L_{BCE,r}+1.5L_{L1,r}.
\]

Hai nhánh E2E và lịch mixing giữ native. Không thêm DFL bằng tên gọi khi head đang dùng L1; không bật VFL utility chưa sửa; không tự sửa đường detach one-to-one.

### L1 — chỉ khi lỗi localization tạo động cơ rõ

Giữ AdditiveNWD đã làm trơn của LUMEN:

\[
L_r=7.5(L_{CIoU,r}+\lambda_NL_{NWD,r})+0.5L_{BCE,r}+1.5L_{L1,r}.
\]

Thử duy nhất \(\lambda_N=0.1\) đầu tiên; hệ số hiệu dụng trong box là0.75 trước branch/batch scaling. Scale12.8 pixel, weights size clip[0.5,2], chuẩn hóa tổng quality×size weight như code đã kiểm tra. Không thay C theo GT hoặc đổi assignment cùng lượt. Perfect-match/backward, zero-positive và AMP phải pass trên stack server.

Ma trận 2×2 cần có baseline/native, baseline/NWD, architecture/native, architecture/NWD để biết interaction. Chỉ dùng lại các ô cũ nếu protocol/code tương thích và được ghi rõ. Không suy ra loss có ích cho baseline chỉ từ kết quả trên architecture.

### L2 — assignment hoặc classification là nhánh khác

Nếu positive thiếu rõ ràng, nghiên cứu một thay đổi TAL trước, giữ box loss native. Cần đọc đầy đủ RFLA/RKA và thiết kế tương thích one-to-many/one-to-one; không port trực tiếp từ abstract. Trong code hiện tại candidate region cho GT nhỏ đã được mở rộng theo stride; phải đo residual problem trước khi đề xuất “thêm mở rộng” như một cải tiến mới.

Nếu nhầm trạng thái là lỗi chính, ưu tiên audit augmentation trước VFL/class weighting. Thử `hsv_h=0` như **một arm** nếu ảnh kiểm tra cho thấy đổi hue làm hỏng thông tin; giữ saturation/value và các biến khác nguyên để phân lập tác dụng. Không dựa vào màu đơn thuần để phân loại off.

NWD không mặc định có lợi: ablation loss của [HDMamba, mục4.5.7](https://arxiv.org/html/2609.23061v1) cũng cho một trường hợp CIoU tốt hơn. Đây là lý do bắt buộc đối chứng, không phải lý do loại NWD khỏi mọi bài toán.

## 5. Baseline độ phân giải trước khi thiết kế thêm module

### SAHI diagnostic trên baseline hiện có

- Dùng ba checkpoint baseline đã train; không retrain ở bước này.
- Khóa một cấu hình tiles, ví dụ cạnh640 pixel gốc, overlap20%, resized tile về input chuẩn; kiểm kích thước ảnh thực trước khi chốt và ghi toàn bộ cấu hình.
- Giữ thêm full-image prediction nếu protocol định trước; merge class-aware cố định, không chọn NMS/threshold bằng test.
- Đo Tiny AP50/AP75, AP từng lớp, số FP và latency end-to-end gồm đọc ảnh, tiles, model và merge.
- Có đối chứng full-image dưới cùng wrapper để phát hiện sai mapping tọa độ/NMS.

Nếu slicing giúp nhiều nhưng latency vượt ngân sách, nó là baseline accuracy hoặc công cụ gợi ý nút thắt scale, không phải winner triển khai. Một kết quả tốt của SAHI cũng chưa chứng minh S2D feature path sẽ tốt: một cách tăng effective resolution đầu vào, cách kia thay truyền feature.

Không thêm P2 head ngay: P2/offpath đã có lịch sử thử chưa giữ qua val. Muốn thử lại phải chỉ rõ khác biệt implementation và nguyên nhân kỳ vọng mới, không đổi tên để lặp thí nghiệm cũ.

## 6. Phase thực hiện và đầu ra

### Phase 0 — Khóa phiên bản và prior art

- [x] Tổng hợp kết quả9 train +18 diagnostic và tìm16 nguồn sơ cấp liên quan.
- [x] Phân biệt paper đã đọc phương pháp với nguồn mới ở mức abstract.
- [ ] Audit license/commit trước khi dùng code ngoài.
- [ ] Lập bảng so sánh chính xác equations/graph với MHS-VIT, LGHVSS, LocalMamba, HDMamba.
- [ ] Freeze `contract_v1.json`: split, metric, seed, budget, candidate order, stop rule.

**Đầu ra:** source ledger, contract, changelog. **Gate:** không có claim chưa đủ nguồn; code v0 không bị đổi.

### Phase 1 — Audit cơ chế và dữ liệu

- [ ] Đọc alpha/beta, adapter params, optimizer groups và checkpoint selection của mọi seed.
- [ ] Đo contribution norms/gate saturation trên ảnh có manifest cố định.
- [ ] Đo gradient trên batch TRAIN cố định, clone model, không optimizer.step.
- [ ] Phân loại lỗi từ predictions hiện có; confusion và histogram GT theo scale.
- [ ] Đo positive/GT và audit augment/label/split theo sequence.

**Đầu ra:** `mechanism_audit.json`, `error_taxonomy.csv`, `assignment_audit.json`. **Gate:** chọn ưu tiên H1/H2/H3/H4 với bằng chứng; nếu phát hiện bug phải sửa/tái lập baseline trước nghiên cứu mới.

### Phase 2 — Baseline slicing và pilot thiết kế

- [ ] Triển khai SAHI evaluation riêng, kiểm round-trip tọa độ và duplicate merge.
- [ ] Chạy full vs tiled qua cả ba seed, validation duy nhất.
- [ ] Đếm params/FLOPs/activation cho A1/A2 trước train; pilot forward/backward với1536/batch2.
- [ ] Dùng runtime GPU độc quyền cho latency nếu có; nếu không thì đánh dấu shared, không xét gate latency từ số đó.

**Đầu ra:** resolution baseline và resource feasibility. **Gate:** A2 nằm trong budget; nếu vượt, giảm hidden một lần theo quy tắc khóa sẵn trước khi xem AP, không nới budget.

### Phase 3 — Detail ablation

- [ ] Cài A1 local-only và A2 F2-detail; unit test shape, zero-residual equivalence, optimizer inclusion, reload và graph insertion.
- [ ] Chạy A1/A2 mỗi loại30ep ×3 seed. A0 cũ chỉ dùng lại khi trainer/recipe không đổi; nếu thay đổi ảnh hưởng A0 thì rerun3 seed.
- [ ] Đánh giá shared scorer, paired deltas và lớp/bucket; checkpoint selection giữ native như đối chứng.
- [ ] Báo mọi seed kể cả xấu/lỗi; không chọn winner bằng test.

**Đầu ra:** 6 run mới, hoặc9 nếu cần refresh baseline. **Gate:** detail phải vượt baseline và local control theo metric đã khóa; nếu không, dừng nhánh kiến trúc này.

### Phase 4 — Context có đối chứng

Chỉ mở khi Phase3 qua gate.

- [ ] Cài A3 detail+matched CNN và A4 detail+Mamba2.
- [ ] Train30ep ×3 seed/arm, cùng pretrained, detail implementation và native loss.
- [ ] Tính context gain trên cùng detail nền; kiểm intervention và gradient.
- [ ] Nếu Mamba không vượt CNN, không mở scan sweep; chọn CNN/detail-only hoặc dừng.
- [ ] Nếu qua, chọn tối đa một arm scan hoặc alignment; thêm3 run và báo prior-art khác biệt.

**Đầu ra:** 6 run, tùy điều kiện thêm3. **Gate:** tiêu chí hiệu quả và budget, không ép giữ Mamba.

### Phase 5 — Loss hoặc augmentation

- [ ] Chọn đúng một nhánh từ audit: NWD, augmentation hoặc assignment.
- [ ] Với NWD dùng2×2, giữ lambda0.1; không tự mở0.3 vì GPU trống.
- [ ] Với augmentation thay một biến; với assignment giữ native loss và bảo toàn E2E contract.
- [ ] Phân tích interaction, không coi tổng các gains riêng lẻ là gain của tổ hợp.

**Đầu ra:** đối chứng có cùng protocol; số run phụ thuộc các ô đã có. **Gate:** không suy giảm red/yellow vượt tolerance khóa trước và cải thiện đủ ổn định; nếu không, giữ native recipe.

### Phase 6 — Confirmation

- [ ] Freeze winner rồi fresh100ep ×3 seed cho baseline, matched control và winner cần thiết.
- [ ] Không resume30→100 để so với fresh100 khi schedule khác.
- [ ] Đánh giá test sau khi freeze; ghi rõ test Bosch đã từng được xem trong lịch sử.
- [ ] External LISA/S2TLD sau audit, chỉ so lớp chung phù hợp; không tính lớp off thiếu của LISA thành AP0.
- [ ] Bootstrap theo sequence khi metadata đủ, báo hạn chế nếu ít bag; không dùng n=3 làm bằng chứng thống kê mạnh một mình.

### Phase 7 — Đóng gói và cập nhật báo cáo

- [ ] Export/checkpoint reload, params/latency và reproducibility manifest.
- [ ] Update kết quả, README, PDF phương pháp và loss nếu code thực thay đổi.
- [ ] Giữ kết quả âm tính v0, các arm thất bại và audit artifacts.

## 7. Gate quyết định và giới hạn tìm kiếm

Giữ gate kiến trúc cũ: mean tiny AP50 ≥+1,0 điểm phần trăm so baseline và matched control, overall giảm không quá0,5 điểm; params tổng tăng≤10%, matched adapter±5%, latency tăng≤20% đo trong điều kiện so sánh được. Bổ sung nhìn paired seed signs/CI và per-class; không dùng một số mean để bỏ qua biến thiên.

Đối với arm không có context, matched control là local-only phù hợp. Với arm Mamba, matched control là CNN có cùng detail path. Không match toàn model bằng cách thêm tham số không dùng.

Giới hạn trước confirmation: tối đa2 ứng viên detail; tối đa2 context arms sau gate; tối đa1 scan/alignment arm và1 loss/augmentation/assignment nhánh có điều kiện. Không chạy tích Descartes mọi module/hyperparameter. Nếu budget không đạt thì báo loại vì chi phí, không chỉnh budget sau khi xem AP.

Mọi ngưỡng bổ sung cho một nhánh mới phải được ghi trong contract trước khi chạy; những ngưỡng hiện tại không được hiểu là đã chứng minh model v1 đạt.

## 8. Kế hoạch code trong folder riêng

Các file bên dưới là **dự kiến, chưa tồn tại như implementation hoàn chỉnh**:

```text
experiments/lumen_detail_v1/
  README.md
  contracts/contract_v1.json
  configs/{baseline,local_only,detail_only,detail_cnn,detail_mamba}.json
  src/lumen_detail/
    graph_adapter.py       # lấy F2/F3/F4, assertion graph/stride
    detail_path.py         # pixel-unshuffle/projection/local conv
    context_mixers.py      # CNN/Mamba cùng interface
    model.py               # subclass, checkpoint compatibility
    trainer.py             # init/optimizer/resume provenance
    losses.py              # native trước; reuse smooth NWD khi tới phase
    diagnostics.py         # norms/gates/gradient/positive counts
    tiled_inference.py     # coordinate mapping + merge
  scripts/{train,evaluate,aggregate,queue}.py
  tests/
  results/
```

Không copy model cũ rồi đổi tên mà thiếu config version. Việc zeroing adapter khi test phải cho output tương đương baseline trong tolerance phù hợp. Khi có pretrained mapping, lưu tên keys được nạp/bỏ qua, không chỉ in số tensor trùng.

Scheduler hai GPU: mỗi GPU một train job, atomic claim, lock và check PID; trạng thái WAITING/RUNNING/SUCCESS/FAILED. VRAM dư không đồng nghĩa compute rảnh; giữ workload PAR. Không sửa global environment hoặc nâng cấp package server tự động.

## 9. Lịch hai GPU và ngân sách

Cho một cặp control/candidate mới:

| Lượt | GPU0 | GPU1 |
|---|---|---|
| 1 | Control seed0 | Candidate seed0 |
| 2 | Candidate seed1 | Control seed1 |
| 3 | Control seed2 | Candidate seed2 |

Ghi thời gian thực từng epoch, không cố tăng batch nếu cần giữ protocol. Hai GPU thường hữu ích nhất cho hai arm độc lập; DDP không tự động là lựa chọn công bằng hơn khi batch/schedule thay đổi.

Từ các run đã có,30ep mất khoảng5,2–10,1 giờ/run với workload chia sẻ. Sáu run tương tự là31–61 GPU-giờ, wall time lý tưởng16–31 giờ trên hai GPU, chưa gồm pilot/chờ/eval. Đây chỉ là phép ngoại suy lịch sử; phải đo pilot v1 trước ETA. Kế hoạch toàn bộ có nhiều gate nên không cam kết chạy hết mọi phase.

Dự toán công sức kỹ thuật: audit/contract1–2 ngày, implementation detail/tests1–2 ngày, analysis sau mỗi block0,5 ngày. Thời gian train tính riêng; không phải lịch tự động đã được đặt.

## 10. Ưu tiên thực hiện ngay sau khi chuyển sang coding

1. Hoàn tất Phase1 để biết lỗi chính và xác minh gradient/contribution.
2. Làm SAHI full-vs-tiled baseline với budget cố định, dùng checkpoint đã có.
3. Nếu hướng chi tiết được hỗ trợ, cài **A1/A2** trước; giữ native loss.
4. Chỉ thêm context Mamba sau khi detail-only qua gate; chỉ thêm loss sau khi kiến trúc được chốt.

Kết quả mong muốn là một recipe tốt hơn có thể giải thích và tái lập. Không có paper hoặc tổ hợp module nào bảo đảm một model “hoàn hảo”; điều cần bảo đảm là mỗi thay đổi có đối chứng, số liệu truy nguồn và điểm dừng rõ ràng.
