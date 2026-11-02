# Báo cáo dự án TinyLight-Mamba

**Tên dự án:** TinyLight-Mamba  
**Bài toán:** Phát hiện traffic light kích thước rất nhỏ trong ảnh giao thông  
**Nền tảng:** YOLO26 và Mamba-2/SSD  
**Dataset chính:** Bosch BSTLD  
**Phiên bản thiết kế:** v4, cập nhật ngày 2026-08-09  
**Trạng thái được ghi nhận trong báo cáo:** Khung triển khai và mã nguồn thử nghiệm; chưa có bộ kết quả huấn luyện chính thức đủ điều kiện dùng làm bằng chứng khoa học

---

## 1. Tóm tắt

TinyLight-Mamba là một nghiên cứu thực nghiệm có kiểm soát về việc đưa cơ chế Selective State Space vào bài toán phát hiện traffic light rất nhỏ. Mô hình được xây dựng trên YOLO26, trong đó một module duy nhất có tên **Selective-Scan Gate (SSG)** được chèn vào một scale cụ thể của backbone. SSG sử dụng Mamba-2/SSD để xử lý feature map dưới dạng chuỗi, sau đó đưa feature đã xử lý trở lại không gian hai chiều và cộng với feature ban đầu thông qua một channel gate có thể học.

Mục tiêu của dự án không phải chỉ là tăng mAP bằng cách thêm một module có nhiều tham số hơn. Câu hỏi chính là: selective state propagation có thực sự phù hợp với traffic light siêu nhỏ hay không, nên đặt ở scale nào, nên dùng scan strategy nào, lợi ích có đến từ selectivity hay chỉ từ capacity bổ sung, và mô hình có sử dụng context xung quanh vật thể hay không.

Thiết kế nghiên cứu sử dụng Bosch BSTLD làm dataset lõi. Các baseline B0 đến B4 được định nghĩa để tách riêng ảnh hưởng của backbone detector, loại gate, matched capacity và selectivity. Kết quả chính phải được đánh giá theo nhiều seed, phân tầng theo kích thước vật thể và được đối chiếu với các tiêu chí đã đăng ký trước khi chạy thực nghiệm.

Tại thời điểm kiểm tra repository, mã nguồn đã có các thành phần quan trọng như SSG, ba scan strategy, wrapper YOLO26, loader Bosch, các cấu hình baseline và một số module đánh giá bổ sung. Tuy nhiên, dự án chưa có kết quả huấn luyện chính thức đủ đầy. Run `_test_b0` vẫn mang trạng thái `RUNNING`, không có `metrics.json` chính thức trong thư mục kết quả, chưa có báo cáo matched-capacity và chưa có bộ kết quả multi-seed. Vì vậy, chưa thể kết luận SSG cải thiện YOLO26 hoặc đã xác nhận giả thuyết nghiên cứu.

---

## 2. Bối cảnh bài toán

Traffic light detection là một thành phần quan trọng trong hệ thống hỗ trợ lái xe và xe tự hành. Trong ảnh giao thông, traffic light thường nằm xa camera, có kích thước nhỏ, chiếm rất ít pixel và dễ bị lẫn với nền cảnh. Khi đối tượng chỉ có chiều rộng hoặc chiều cao khoảng vài pixel, thông tin hình dạng và màu sắc không còn đầy đủ. Mô hình phải dựa nhiều hơn vào các dấu hiệu yếu trong vùng lân cận, cấu trúc của cột đèn, vị trí trong cảnh và quan hệ không gian với đường giao thông.

Đây là lý do bài toán trong dự án tập trung vào nhóm object có kích thước khoảng **6–20 pixel**. Ở nhóm kích thước này, các thay đổi tưởng như nhỏ trong pipeline có thể ảnh hưởng trực tiếp đến khả năng phát hiện:

- Resize ảnh về độ phân giải thấp có thể làm mất hoàn toàn tín hiệu của vật thể.
- Feature map ở các scale sâu có receptive field rộng hơn nhưng độ phân giải không gian thấp hơn.
- Feature map ở scale nông giữ được chi tiết tốt hơn nhưng context không gian hạn chế hơn.
- Nhiễu ánh sáng, motion blur, occlusion và nền phức tạp làm giảm độ tin cậy của detection.
- Một mức tăng mAP tổng thể có thể che khuất việc mô hình chỉ cải thiện ở các object lớn.

Do đó, dự án không dùng một con số mAP tổng thể làm thước đo duy nhất. Kết quả phải được phân tích theo size bucket, theo điều kiện thí nghiệm và theo các baseline kiểm soát.

---

## 3. Câu hỏi và giả thuyết nghiên cứu

### 3.1. Câu hỏi trung tâm

Selective state-space propagation nên được áp dụng ở scale không gian nào, theo scan strategy nào, và có thực sự khai thác context xung quanh traffic light siêu nhỏ hay chỉ đơn thuần làm tăng capacity của detector?

### 3.2. Các câu hỏi thành phần

| Mã | Câu hỏi | Thí nghiệm trả lời |
|---|---|---|
| RQ1 | SSG phù hợp nhất ở P2, P3, P4 hay P5? | A1 |
| RQ2 | Scan strategy nào phù hợp với feature map hai chiều? | A2 |
| RQ3 | Lợi ích đến từ selectivity hay chỉ từ việc thêm một module? | A3, A4, A7 |
| RQ4 | SSG có thực sự sử dụng context không gian xung quanh object? | A5 |
| RQ5 | Mô hình có tổng quát hóa sang domain khác không? | A6 |

### 3.3. Giả thuyết H0

Giả thuyết trung tâm của dự án gồm ba mệnh đề:

1. SSG cải thiện kết quả trên nhóm Tiny nhiều hơn nhóm Large.
2. Lợi ích của SSG vẫn còn khi so sánh với baseline non-SSM có matched capacity.
3. Lợi ích của SSG lớn hơn khi mô hình được cung cấp đầy đủ context thay vì chỉ nhìn vùng cục bộ hoặc vùng đã bị che context.

Ba mệnh đề này cần ba nhóm bằng chứng khác nhau. Không được dùng gate heatmap để thay thế cho Context Dependency Experiment, cũng không được dùng mAP tổng thể để suy ra lợi ích riêng trên nhóm Tiny.

### 3.4. Tiêu chí định lượng đã đăng ký

Các tiêu chí sau phải được cố định trước khi chạy kết quả chính:

**Tiêu chí (a): lợi ích trên Tiny lớn hơn Large**

```text
Delta mAP50(Tiny) - Delta mAP50(Large) >= 2.0 điểm mAP50
```

Trong đó delta là chênh lệch giữa B3 và B0 trong cùng điều kiện. Kết quả phải nhất quán trên ít nhất hai split của Bosch.

**Tiêu chí (b): kết quả đủ lớn so với biến thiên giữa các seed**

```text
|Delta| > 1.0 x std([Delta_seed0, Delta_seed1, Delta_seed2])
```

**Tiêu chí (c): SSG vượt hai baseline matched-capacity**

B3 phải vượt cả B1 và B2 với biên tối thiểu 1.0 điểm mAP50 trên Bosch. Chênh lệch về số tham số và FLOPs phải nằm trong giới hạn ±5%.

**Tiêu chí (d): lợi ích phụ thuộc vào selectivity**

Khi chuyển từ B3 selective sang B4 non-selective, ít nhất 50% phần cải thiện so với B0 phải biến mất:

```text
[Delta mAP(B3) - Delta mAP(B4)] / Delta mAP(B3) >= 0.50
```

**Tiêu chí (e): lợi ích tăng khi có đầy đủ context**

Mức cải thiện của B3 so với B0 trong điều kiện Full context phải cao hơn điều kiện Context-masked ít nhất 1.0 điểm mAP50. Bằng chứng cho tiêu chí này chỉ được lấy từ A5.

---

## 4. Định vị khoa học

Dự án không đặt claim chính ở việc “kết hợp YOLO26 với Mamba”. Việc ghép hai công nghệ này chỉ là nền tảng kỹ thuật. Nội dung có giá trị của dự án nằm ở thiết kế kiểm chứng nguyên nhân.

Thứ nhất, dự án so sánh SSG với hai baseline cùng vai trò gate/residual: attention-gate và convolution-gate. Cách làm này nhằm trả lời liệu SSM có thực sự cần thiết hay chỉ cần thêm một module xử lý context bất kỳ.

Thứ hai, B3 và B4 được dùng để tách ảnh hưởng của selectivity khỏi ảnh hưởng chung của một SSM. B3 dùng Mamba-2 selective, còn B4 được thiết kế để loại bỏ khả năng input-dependent propagation nhưng giữ capacity tương đương.

Thứ ba, A5 tác động trực tiếp vào lượng context có sẵn trong lúc đánh giá. Đây là kiểm tra cơ chế, không chỉ là suy luận từ việc so sánh hai kiến trúc.

Cách định vị này khác với việc chỉ báo cáo một mô hình mới có mAP cao hơn. Một kết quả âm, chẳng hạn SSG không vượt matched-capacity baseline nhưng cho thấy sự phụ thuộc context rõ ràng, vẫn có giá trị nếu quy trình thực nghiệm đầy đủ và nhất quán.

---

## 5. Kiến trúc hệ thống

### 5.1. Luồng xử lý tổng quát

```text
Ảnh đầu vào
    -> YOLO26 backbone
    -> feature map tại scale Pk
    -> Selective-Scan Gate
    -> YOLO26 neck
    -> YOLO26 detection head
    -> bounding boxes, class và confidence
```

Backbone, neck và head của YOLO26 được giữ nguyên về nguyên tắc. SSG chỉ được chèn vào feature map của một scale được chọn. P2 được bổ sung trong phiên bản v4 vì đây là scale có độ phân giải không gian cao, phù hợp với object nhỏ.

### 5.2. Selective-Scan Gate

SSG nhận feature map dạng `(B, C, H, W)`. Module thực hiện các bước:

1. Chuyển feature map hai chiều thành một hoặc nhiều chuỗi dạng `(B, L, C)`, với `L = H x W`.
2. Xử lý chuỗi bằng một hoặc nhiều Mamba-2 block.
3. Căn chỉnh các chuỗi đa hướng về cùng thứ tự không gian.
4. Gộp các hướng nếu scan strategy sử dụng nhiều hướng.
5. Chuyển chuỗi về feature map dạng `(B, C, H, W)`.
6. Cộng residual thông qua channel gate.

Dạng tổng quát của đầu ra là:

```text
Y = X + sigma(g) * Delta
```

Trong đó `X` là feature map đầu vào, `Delta` là feature sau selective scan và `sigma(g)` là channel gate học được.

### 5.3. Mamba-2/SSD

Engine mặc định của SSG là Mamba-2/SSD. API dự kiến sử dụng `Mamba2` với các tham số chính:

- `d_model`: số channel của feature map.
- `d_state=64`: kích thước state mặc định.
- `d_conv=4`: độ rộng convolution cục bộ.
- `expand=2`: hệ số mở rộng bên trong block.

Việc sử dụng Mamba-2 thay cho Mamba-1 là quyết định của phiên bản v4. Mamba-1/Mamba-3 chỉ nằm trong hướng ablation mở rộng, chưa phải phạm vi kết quả lõi hiện tại.

### 5.4. Scan strategy

Ba strategy đã được định nghĩa:

| Strategy | Mô tả | Số hướng |
|---|---|---:|
| `row_major` | Duyệt từ trái sang phải, từ trên xuống dưới | 1 |
| `bidirectional` | Duyệt row-major và hướng đảo ngược | 2 |
| `cross_scan` | Duyệt theo hai trục và hai chiều | 4 |

Sau khi xử lý, các chuỗi phải được đưa về cùng thứ tự row-major trước khi gộp. Đây là điều kiện cần để thông tin của mỗi vị trí không bị ghép sai với vị trí không gian khác.

### 5.5. Các baseline

| Model | Mô tả | Vai trò |
|---|---|---|
| B0 | YOLO26 gốc | Baseline detector |
| B1 | Attention-gate | Baseline non-SSM cùng vai trò gate |
| B2 | Plain convolution gate | Baseline non-SSM cùng vai trò gate |
| B3 | SSG với Mamba-2 selective | Model nghiên cứu chính |
| B4 | SSG ở chế độ non-selective | Kiểm tra vai trò selectivity |

B1 và B2 không được coi là matched-capacity chỉ dựa trên tên module. Phải có kết quả kiểm tra số tham số và FLOPs tại đúng scale, đúng input shape và đúng cấu hình.

---

## 6. Dataset và xử lý dữ liệu

### 6.1. Bosch BSTLD

Bosch BSTLD là dataset lõi duy nhất cho giai đoạn P0-P1. Dataset thứ hai chưa được xác định và chỉ được dùng cho A6 khi có dữ liệu phù hợp. DTLD không phải điều kiện bắt buộc của P0-P1.

Loader trong repository hỗ trợ format Bosch gốc và một số format annotation khác. Các class được chuẩn hóa thành bốn nhóm:

```text
0: off
1: green
2: red
3: yellow
```

Các biến thể label như `GreenLeft`, `GreenRight`, `RedStraight` được ánh xạ về class màu tương ứng.

### 6.2. Size bucket

Size bucket được xác định theo diện tích bounding box, không phải theo cạnh dài nhất:

| Bucket | Khoảng diện tích |
|---|---:|
| Tiny | `[0, 256)` px² |
| Small | `[256, 1024)` px² |
| Medium | `[1024, 9216)` px² |
| Large | `[9216, inf)` px² |

Định nghĩa này là một phần của research contract và không được thay đổi sau khi bắt đầu chạy kết quả chính.

### 6.3. Sequence-level split và leakage

Ảnh Bosch có thể thuộc cùng một sequence hoặc cùng một đoạn ghi hình. Việc chia dữ liệu theo từng ảnh riêng lẻ có thể đưa các frame gần như giống nhau vào cả train và test, làm kết quả cao giả tạo. Vì vậy pipeline yêu cầu trích xuất `sequence_id`, chia theo sequence và chạy leakage check trước khi training.

### 6.4. Resolution

Resolution là yếu tố đặc biệt quan trọng trong bài toán này. Ảnh Bosch có thể có kích thước gốc khoảng 1280×720. Nếu resize về 640, một object 6 pixel có thể chỉ còn khoảng 3 pixel trong input. Cấu hình nghiên cứu đề xuất image size từ 960 trở lên, lý tưởng là 1280.

Repository có hai cấu hình cần phân biệt:

- `configs/base.yaml` và `configs/dataset/bosch.yaml` đặt `image_size: 1280`.
- Run thử `_test_b0` dùng `imgsz: 640`, `epochs: 1`, `batch: 2`.

Run thử ở 640 không thể đại diện cho kết quả chính ở cấu hình 1280.

---

## 7. Thiết kế thực nghiệm

### 7.1. A1: Scale ablation

SSG được đánh giá lần lượt tại P2, P3, P4 và P5. P2 được đưa vào từ phiên bản v4 vì đây là scale dành cho small-object feature. A1 ban đầu là pilot một seed để chọn scale có triển vọng, sau đó scale được chọn phải được chạy lại multi-seed nếu dùng làm bằng chứng chính.

### 7.2. A2: Scan strategy ablation

Tại scale đã chọn, so sánh:

- `row_major`.
- `bidirectional`.
- `cross_scan`.

Mục tiêu là xác định cách truyền thông tin không gian phù hợp hơn, không chỉ so sánh số lượng hướng.

### 7.3. A3 và A4: Matched-capacity comparison

A3/A4 so sánh B3 với B1 và B2. Trước khi chạy, `param_flop_check.py` phải xác nhận:

- Số tham số nằm trong ±5%.
- FLOPs nằm trong ±5%.
- Input shape và scale là như nhau.
- Kết quả kiểm tra được lưu vào `results/param_flop_report.json`.

Nếu chưa có báo cáo này, số liệu so sánh không được dùng để kết luận SSG tốt hơn do cơ chế, vì chênh lệch có thể chỉ đến từ capacity.

### 7.4. A7: Selective và non-selective

A7 so sánh B3 với B4. Đây là thí nghiệm khó về mặt implementation vì B4 phải loại bỏ selectivity nhưng không được thay bằng một module khác có capacity không tương đương. Cơ chế non-selective hiện cần được xác minh kỹ trước khi kết quả được sử dụng.

### 7.5. A5: Context Dependency Experiment

A5 là thí nghiệm quan trọng nhất đối với claim về context. Ba điều kiện cần được giữ nhất quán:

- **Full:** giữ nguyên ảnh.
- **Local-crop:** chỉ giữ vùng cục bộ quanh object rồi đưa về kích thước đánh giá.
- **Context-masked:** giữ object nhưng che phần context bằng cùng một giá trị fill.

Mục tiêu là kiểm tra sự thay đổi kết quả khi lượng context thay đổi. Heatmap của `sigma(g)` chỉ có vai trò minh họa, không được dùng thay cho A5.

### 7.6. A6: Cross-domain evaluation

A6 đánh giá mô hình train trên Bosch và test zero-shot trên dataset thứ hai. Hiện mục này bị chặn do dataset test thứ hai chưa có. Không được trình bày A6 như một kết quả đã hoàn tất.

### 7.7. Đánh giá bổ sung

Sau các ablation lõi, dự án có kế hoạch bổ sung:

- Kiểm định thống kê.
- Error analysis theo nhóm FP/FN.
- Failure case gallery.
- Phân tích độ phức tạp lý thuyết.
- Calibration và ECE.
- Phân tích occlusion nếu annotation có metadata phù hợp.
- Gate statistics và feature visualization.
- PR curve và F1.

Robustness benchmark, sensitivity theo `d_state`/`expand`, fine-grained tiny bucket và gate placement đang nằm trong nhóm cần được duyệt riêng theo `CHANGELOG_RESEARCH.md`.

---

## 8. Chỉ số đánh giá và thống kê

Các chỉ số chính gồm:

- mAP50.
- mAP50-95.
- Precision.
- Recall.
- F1.
- mAP theo Tiny, Small, Medium và Large.
- Số tham số.
- FLOPs.
- Latency và FPS.
- Peak GPU memory.

Mọi con số dùng làm bằng chứng chính phải có tối thiểu ba seed. Kết quả cần báo cáo mean, standard deviation và 95% confidence interval dùng t-distribution vì cỡ mẫu nhỏ. Paired t-test và Wilcoxon signed-rank test là thông tin bổ sung. Cohen’s d và khoảng tin cậy là phần quan trọng hơn p-value khi `n=3`.

Nguồn chính thức của số liệu phải là `metrics.json` và các file aggregate tương ứng. Log text chỉ dùng để theo dõi tiến trình hoặc chẩn đoán lỗi, không được dùng làm nguồn cuối cùng cho bảng kết quả.

---

## 9. Tình trạng repository tại thời điểm báo cáo

### 9.1. Thành phần đã có trong mã nguồn

Repository hiện chứa các nhóm thành phần sau:

- Module SSG tại `src/tinylight_mamba/modules/ssg.py`.
- Scan strategy tại `src/tinylight_mamba/modules/scan_order.py`.
- Channel gate tại `src/tinylight_mamba/modules/gate_utils.py`.
- Attention gate và convolution gate cho B1/B2.
- Wrapper YOLO26 hỗ trợ các scale P2/P3/P4/P5.
- Bosch dataset loader.
- Size bucket, context transform và sequence split.
- Script chuẩn bị Bosch, kiểm tra leakage và aggregate result.
- Module thống kê, error analysis, failure gallery và complexity analysis.
- Các file cấu hình B0 đến B4.
- Notebook Colab cho baseline và A1 scale sweep.

### 9.2. Các file cấu hình chính

`configs/base.yaml` đặt các giá trị thiết kế quan trọng:

```yaml
model:
  scan_strategy: row_major
  d_state: 64
  d_conv: 4
  expand: 2
dataset:
  name: bosch
  image_size: 1280
train:
  epochs: 100
```

`configs/dataset/bosch.yaml` định nghĩa Bosch là dataset có bốn class `off`, `green`, `red`, `yellow` và đặt image size là 1280.

### 9.3. Bằng chứng chạy thử hiện có

Run `_test_b0` có file tham số Ultralytics với các thiết lập:

| Tham số | Giá trị |
|---|---:|
| Model | `yolo26n.pt` |
| Epochs | 1 |
| Batch | 2 |
| Image size | 640 |
| Seed | 0 |
| Pretrained | true |
| Validation | true |

Run này tạo ra một số artifact trực quan như ảnh batch training và label preview. Tuy nhiên `results/_test_b0/status.json` vẫn ghi:

```json
{"status": "RUNNING", "run_id": "_test_b0"}
```

Chưa có `metrics.json` chính thức tương ứng để trích mAP, precision hoặc recall. Vì vậy đây chỉ là bằng chứng của một lần chạy thử hoặc trạng thái pipeline, không phải kết quả baseline B0 đã hoàn tất.

### 9.4. Notebook A1

Notebook `nb_a1_scale.ipynb` chứa code dự kiến để:

- Cài Mamba-2.
- Định nghĩa SSG và các baseline.
- Chèn gate ở P2/P3/P4/P5.
- Train 100 epoch với image size 1280.
- Lưu mAP50 cho từng scale.

Notebook này mô tả quy trình chạy nhưng không cung cấp bộ output đã lưu trong repository. Các dòng code in `mAP50` không phải số liệu đã quan sát. Không được đưa chúng vào bảng kết quả nếu chưa có output, checkpoint, config resolved và `metrics.json` tương ứng.

---

## 10. Những điểm cần kiểm tra trước khi kết luận

### 10.1. B4 chưa đủ cơ sở để dùng làm bằng chứng

Trong `ssg.py`, hàm `_apply_non_selective_patch` hiện freeze tham số và bọc forward bằng `torch.no_grad()`. Cách này ngăn cập nhật gradient, nhưng chưa tự động chứng minh rằng các thành phần input-dependent của Mamba-2 đã được thay thế bằng dynamics cố định. Cần xác định rõ cơ chế non-selective trước khi dùng B4 để kết luận về selectivity.

### 10.2. Logic áp dụng gate trong wrapper cần xác minh

`YOLO26WithGate` sử dụng biến `_gate_applied` trong hook và thay đổi biến này khi chuyển giữa train/eval. Cần chạy test end-to-end để chứng minh gate thực sự được áp dụng đúng trong cả train và eval. Nếu train và eval có hành vi khác nhau ngoài chủ đích, kết quả sẽ không còn phản ánh cùng một kiến trúc.

### 10.3. Cấu trúc annotation phải khớp dữ liệu thật

Loader Bosch hỗ trợ đường dẫn annotation theo nhiều format, nhưng dữ liệu trong repository có cả thư mục `bstld-DatasetNinja`. Cần chạy kiểm tra số lượng ảnh, số lượng annotation và số mẫu có label trước khi train. Không nên suy ra dataset đã sẵn sàng chỉ từ việc thư mục tồn tại.

### 10.4. Resolution của run thử chưa phù hợp cấu hình nghiên cứu

Run thử dùng 640 trong khi cấu hình nghiên cứu đặt 1280. Sự khác biệt này ảnh hưởng trực tiếp đến object 6–20 pixel. Kết quả 640 chỉ nên dùng để kiểm tra pipeline, không dùng so sánh với kết quả nghiên cứu ở 1280.

### 10.5. Chưa có matched-capacity report

File `results/param_flop_report.json` chưa có trong repository tại thời điểm kiểm tra. B1 và B2 vì vậy chưa đủ điều kiện làm baseline đối chứng khoa học cho B3.

---

## 11. Các trạng thái cần phân biệt

### Code-Done

Một thành phần đạt Code-Done khi:

- Code chạy không lỗi.
- Unit test và integration test liên quan đã pass.
- Output đúng schema.
- Có thể chạy trên dummy data hoặc một batch thử nghiệm.

### Research-Done

Một thí nghiệm chỉ đạt Research-Done khi ngoài Code-Done còn có:

- Đủ số seed theo research contract.
- Có config và provenance đầy đủ.
- Có matched-capacity report nếu thí nghiệm yêu cầu.
- Có số liệu được lưu trong `metrics.json`.
- Đã đối chiếu với tiêu chí pre-registered.
- Không có job lỗi bị bỏ qua hoặc bị loại khỏi log.

Tại thời điểm báo cáo, repository đang ở giai đoạn tiền thực nghiệm. Không có ablation lõi nào được xác nhận Research-Done.

---

## 12. Lộ trình thực hiện tiếp theo

### Giai đoạn 1: Hoàn thiện hạ tầng

1. Xác nhận GPU, CUDA, PyTorch, Ultralytics và Mamba-2.
2. Chạy unit test trên logic thuần Python.
3. Chạy integration test trên dummy data.
4. Chạy leakage check trên Bosch.
5. Xác nhận annotation loader đọc đúng ảnh và bounding box.

### Giai đoạn 2: Xác nhận baseline

1. Chạy B0 ở resolution từ 960 hoặc 1280.
2. Đảm bảo trạng thái job chuyển từ `RUNNING` sang `SUCCESS` sau khi evaluation ghi xong metrics.
3. Kiểm tra schema `metrics.json`.
4. Chạy lại B0 với ba seed.
5. Lưu config resolved, metrics, status và provenance.

### Giai đoạn 3: Xác nhận các module đối chứng

1. Hoàn thiện B1 và B2.
2. Chạy `param_flop_check.py` tại scale cụ thể.
3. Chỉ tiếp tục khi cả hai baseline nằm trong ±5% so với B3.
4. Xác minh B3 forward và gradient.
5. Hoàn thiện cơ chế B4 non-selective.

### Giai đoạn 4: Chạy ablation lõi

1. Chạy A1 pilot trên P2/P3/P4/P5.
2. Chọn scale theo tiêu chí đã định trước, không chọn theo một seed đẹp nhất.
3. Chạy A3, A4 và A7 với ba seed.
4. Chạy kiểm định thống kê.
5. Thực hiện error analysis và failure gallery.

### Giai đoạn 5: Kiểm chứng context và tổng quát hóa

1. Chạy A2 tại scale đã chốt.
2. Chạy A5 với Full, Local-crop và Context-masked.
3. Đánh giá theo size bucket.
4. Bổ sung dataset test thứ hai.
5. Chạy A6 theo hướng Bosch train và dataset mới test zero-shot.

### Giai đoạn 6: Tổng hợp báo cáo cuối

1. Aggregate toàn bộ kết quả đủ seed.
2. Kiểm tra provenance của từng con số.
3. Đối chiếu lần cuối với tiêu chí (a)–(e).
4. Viết kết luận theo dữ liệu thực tế.
5. Tách rõ kết quả được support, kết quả không được support và vấn đề chưa thể kết luận.

---

## 13. Kết luận hiện tại

TinyLight-Mamba đã có một hướng nghiên cứu rõ ràng: dùng một SSG dựa trên Mamba-2 để kiểm tra vai trò của selective state propagation trong phát hiện traffic light rất nhỏ trên YOLO26. Thiết kế v4 đã thu hẹp phạm vi về một dataset lõi, bổ sung P2, chuyển engine mặc định sang Mamba-2 và đặt trọng tâm vào matched-capacity comparison cùng Context Dependency Experiment.

Điểm mạnh của dự án nằm ở cách đặt câu hỏi và cách kiểm soát biến số. Dự án không chỉ hỏi mô hình nào có mAP cao hơn mà hỏi vì sao một cơ chế có thể có tác dụng. Việc giữ nguyên backbone/neck, sử dụng baseline cùng vai trò, phân tích theo size bucket và yêu cầu multi-seed giúp giảm nguy cơ diễn giải sai kết quả.

Tuy nhiên, ở thời điểm lập báo cáo, dự án chưa có bằng chứng thực nghiệm cuối cùng. Code đã có nhiều thành phần quan trọng, nhưng code chạy được chưa đồng nghĩa với research result hợp lệ. Cần hoàn thiện pipeline, xác minh B4, kiểm tra wrapper, chạy baseline với resolution phù hợp, tạo matched-capacity report và thực hiện đầy đủ các ablation trước khi đưa ra kết luận về hiệu quả của SSG.

Kết luận phù hợp nhất ở giai đoạn hiện tại là:

> TinyLight-Mamba đã hoàn thành phần định nghĩa bài toán, thiết kế nghiên cứu và một phần hạ tầng triển khai. Dự án chưa hoàn thành giai đoạn chứng minh thực nghiệm, do chưa có bộ metrics chính thức và chưa đạt các điều kiện multi-seed, matched-capacity và context evaluation.

---

## 14. Tài liệu và đường dẫn tham chiếu

- `CONTEXT.md`: trạng thái và các quyết định đã chốt của dự án.
- `PROJECT_SPEC.md`: nguyên tắc nghiên cứu, research contract và Definition of Done.
- `ContextMamba_Research_Plan_Final.md`: câu hỏi nghiên cứu, giả thuyết và tiêu chí định lượng.
- `TinyLight_Mamba_Implementation_Plan.md`: đặc tả triển khai, schema kết quả và lộ trình kỹ thuật.
- `RESEARCH_REVIEW_v4.md`: lý do chuyển sang Bosch-only, P2 và Mamba-2.
- `CHANGELOG_RESEARCH.md`: lịch sử thay đổi research contract và các mục đang chờ duyệt.
- `tinylight-mamba/src/tinylight_mamba/modules/ssg.py`: implementation SSG.
- `tinylight-mamba/src/tinylight_mamba/modules/scan_order.py`: ba scan strategy.
- `tinylight-mamba/src/tinylight_mamba/models/yolo26_wrapper.py`: cơ chế tích hợp gate vào YOLO26.
- `tinylight-mamba/src/tinylight_mamba/data/bosch_dataset.py`: loader Bosch BSTLD.
- `tinylight-mamba/configs/base.yaml`: cấu hình mặc định của nghiên cứu.
- `tinylight-mamba/configs/dataset/bosch.yaml`: cấu hình dataset Bosch.
- `tinylight-mamba/results/_test_b0/status.json`: trạng thái run thử tại thời điểm kiểm tra.
- `tinylight-mamba/runs/detect/results/_test_b0/args.yaml`: tham số của run thử B0.
- `tinylight-mamba/nb_a1_scale.ipynb`: notebook dự kiến cho A1 scale sweep.
