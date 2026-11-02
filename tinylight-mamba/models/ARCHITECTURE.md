# Kiến trúc bốn model ứng viên

Baseline giữ lại là B0 YOLO26n (khoảng 2.54M). Small và medium đã cao. Chỗ cần nhích là đèn tiny. Bốn folder dưới đây là bốn thí nghiệm tách nhau, không phải một hybrid 3.05M.

Cổng thắng: tham số trong ±5% so với B0, và tiny AP50 (conf=0.001, full test) cao hơn B0 ít nhất 2.0 điểm. `best.pt` phải có key `tinylight`. Ultralytics dựng lại mạng từ YAML lúc `train()`, nên `TinyLightTrainer.get_model` gắn gate lại sau bước đó.

## Luồng chung

```mermaid
flowchart LR
  img[Anh 1280] --> stem[Stem Conv]
  stem --> p2[P2 stride 4]
  p2 --> p3[P3 stride 8]
  p3 --> p4[P4 stride 16]
  p4 --> p5[P5 stride 32]
  p5 --> sppf[SPPF]
  sppf --> neck[PAFPN]
  neck --> det[Detect]
```

Chỉ một nhánh phụ được bật trong mỗi run.

## offpath_p2

Paper: ScopeMamba-YOLO. Scan nằm trên nhánh phụ, cổng khởi tạo gần 0, không cộng thẳng vào luồng conv khi g còn nhỏ.

File: `models/offpath_p2/config.yaml`. Backbone `yolo26n-p2`. Một `SelectiveScanGate` sau block P2 (index 2, 64 kênh).

```mermaid
flowchart LR
  p2in[P2 features] --> c3[C3k2]
  c3 --> ssg[SSG row_major]
  c3 --> add((+))
  ssg --> gate["sigmoid g init -4"]
  gate --> add
  add --> p3[tiep tuc P3]
```

`y = x + sigmoid(g) * delta`. `delta` là scan một hướng. Đối chứng không train lại: `yolo26n-p2` không gate, peak mAP50 0.615.

## shallow_lgh

Paper: LGHVSS tầng nông và Mamba-YOLO SS2D. Hai scale, bốn hướng, không neck, không GMSPPF.

File: `models/shallow_lgh/config.yaml`.

```mermaid
flowchart TB
  p2[P2] --> s2[SSG cross_scan]
  s2 --> p3[P3]
  p3 --> s3[SSG cross_scan]
  s3 --> rest[P4 P5 SPPF Detect]
```

Không chạy chung với `offpath_p2`.

## gmsppf

Paper: LGHVSS GMSPPF. Chỉ `DynamicRF` (pool 5, 9, 13, trộn softmax, conv 1x1) đứng trước SPPF trên YOLO26n. Không có SSG.

File: `models/gmsppf/config.yaml`.

```mermaid
flowchart LR
  p5[P5] --> drf[DynamicRF]
  drf --> sppf[SPPF]
  sppf --> head[PAFPN Detect]
```

Proj 1x1 trên 256 kênh nhân 4 nhánh khoảng 0.26M tham số, dễ vượt ±5%. Nếu vượt, run vẫn ghi số nhưng không được gọi là thắng.

## sevss_neck

Paper: LGHVSS VSS ở pyramid nông. Trong code hiện tại đó là một `NeckVSSBlock` sau backbone P4 (stride 16), không thiết kế lại PAFPN.

File: `models/sevss_neck/config.yaml`.

```mermaid
flowchart LR
  p4[P4 C3k2] --> vss[NeckVSS cross_scan]
  vss --> down[P5 SPPF]
```

Chỉ train khi `shallow_lgh` hoặc `gmsppf` tăng tiny AP50 ít nhất 2.0 điểm so với B0 cùng protocol. AS-NWD chỉ gắn thêm vào đúng model đã qua cổng đó, 30 epoch, so với chính model đó không có AS-NWD.
