# TinyLight-Mamba — Implementation Plan (Agent-Executable Spec) v4
### Tài liệu triển khai kỹ thuật, viết cho AI Coding Agent đọc và thực thi trực tiếp
### v4 (2026-08-09): Mamba-2 engine, P2 scale, Bosch-only dataset core
### Dựa trên: `ContextMamba_Research_Plan_Final.md` (research plan) + `state-spaces/mamba` (official Mamba-2 codebase, Apache-2.0)

---

## 0. CÁCH ĐỌC TÀI LIỆU NÀY (dành cho Agent)

Tài liệu này là spec triển khai, **không phải** research plan (research plan đã có ở `ContextMamba_Research_Plan_Final.md` — mọi RQ/H/tiêu chí định lượng tham chiếu từ đó, không lặp lại lý do khoa học ở đây).

Quy ước đọc:

- Mỗi mục có khối `AGENT TASK` — là việc cần làm, có thể thực thi trực tiếp thành code/lệnh shell.
- Mỗi mục có khối `DONE WHEN` — tiêu chí nghiệm thu khách quan, agent tự kiểm tra được (test pass, file tồn tại, log chứa key nhất định...).
- Không tự ý đổi tên biến/field/CLI argument đã định nghĩa ở đây — các script downstream (đặc biệt phần logging/aggregation ở Mục 10) phụ thuộc vào đúng schema này.
- Nếu một bước phụ thuộc GPU/dataset chưa sẵn sàng, agent vẫn viết đầy đủ code + unit test chạy được trên CPU/dummy data, đánh dấu `BLOCKED-ON-RESOURCE` trong commit message, không bỏ qua bước.
- Thứ tự thực hiện bám theo Priority P0 → P1 → P2 đã định nghĩa trong research plan (Mục 16 của research plan), được ánh xạ chi tiết ở Mục 13 tài liệu này.

---

## 1. TỔNG QUAN KIẾN TRÚC PHẦN MỀM

```
tinylight-mamba/
├── configs/                     # Hydra/YAML config — 1 file = 1 thực nghiệm tái lập được
│   ├── base.yaml
│   ├── model/
│   │   ├── b0_yolo26.yaml
│   │   ├── b1_attn_gate.yaml
│   │   ├── b2_conv_gate.yaml
│   │   ├── b3_ssg.yaml
│   │   ├── b4_ssg_lti.yaml
│   │   ├── b5_ssg_multiscale.yaml
│   │   └── b6_yolo11_ssg.yaml
│   ├── dataset/
│   │   ├── bosch.yaml
│   │   └── dtld.yaml
│   └── experiment/               # Tổ hợp model+dataset+seed+scale+scan cho từng ablation
│       ├── a1_scale/*.yaml
│       ├── a2_scan/*.yaml
│       ├── a5_context/*.yaml
│       └── a6_crossdomain/*.yaml
│
├── src/tinylight_mamba/
│   ├── __init__.py
│   ├── modules/
│   │   ├── ssg.py                # Selective-Scan Gate — module trung tâm
│   │   ├── attn_gate.py          # B1 baseline
│   │   ├── conv_gate.py          # B2 baseline
│   │   ├── scan_order.py         # A2 — flatten/unflatten theo scan strategy
│   │   └── gate_utils.py         # SE-style learnable channel gate σ(g)
│   ├── models/
│   │   ├── yolo26_wrapper.py     # Hook để chèn gate module vào Pk của YOLO26
│   │   ├── yolo11_wrapper.py     # B6 stretch
│   │   └── registry.py           # build_model(cfg) -> nn.Module theo config
│   ├── data/
│   │   ├── bosch_dataset.py
│   │   ├── dtld_dataset.py
│   │   ├── size_bucket.py        # Định nghĩa Tiny/Small/Medium/Large (Mục 5 research plan)
│   │   ├── context_transform.py  # Full/Local-crop/Context-masked (Ablation A5)
│   │   ├── splits.py             # Sequence-level split, leakage check
│   │   └── annotation_normalize.py # Chuẩn hoá class/bbox policy cross-dataset (A6, TBD)
│   ├── train.py                  # Entry point train 1 cấu hình
│   ├── evaluate.py               # Entry point eval + size-stratified mAP + CI
│   ├── param_flop_check.py       # Verify matched-params/FLOPs B1/B2/B3 (±5%)
│   ├── run_ablation.py           # Orchestration — chạy toàn bộ tổ hợp 1 ablation
│   ├── eval_extra/               # Bổ sung theo Evaluation Review 2026-07-23 (xem Mục 20-26)
│   │   ├── statistics.py         # Paired t-test, Wilcoxon, Cohen's d — Mục 20
│   │   ├── error_analysis.py     # Phân loại FP/FN theo nguyên nhân — Mục 21
│   │   ├── failure_gallery.py    # Trích/gộp ảnh failure case theo nhóm — Mục 22
│   │   ├── complexity_analysis.py# Big-O lý thuyết Conv/Attn/SelectiveScan — Mục 23
│   │   ├── robustness.py         # Corruption benchmark (noise/blur/weather) — Mục 24
│   │   ├── calibration.py        # ECE, reliability diagram — Mục 25.1
│   │   ├── occlusion_eval.py     # Recall/Precision theo mức occlusion — Mục 25.2
│   │   └── memory_profile.py     # Peak GPU/activation/training memory — Mục 25.6
│   └── viz/
│       ├── gate_heatmap.py       # σ(g) visualization
│       ├── gate_statistics.py    # Histogram/mean/var/entropy của σ(g) — Mục 25.5
│       ├── feature_embedding.py  # t-SNE/UMAP/PCA trước-sau SSG — Mục 25.7
│       └── gradcam.py            # Occlusion sensitivity / Grad-CAM (A8)
│
├── scripts/
│   ├── setup_env.sh
│   ├── download_bosch.sh
│   ├── verify_leakage.py
│   └── aggregate_results.py      # Gộp CSV/JSON kết quả nhiều seed -> mean±std, CI
│
├── tests/
│   ├── test_ssg_shape.py
│   ├── test_param_match.py
│   ├── test_scan_order_invertible.py
│   ├── test_size_bucket.py
│   ├── test_context_transform.py
│   ├── test_statistics.py         # Mục 20 — verify t-test/Wilcoxon/Cohen's d trên dữ liệu giả biết trước kết quả
│   ├── test_error_taxonomy.py     # Mục 21 — mỗi FP/FN test case phải rơi đúng 1 nhóm, không chồng lấp
│   ├── test_complexity_formula.py # Mục 23 — verify công thức Big-O khớp phép đếm FLOPs thực đo
│   └── test_robustness_pipeline.py# Mục 24 — verify mỗi corruption type chạy không lỗi trên dummy image
│
├── results/                      # Output có cấu trúc — xem schema Mục 10
│   └── {ablation_id}/{model_id}__{dataset_id}__{scale}__{scan}__seed{n}/
│       ├── config_resolved.yaml
│       ├── metrics.json
│       ├── train.log
│       ├── status.json           # PENDING|RUNNING|SUCCESS|FAILED — xem Mục 17.4
│       ├── .lock                 # lock file khi job đang chạy — xem Mục 17.6
│       ├── checkpoints/
│       │   ├── last.pt           # luôn ghi — dùng để resume (Mục 17.3)
│       │   └── best.pt
│       ├── nan_debug/            # chỉ tạo khi training abort vì NaN — xem Mục 17.5
│       ├── error_analysis/       # FP/FN theo nguyên nhân — chỉ có ở run đã evaluate đầy đủ (Mục 21)
│       ├── failure_gallery/      # top-N ảnh lỗi theo nhóm, sinh bởi failure_gallery.py (Mục 22)
│       ├── robustness/           # mAP theo từng corruption/severity (Mục 24)
│       ├── calibration/          # reliability_diagram.png, ece.json (Mục 25.1)
│       └── viz/                  # gate heatmap, gate statistics, t-SNE/UMAP, Grad-CAM (Mục 11, 25.5, 25.7)
│
├── docs/
│   ├── annotation_mismatch_report.md   # tự sinh, xem Mục 6.5
│   └── failure_log.md                  # tự sinh/append, xem Mục 17.7
│
├── .github/
│   └── workflows/
│       └── test.yml               # CI — chạy pytest trên mọi commit, xem Mục 9
│
├── CHANGELOG_RESEARCH.md          # xem PROJECT_SPEC.md Mục 5 — tạo từ P0.1, không để trống
├── .gitignore                     # bắt buộc ignore: checkpoints/*.pt, *.log, __pycache__, .lock
├── pyproject.toml
├── requirements.txt
└── README.md
```

**AGENT TASK**: tạo toàn bộ cây thư mục trên trước khi viết bất kỳ file logic nào (kể cả file rỗng có docstring TODO) — để có bộ khung tái lập được ngay từ đầu. `.gitignore` phải loại checkpoint (`*.pt`) và log thô ra khỏi git ngay từ commit đầu tiên — chỉ commit `config_resolved.yaml`, `metrics.json`, `status.json` (nhẹ, cần cho reproducibility) trong `results/`, không commit checkpoint nặng hay log dài.

**DONE WHEN**: `tree tinylight-mamba` khớp với cây trên; mỗi thư mục có ít nhất 1 file (kể cả `__init__.py` rỗng) — không có thư mục trống trong git; sau 1 lần train dummy, `git status` không đề nghị add file `.pt`/`.log` nào (bị `.gitignore` chặn đúng).

---

## 2. MÔI TRƯỜNG & DEPENDENCIES

### 2.1. Yêu cầu hệ thống (kế thừa từ `state-spaces/mamba` — bắt buộc, không thương lượng)

- Linux (Mamba CUDA kernel không hỗ trợ Windows native).
- NVIDIA GPU, CUDA ≥ 11.6.
- PyTorch ≥ 1.12 (khuyến nghị PyTorch 2.x để tương thích Ultralytics YOLO26 mới nhất).

### 2.2. Cài đặt — đúng thứ tự, đúng cờ

```bash
# 1. PyTorch trước tiên (chọn build đúng CUDA version của máy)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2. causal-conv1d (tuỳ chọn nhưng khuyến nghị — tăng tốc conv cục bộ trong Mamba block)
pip install causal-conv1d>=1.4.0 --no-build-isolation

# 3. Core Mamba package
pip install mamba-ssm --no-build-isolation
# hoặc gộp bước 2+3:
# pip install mamba-ssm[causal-conv1d] --no-build-isolation

# 4. Ultralytics (YOLO26)
pip install ultralytics

# 5. Dependencies khác của project
pip install -e .
```

**Lưu ý bắt buộc**: cờ `--no-build-isolation` là *bắt buộc*, không phải optional — nếu thiếu, pip sẽ cài torch-cpu trong isolated build env và biên dịch CUDA kernel thất bại hoặc build sai kernel. Đây là điểm dễ gây lỗi nhất khi agent tự động hoá cài đặt — không được tự ý bỏ cờ này dù log báo warning không liên quan.

**AGENT TASK**: viết `scripts/setup_env.sh` thực hiện đúng 5 bước trên theo thứ tự, có `set -e` để dừng ngay khi bước nào lỗi, in rõ bước nào đang chạy.

**DONE WHEN**: chạy `python -c "import mamba_ssm; from mamba_ssm import Mamba2; import torch; m = Mamba(d_model=16, d_state=16, d_conv=4, expand=2).to('cuda'); x = torch.randn(2,64,16).to('cuda'); y = m(x); assert y.shape == x.shape; print('OK')"` in ra `OK`. Nếu không có GPU khả dụng trong môi trường build hiện tại, verify tương đương trên CPU-fallback nếu package hỗ trợ, và ghi rõ `BLOCKED-ON-RESOURCE: no CUDA GPU` trong log.

### 2.3. `requirements.txt` (pin version, không dùng `latest` ngầm định)

```
torch>=2.1.0
torchvision>=0.16.0
causal-conv1d>=1.4.0
mamba-ssm>=2.2.0
ultralytics>=8.3.0
numpy>=1.24
opencv-python>=4.8
pyyaml>=6.0
hydra-core>=1.3
pandas>=2.0
scipy>=1.11          # dùng cho 95% CI (Mục 10)
matplotlib>=3.8       # gate heatmap, viz
pytest>=8.0
```

**AGENT TASK**: tạo `requirements.txt` với các version pin trên; agent được phép nới lỏng version nếu môi trường build báo conflict, nhưng phải ghi log lý do cụ thể (tên package, version conflict), không âm thầm đổi.

---

## 3. MODULE TRUNG TÂM — SELECTIVE-SCAN GATE (SSG)

Tham chiếu chính xác API gốc từ `state-spaces/mamba` (README, file `mamba_ssm/modules/mamba2_simple.py`):

```python
import torch
from mamba_ssm import Mamba22

batch, length, dim = 2, 64, 16
x = torch.randn(batch, length, dim).to("cuda")
model = Mamba2(
    d_model=dim,   # Model dimension d_model
    d_state=64,    # SSM state expansion factor (Mamba-2 default: 64)
    d_conv=4,      # Local convolution width
    expand=2,      # Block expansion factor
).to("cuda")
y = model(x)
assert y.shape == x.shape
```

`Mamba2` nhận input `(B, L, C)` và trả về `(B, L, C)` cùng shape — điều kiện để wrap thẳng vào SSG.
Mamba-2 (SSD) nhanh hơn Mamba-1/S6 từ 2-8x, dùng làm engine mặc định từ v4.

### 3.1. `src/tinylight_mamba/modules/ssg.py`

**AGENT TASK**: implement đúng class sau (đây là spec bắt buộc, không phải gợi ý — signature và default phải khớp để config/test downstream hoạt động):

```python
import torch
import torch.nn as nn
from mamba_ssm import Mamba2

from .scan_order import flatten_2d_to_1d, unflatten_1d_to_2d, SCAN_STRATEGIES
from .gate_utils import ChannelGate


class SelectiveScanGate(nn.Module):
    """
    Selective-Scan Gate (SSG) — module trung tâm của TinyLight-Mamba.

    Nhận feature map Pk (B,C,H,W) từ backbone YOLO26 tại scale k,
    flatten theo `scan_strategy`, đưa qua Mamba-2 (SSD, selective) hoặc
    ép non-selective (dùng cho B4 — xem `force_non_selective`),
    reshape ngược, cộng residual qua learnable channel gate.

    Tham chiếu research plan: Mục 6.3 (kiến trúc), Mục 7 (scan strategy),
    Mục 3 giả thuyết H0 (d) (selectivity ablation).
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        scan_strategy: str = "row_major",   # "row_major" | "bidirectional" | "cross_scan"
        force_non_selective: bool = False,  # True => B4 (ablation A7)
    ):
        super().__init__()
        assert scan_strategy in SCAN_STRATEGIES, f"unknown scan_strategy={scan_strategy}"
        self.scan_strategy = scan_strategy
        self.force_non_selective = force_non_selective

        n_directions = 2 if scan_strategy == "bidirectional" else (4 if scan_strategy == "cross_scan" else 1)
        self.mamba_blocks = nn.ModuleList([
            Mamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(n_directions)
        ])
        # Nếu force_non_selective=True: đóng băng B(x), C(x), Delta(x) về hằng số
        # (không phụ thuộc input) — implement trong _apply_non_selective_patch.
        # Với Mamba-2: cần nghiên cứu kỹ mamba_ssm/ops/triton/selective_state_update.py
        # và mamba2_simple.py để xác định điểm patch chính xác.
        if force_non_selective:
            self._apply_non_selective_patch()

        self.merge = (
            nn.Identity() if n_directions == 1
            else nn.Conv1d(d_model * n_directions, d_model, kernel_size=1)
        )
        self.gate = ChannelGate(d_model)  # học tham số g, forward trả sigma(g)

    def _apply_non_selective_patch(self):
        """
        B4 (Ablation A7): ép SSM về non-selective (S4/LTI).
        KHÔNG được xoá cơ chế selective và thay bằng module khác — phải patch
        đúng trên cùng lớp Mamba để giữ nguyên số tham số/FLOPs so với B3,
        nếu không tiêu chí matched-capacity của Ablation A4 sẽ sai.
        Cách làm: sau init, detach input-dependency của B(x), C(x), Delta(x)
        bằng cách average-pool chúng theo chiều length trước khi dùng trong
        selective_scan (không tái tính theo từng token) — cần đọc kỹ
        `mamba_ssm/ops/selective_scan_interface.py` upstream trước khi patch,
        KHÔNG viết lại thuật toán scan từ đầu.
        """
        raise NotImplementedError(
            "AGENT: implement non-selective patch bằng cách wrap forward của "
            "self.mamba_blocks[i].x_proj/dt_proj output — xem selective_scan_interface.py "
            "trong repo state-spaces/mamba để hiểu chính xác luồng B(x)/C(x)/Delta trước khi patch."
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """
        feat: (B, C, H, W) — một trong P3/P4/P5 của YOLO26 backbone.
        return: cùng shape (B, C, H, W).
        """
        B, C, H, W = feat.shape
        seqs = flatten_2d_to_1d(feat, strategy=self.scan_strategy)  # list các (B,L,C)
        outs = [blk(seq) for blk, seq in zip(self.mamba_blocks, seqs)]
        if len(outs) == 1:
            merged = outs[0]
        else:
            merged = self.merge(torch.cat(outs, dim=-1).transpose(1, 2)).transpose(1, 2)
        delta = unflatten_1d_to_2d(merged, H=H, W=W, strategy=self.scan_strategy)
        sigma_g = self.gate(feat)  # (B,C,1,1), giá trị trong (0,1)
        return feat + sigma_g * delta
```

**DONE WHEN**: `tests/test_ssg_shape.py` pass cho cả 3 `scan_strategy`, cả `force_non_selective=True/False`, với ít nhất 2 tổ hợp `(C,H,W)` khác nhau (bao gồm 1 tổ hợp lệch tỉ lệ H≠W để bắt lỗi transpose ẩn).

### 3.2. `src/tinylight_mamba/modules/scan_order.py` — Ablation A2

**AGENT TASK**: implement 3 chiến lược, mỗi chiến lược phải có hàm `flatten` và `unflatten` là nghịch đảo chính xác của nhau (unit test bắt buộc):

```python
SCAN_STRATEGIES = ("row_major", "bidirectional", "cross_scan")

def flatten_2d_to_1d(feat, strategy):
    """
    feat: (B,C,H,W)
    return: list[(B,L,C)] — độ dài list = 1 (row_major), 2 (bidirectional), 4 (cross_scan)
    row_major:      flatten theo thứ tự hàng, 1 chiều duy nhất.
    bidirectional:  forward row-major + reversed row-major.
    cross_scan:     4 hướng kiểu VMamba — row-major, column-major, và 2 chiều đảo ngược
                     tương ứng (tham khảo Liu et al., VMamba, arXiv:2401.10166, Fig. cross-scan).
    """
    ...

def unflatten_1d_to_2d(seq_or_merged, H, W, strategy):
    """Nghịch đảo chính xác của flatten_2d_to_1d (sau khi đã merge nếu multi-direction)."""
    ...
```

**DONE WHEN**: `tests/test_scan_order_invertible.py` verify `unflatten(flatten(x)) == x` (trước khi qua Mamba, tức test riêng phần flatten/unflatten, không lẫn với phần model) cho cả 3 strategy, tolerance `1e-6`.

### 3.3. `src/tinylight_mamba/modules/gate_utils.py`

**AGENT TASK**: implement `ChannelGate` — SE-style, tham số học được theo channel, khởi tạo **gần 0** (để tránh SSG áp đảo thông tin gốc lúc train mới bắt đầu, đúng tinh thần Mục 6.3 research plan):

```python
class ChannelGate(nn.Module):
    def __init__(self, channels: int, init_value: float = -4.0):
        super().__init__()
        # sigmoid(-4.0) ≈ 0.018 — gate gần như đóng lúc khởi tạo,
        # residual path chiếm ưu thế, tránh phá vỡ pretrained backbone sớm.
        self.g = nn.Parameter(torch.full((1, channels, 1, 1), init_value))

    def forward(self, feat):
        return torch.sigmoid(self.g)
```

**DONE WHEN**: kiểm tra `ChannelGate(64)(dummy).mean().item()` xấp xỉ `0.018` (±0.005) ngay sau khởi tạo — test regressive để không ai vô tình đổi `init_value` mà không cân nhắc.

---

## 4. BASELINE MODULES (B0–B6) — MATCHED-CAPACITY

Tham chiếu Mục 8 research plan. Yêu cầu bắt buộc: **B1 và B2 phải matched params/FLOPs với B3 trong ±5%** (tiêu chí (c), Mục 3 research plan) — đây là phần dễ sai nhất và **phải có test tự động**, không dựa vào ước lượng thủ công.

### 4.1. `src/tinylight_mamba/modules/attn_gate.py` (B1)

**AGENT TASK**: implement channel-spatial attention (CBAM-style), với `reduction_ratio` là **tham số cần tune để matched param count với SSG đã build ở scale/config tương ứng** — không hardcode ratio, để `param_flop_check.py` (Mục 4.3) tự động dò giá trị phù hợp.

```python
class AttentionGate(nn.Module):
    def __init__(self, channels: int, reduction_ratio: int = 8):
        ...
    def forward(self, feat):
        # trả về feat + sigma(g) * attn_out, cùng residual pattern với SSG
        # để phép so sánh B1 vs B3 chỉ khác đúng 1 biến: cơ chế mixing.
        ...
```

### 4.2. `src/tinylight_mamba/modules/conv_gate.py` (B2)

**AGENT TASK**: implement plain conv block (vài lớp Conv2d + activation, KHÔNG có attention/gating nội tại nào — chỉ có channel gate residual bên ngoài giống B1/B3 để giữ pattern nhất quán), số layer/kernel/channel width là tham số cần tune để matched FLOPs.

### 4.3. `src/tinylight_mamba/param_flop_check.py` — BẮT BUỘC chạy trước khi dùng B1/B2 làm bằng chứng

**AGENT TASK**:

```python
"""
Verify B1 (AttentionGate), B2 (ConvGate), B3 (SSG) matched trong ±5% cả về:
  - số tham số (nn.Module.parameters())
  - GFLOPs (dùng thư viện fvcore hoặc ptflops đo tại đúng input shape Pk)

Nếu lệch > 5%: KHÔNG dừng chương trình, mà tự động điều chỉnh
reduction_ratio (B1) / channel width (B2) và đo lại, tối đa 20 vòng lặp
nhị phân. Nếu sau 20 vòng vẫn không đạt ±5%, raise lỗi rõ ràng liệt kê
số liệu cụ thể — KHÔNG được âm thầm nới lỏng ngưỡng ±5% (đây là tiêu chí
pre-registered ở research plan, không được đổi sau khi thấy số liệu).
"""
```

**DONE WHEN**: script chạy, in bảng:

```
Model  | Params(M) | GFLOPs | Δparams vs SSG | ΔGFLOPs vs SSG
B1     | ...       | ...    | within ±5%: YES/NO
B2     | ...       | ...    | within ±5%: YES/NO
B3(SSG)| ...       | ...    | (reference)
```

và ghi kết quả này vào `results/param_flop_report.json` — mọi lần train B1/B2 downstream (Mục 6) phải load lại report này và **fail-fast nếu không tồn tại hoặc không "YES"** cho cả hai — không được train B1/B2 khi chưa verify matched-capacity.

### 4.4. B4, B5, B6

- **B4**: dùng lại `SelectiveScanGate(force_non_selective=True)` — không viết module riêng (xem 3.1).
- **B5 (stretch)**: instantiate 3 instance `SelectiveScanGate` độc lập tại P3, P4, P5 đồng thời, feature fusion trước khi vào neck — chỉ implement sau khi P0+P1 (Mục 13) hoàn thành.
- **B6 (stretch)**: swap backbone sang YOLO11 (Ultralytics hỗ trợ sẵn), giữ nguyên `SelectiveScanGate` — chỉ implement sau P0+P1.

---

## 5. TÍCH HỢP VÀO YOLO26 — `src/tinylight_mamba/models/yolo26_wrapper.py`

### 5.1. Nguyên tắc

- **Không sửa source code Ultralytics.** Dùng cơ chế hook/forward-hook hoặc subclass, để khi Ultralytics update version, code project không bị vỡ.
- Vị trí chèn SSG (hoặc B1/B2) là **tham số config** (`scale: p2 | p3 | p4 | p5 | p2_p3_p4_p5`), không hardcode.

**AGENT TASK**: implement theo pattern sau (pseudocode chính xác về luồng, agent tự điền chi tiết theo API Ultralytics hiện hành — phải tự kiểm tra version API thật vì Ultralytics đổi API theo từng release, không suy đoán từ trí nhớ huấn luyện):

```python
class YOLO26WithGate(nn.Module):
    """
    Wrap ultralytics.YOLO26 model, chèn gate_module (SSG/AttentionGate/ConvGate/Identity)
    vào output của backbone tại scale được chỉ định trước khi feature đi vào neck.

    QUAN TRỌNG: Ultralytics build model từ YAML cfg (backbone/head layers dạng list).
    Cách an toàn nhất KHÔNG phải là monkeypatch forward, mà là:
      1. Load YOLO26 model chuẩn qua ultralytics API.
    2. Đăng ký forward hook trên đúng layer xuất ra P2/P3/P4/P5 (tra cứu index layer
       qua model.yaml hoặc model.model, in ra structure trước khi hardcode index).
    3. Hook thay thế output bằng gate_module(output), KHÔNG đổi shape.
    Agent PHẢI in ra `model.model` (hoặc tương đương) và log lại danh sách layer +
    output shape thực tế trước khi hardcode chỉ số layer P2/P3/P4/P5 — vì chỉ số này
    phụ thuộc version cụ thể của ultralytics đang cài, không được đoán.
    Lưu ý: P2 chỉ có trong yolo26-p2.yaml (YAML architecture), không có pretrained weights.
    """
    def __init__(self, base_model, gate_module: nn.Module | None, scales: list[str]):
        ...
```

**DONE WHEN**:
1. Có script `scripts/inspect_yolo26_layers.py` in ra toàn bộ layer + output shape của YOLO26 backbone trên 1 ảnh dummy — chạy trước và lưu output vào `configs/_yolo26_layer_map.yaml` (tự sinh, không sửa tay), các config khác reference file này để lấy đúng layer index.
2. Forward pass `YOLO26WithGate(base, ssg, ["p3"])(dummy_img)` cho output shape giống hệt `base(dummy_img)` khi `gate_module=nn.Identity()` (regression test — đảm bảo wrapper không phá vỡ luồng gốc).
3. Khi `gate_module` là `SelectiveScanGate` thật, gradient chảy được về cả gate params và backbone params (`loss.backward()` không lỗi, `gate.g.grad is not None`).

---

## 6. DATA PIPELINE

Tham chiếu Mục 5 và Mục 9 research plan.

### 6.1. `src/tinylight_mamba/data/size_bucket.py`

**AGENT TASK**: implement đúng bảng bucket đã pre-registered trong research plan (Mục 5) — **không được tự đổi ngưỡng**:

```python
SIZE_BUCKETS = {
    "tiny":   (0, 16**2),
    "small":  (16**2, 32**2),
    "medium": (32**2, 96**2),
    "large":  (96**2, float("inf")),
}

def bucket_of(bbox_w: float, bbox_h: float) -> str:
    area = bbox_w * bbox_h
    for name, (lo, hi) in SIZE_BUCKETS.items():
        if lo <= area < hi:
            return name
    raise ValueError(f"area {area} not covered by any bucket")
```

Hàm này phải tính trên **kích thước ảnh gốc** (trước resize), và pipeline phải log riêng thêm bucket theo kích thước sau resize + theo feature-map scale (P3/P4/P5) như yêu cầu ở Mục 5 research plan — lưu cả 3 vào metadata mỗi sample, không chỉ 1.

**DONE WHEN**: `tests/test_size_bucket.py` cover đúng biên (area = 16², 32², 96² thuộc bucket nào — kiểm tra half-open interval nhất quán).

### 6.2. `src/tinylight_mamba/data/bosch_dataset.py`

**AGENT TASK**:
- Parse annotation gốc (Bosch: yaml/csv theo format công bố — agent phải tự tra cứu format thật từ tài liệu đi kèm dataset khi tải về, không đoán).
- Output format thống nhất nội bộ (COCO-style dict) qua `annotation_normalize.py`.
- Mỗi sample trả về: `image, boxes, labels, size_bucket_original, size_bucket_resized, size_bucket_feature_p2/p3/p4/p5, sequence_id, condition_tags (day/night/... nếu có)`.
- Khi có dataset test thứ 2: thêm `test_dataset.py` với cùng interface.

### 6.3. `src/tinylight_mamba/data/splits.py` — Chống leakage (Mục 9.3 research plan)

**AGENT TASK**: split theo `sequence_id`/`scene_id`, không split ngẫu nhiên theo frame. Sau khi split, chạy `scripts/verify_leakage.py` kiểm tra **không có `sequence_id` nào xuất hiện đồng thời ở train và test** — assert cứng, fail nếu vi phạm.

**DONE WHEN**: `verify_leakage.py` in `"NO LEAKAGE DETECTED"` cho Bosch trước khi bất kỳ training job nào được phép chạy (thêm check này vào đầu `train.py` — load lại kết quả leakage check, refuse train nếu chưa chạy hoặc chưa pass).

### 6.4. `src/tinylight_mamba/data/context_transform.py` — Ablation A5 (thực nghiệm quan trọng nhất)

Tham chiếu Mục 11 research plan.

**AGENT TASK**:

```python
def full_context(image, boxes):
    """Không đổi gì — ảnh gốc."""
    return image, boxes

def local_crop(image, boxes, margin_ratio: float = 2.0):
    """
    Với mỗi bbox, cắt vùng lân cận với margin = margin_ratio * max(bbox_w, bbox_h)
    quanh tâm bbox, pad phần ngoài ảnh bằng giá trị mean-pixel của ảnh (không phải
    0 cứng — tránh tạo cạnh nhân tạo dễ bị model học tắt).
    margin_ratio là hyperparameter cần ghi rõ trong config_resolved.yaml của mỗi run.
    """
    ...

def context_masked(image, boxes, safety_margin_px: int = 8):
    """
    Giữ nguyên kích thước ảnh, che (gán giá trị mean-pixel) toàn bộ vùng NGOÀI
    (bbox + safety_margin_px), giữ nguyên vùng bbox+margin.
    """
    ...
```

**Ràng buộc quan trọng**: cả 3 hàm phải dùng **cùng 1 giá trị fill** (mean-pixel per-image, không phải hằng số cố định như 0 hoặc 127) để tránh nhiễu loạn confound — nếu dùng giá trị fill khác nhau giữa `local_crop` và `context_masked`, kết quả Ablation A5 sẽ nhiễu và không thể kết luận đúng theo tiêu chí (e) ở Mục 3 research plan.

**DONE WHEN**: `tests/test_context_transform.py` verify (a) cả 3 hàm trả về đúng shape ảnh input (trừ trường hợp `local_crop` có resize về fixed size — ghi rõ trong docstring và test), (b) vùng bbox không bị che/cắt mất trong cả 3 biến thể, (c) giá trị fill giống hệt nhau giữa `local_crop` và `context_masked` trên cùng 1 ảnh.

### 6.5. `src/tinylight_mamba/data/annotation_normalize.py` — chuẩn hoá cho cross-dataset (chỉ dùng khi có dataset thứ 2, A6)

**AGENT TASK**: khi có dataset test thứ 2, chuẩn hoá class mapping và ghi rõ annotation mismatch vào `docs/annotation_mismatch_report.md`. Trước khi có dataset thứ 2, file này vẫn tạo khung sẵn với docstring TODO — không hardcode gì.

---

## 7. TRAINING & EVALUATION ENTRY POINTS

### 7.1. `src/tinylight_mamba/train.py`

**AGENT TASK**: CLI/Hydra entry point, signature tối thiểu:

```bash
python -m tinylight_mamba.train \
    model=b3_ssg \
    dataset=bosch \
    model.scale=p3 \
    model.scan_strategy=row_major \
    seed=0 \
    output_dir=results/a1_scale/b3__bosch__p3__row_major__seed0
```

Bên trong `train.py`, thứ tự bắt buộc (không hoán đổi):

1. Load leakage-check report (Mục 6.3) → refuse nếu chưa pass.
2. Nếu `model in {b1, b2}`: load param/flop report (Mục 4.3) → refuse nếu chưa "YES".
3. Set seed đầy đủ (`torch`, `numpy`, `random`, và `torch.backends.cudnn.deterministic=True` — ghi rõ trade-off tốc độ trong log, vì đây ảnh hưởng trực tiếp đến tính tái lập của multi-seed).
4. Build model qua `models/registry.py` từ resolved config.
5. Train theo Ultralytics training loop chuẩn (tận dụng trainer có sẵn của Ultralytics thay vì viết loop riêng — giảm rủi ro bug, giữ đúng consistent dual-assignment/NMS-free training logic của YOLO26).
6. Lưu `config_resolved.yaml` (toàn bộ config sau khi resolve, không chỉ config gốc — để tái lập chính xác 100%) vào `output_dir`.
7. Lưu checkpoint + `train.log`.

**DONE WHEN**: chạy được end-to-end trên 1 batch dummy (không cần dataset thật) với `--fast_dev_run` flag — hoàn thành 1 train step + 1 eval step + ghi đủ file output theo đúng cấu trúc Mục 1, không lỗi.

### 7.2. `src/tinylight_mamba/evaluate.py`

**AGENT TASK**: nhận checkpoint + dataset + `context_transform` (full/local_crop/context_masked, mặc định `full`), output `metrics.json` với schema **cố định** (Mục 10 định nghĩa schema đầy đủ) — mọi downstream aggregation phụ thuộc đúng field name này.

---

## 8. `run_ablation.py` — ORCHESTRATION CHO TỪNG ABLATION

Tham chiếu bảng Ablation Mục 10 research plan (A1–A8).

**AGENT TASK**: implement 1 hàm điều phối riêng cho mỗi ablation, KHÔNG viết 1 script khổng lồ chạy hết mọi tổ hợp — mỗi ablation là 1 subcommand, để agent/người dùng có thể chạy độc lập:

```bash
# A1 (scale) là PILOT (P0.7 — chỉ 1 seed, xem Mục 13). KHÔNG dùng nhiều seed ở đây;
# multi-seed n=3 chỉ áp dụng cho A3/A4/A7 (P0.8) và các ablation P1 bên dưới.
python -m tinylight_mamba.run_ablation --which a1_scale     --dataset bosch --seeds 0
python -m tinylight_mamba.run_ablation --which a2_scan      --dataset bosch --seeds 0,1,2
python -m tinylight_mamba.run_ablation --which a5_context   --dataset bosch --seeds 0,1,2
python -m tinylight_mamba.run_ablation --which a6_crossdomain --seeds 0,1,2
```

Mỗi subcommand:
1. Sinh danh sách config cụ thể (cartesian product các biến của đúng ablation đó, KHÔNG lẫn biến của ablation khác — ví dụ A1 chỉ biến thiên `scale`, giữ `scan_strategy=row_major` cố định, đúng theo nguyên tắc "cô lập biến số" ở research plan).
2. Gọi `train.py` + `evaluate.py` cho từng config, tuần tự hoặc song song tuỳ GPU khả dụng (đọc từ `CUDA_VISIBLE_DEVICES`).
3. Sau khi hoàn thành, gọi `scripts/aggregate_results.py` để tính mean±std, 95% CI theo seed, và ghi báo cáo tổng hợp `results/{ablation_id}/summary.csv` + `summary.md` (bảng đọc được ngay, dùng thẳng trong paper).

**DONE WHEN**: chạy `--which a1_scale --dry_run` in ra đúng danh sách config sẽ chạy (không thực thi training thật) và số lượng job khớp với: `4 scales (p3/p4/p5/p3_p4_p5) × 1 seed pilot` (đúng P0.7 — KHÔNG nhân 3 seed ở bước này) — agent tự verify số lượng đúng logic trước khi enable chạy thật. Nếu sau khi chốt scale tối ưu từ P0.7, cần multi-seed cho scale đó để dùng làm bằng chứng chính, đó là một lần chạy `train.py`/`evaluate.py` bổ sung thuộc phạm vi P0.8 (A3/A4/A7 dùng scale đã chốt), không phải mở rộng lại toàn bộ dry-run của A1.

---

## 9. UNIT TEST BẮT BUỘC — CHẠY TRƯỚC MỌI THỰC NGHIỆM THẬT

| File | Kiểm tra |
|---|---|
| `test_ssg_shape.py` | SSG input/output cùng shape, cho mọi scan_strategy, cho `force_non_selective` cả hai giá trị |
| `test_param_match.py` | B1/B2 nằm trong ±5% params/FLOPs so với B3 tại cùng scale — chạy `param_flop_check.py` như 1 test, không phải chỉ script độc lập |
| `test_scan_order_invertible.py` | flatten→unflatten là ánh xạ đồng nhất (trước khi qua Mamba) |
| `test_size_bucket.py` | biên bucket đúng, không lệch off-by-one |
| `test_context_transform.py` | 3 biến thể context cùng fill-value, không cắt mất bbox |
| `test_leakage_detection_negative.py` | Test âm: cố tình chèn 1 `sequence_id` trùng vào cả train/test, assert `verify_leakage.py` PHẢI fail (không chỉ test rằng data sạch pass — phải test rằng data bẩn bị bắt) |
| `test_param_flop_check_convergence.py` | Binary search trong `param_flop_check.py` (Mục 4.3) hội tụ đúng trong ≤20 vòng với input giả lập lệch capacity; và raise đúng lỗi rõ ràng (không treo/không âm thầm trả "YES" sai) khi input giả lập KHÔNG THỂ hội tụ trong 20 vòng |
| `test_aggregate_results.py` | Đưa vào 3 file `metrics.json` giả lập (n=3 seed) với số biết trước, assert `aggregate_results.py` tính đúng mean/std và 95% CI (t-distribution, xem Mục 10) khớp công thức tay tính trước — và assert script **refuse** (raise, không âm thầm tính trên n<3) khi thiếu 1 trong 3 file seed |
| `test_resume_from_checkpoint.py` | Mô phỏng crash giữa training (kill process sau N step), gọi lại `train.py --resume` cùng `run_id`, assert: (a) tiếp tục đúng từ epoch đã lưu ở `last.pt`, không train lại từ đầu; (b) `metrics.json` cuối cùng không bị ghi 2 lần cho cùng seed |
| `test_nan_abort.py` | Ép loss trả NaN liên tiếp (mock), assert training tự abort đúng theo chính sách Mục 17.5, `status.json` ghi `FAILED`, có dump vào `nan_debug/`, và **không** ghi `metrics.json` hợp lệ cho run này (để `aggregate_results.py` không lỡ tính cả run hỏng) |

Xem thêm Mục 18 (Integration & end-to-end tests) — bảng trên chỉ là unit test cho logic thuần; Mục 18 kiểm tra toàn bộ pipeline ghép lại.

**AGENT TASK**: thêm CI config (`.github/workflows/test.yml` hoặc tương đương) chạy `pytest tests/` trên mỗi commit, tối thiểu trên CPU (mock/skip phần bắt buộc CUDA bằng `pytest.mark.skipif(not torch.cuda.is_available())`, nhưng phần logic thuần Python — scan order, size bucket, context transform — PHẢI chạy được và pass trên CPU, không được skip toàn bộ).

**DONE WHEN**: `pytest tests/ -v` chạy sạch (0 failed) trên máy phát triển hiện tại trước khi agent chuyển sang Mục 13 (P0 training thật).

---

## 10. SCHEMA KẾT QUẢ (metrics.json) — CỐ ĐỊNH, KHÔNG ĐƯỢC ĐỔI FIELD NAME

```json
{
  "run_id": "b3__bosch__p3__row_major__seed0",
  "model": "b3_ssg",
  "dataset": "bosch",
  "scale": "p3",
  "scan_strategy": "row_major",
  "force_non_selective": false,
  "context_transform": "full",
  "seed": 0,
  "train_domain": "bosch",
  "test_domain": "bosch",
  "metrics": {
    "precision": 0.0,
    "recall": 0.0,
    "map50": 0.0,
    "map50_95": 0.0,
    "ap_by_bucket": {"tiny": 0.0, "small": 0.0, "medium": 0.0, "large": 0.0},
    "ap_by_condition": {"day": 0.0, "night": 0.0}
  },
  "efficiency": {
    "params_m": 0.0,
    "gflops": 0.0,
    "fps": 0.0,
    "latency_ms_nms_free": 0.0,
    "latency_ms_with_nms": 0.0,
    "peak_gpu_memory_mb_train": 0.0,
    "peak_gpu_memory_mb_infer": 0.0,
    "activation_memory_mb": 0.0
  },
  "error_breakdown": {
    "fp_by_cause": {"tail_light": 0, "reflection": 0, "street_lamp": 0, "traffic_sign": 0, "other": 0},
    "fn_by_cause": {"too_tiny": 0, "heavy_occlusion": 0, "night": 0, "motion_blur": 0, "backlight": 0, "other": 0}
  },
  "occlusion_stratified": {
    "fully_visible": {"precision": 0.0, "recall": 0.0, "map50": 0.0},
    "partial_occlusion": {"precision": 0.0, "recall": 0.0, "map50": 0.0},
    "heavy_occlusion": {"precision": 0.0, "recall": 0.0, "map50": 0.0}
  },
  "tiny_fine_bucket": {"0_8px": 0.0, "8_12px": 0.0, "12_16px": 0.0, "16_20px": 0.0},
  "calibration": {"ece": 0.0, "n_bins": 15},
  "robustness": {
    "gaussian_noise": {}, "motion_blur": {}, "jpeg_compression": {},
    "brightness": {}, "contrast": {}, "gamma": {}, "rain": {}, "fog": {}
  },
  "provenance": {
    "config_resolved_path": "results/.../config_resolved.yaml",
    "checkpoint_path": "results/.../checkpoints/best.pt",
    "git_commit": "abc123",
    "mamba_ssm_version": "x.y.z",
    "ultralytics_version": "x.y.z",
    "config_hash": "sha256:..."
  }
}
```

**AGENT TASK**: `evaluate.py` luôn ghi đúng schema này (field nào không áp dụng cho run cụ thể thì để `null`, không xoá field — `aggregate_results.py` phụ thuộc field cố định). Các field mới (`error_breakdown`, `occlusion_stratified`, `tiny_fine_bucket`, `calibration`, `robustness`) chỉ bắt buộc **không null** cho các run dùng làm bằng chứng chính trong ablation A3/A4/A5 (xem Mục 20-26) — các run pilot/dry-run có thể để `null`, nhưng phải log rõ lý do.

**DONE WHEN**: `scripts/aggregate_results.py` đọc N file `metrics.json` (N=seed) cho cùng 1 cấu hình, output mean/std cho từng field trong `metrics` + `efficiency`, tính 95% CI dùng `scipy.stats.t.interval` (t-distribution, không phải normal — vì n=3 nhỏ), ghi rõ công thức dùng trong docstring để không ai hiểu nhầm là CI dùng phân phối chuẩn. Đồng thời gọi `eval_extra/statistics.py` (Mục 20) để tính paired t-test/Wilcoxon/Cohen's d giữa B0 và B3 trên cùng seed, ghi vào `summary.md`.

---

## 11. VISUALIZATION (A8)

### 11.1. `src/tinylight_mamba/viz/gate_heatmap.py`

**AGENT TASK**: extract `sigma(g)` từ `ChannelGate` đã train, vẽ heatmap theo channel/theo điều kiện ánh sáng (day/night) — **chỉ dùng làm bằng chứng định tính bổ sung**, không được dùng thay thế Ablation A5 (Mục 6.4) làm bằng chứng chính cho việc SSM khai thác context (đây là nguyên tắc pre-registered ở research plan Mục 13.3 gốc — quan trọng để agent không nhầm lẫn thứ tự ưu tiên bằng chứng khi viết báo cáo/paper).

### 11.2. `src/tinylight_mamba/viz/gradcam.py`

**AGENT TASK**: implement occlusion sensitivity map hoặc Grad-CAM trên output head, so sánh B0 vs B3 trên case khó (đêm/ngược sáng) — lấy ảnh mẫu từ tập test đã đánh dấu `condition_tags`.

---

## 12. CẤU HÌNH (Config Schema — `configs/base.yaml`)

**AGENT TASK**: tạo config schema Hydra sau, mọi experiment override từ đây:

```yaml
seed: 0
output_dir: ???                 # bắt buộc override

model:
  name: ???                     # b0_yolo26 | b1_attn_gate | b2_conv_gate | b3_ssg | b4_ssg_lti | b5_ssg_multiscale | b6_yolo11_ssg
  scale: p3                     # p3 | p4 | p5 | p3_p4_p5
  scan_strategy: row_major       # row_major | bidirectional | cross_scan
  d_state: 16
  d_conv: 4
  expand: 2
  gate_init_value: -4.0

dataset:
  name: ???                     # bosch (core duy nhất) | test_dataset (khi có, cho A6)
  train_domain: ${dataset.name}
  test_domain: ${dataset.name}   # đổi thành domain khác cho Ablation A6 (cross-domain)
  context_transform: full        # full | local_crop | context_masked
  image_size: 1280               # tối thiểu 960, khuyến nghị 1280 cho tiny object

train:
  epochs: 100
  batch_size: 16
  optimizer: sgd
  lr0: 0.01
  nms_free: true                 # one-to-one head; false = one-to-many + NMS

eval:
  size_buckets: [tiny, small, medium, large]
  conf_threshold: 0.25
  iou_threshold: 0.5
```

**DONE WHEN**: `python -m tinylight_mamba.train --cfg job` (Hydra dry-run in resolved config) chạy được cho toàn bộ 7 file trong `configs/model/`, không lỗi thiếu field.

---

## 13. LỘ TRÌNH THI CÔNG CHO AGENT — ÁNH XẠ TRỰC TIẾP TỪ RESEARCH PLAN (Mục 16)

### Phase P0 (bắt buộc, làm theo đúng thứ tự)

| # | Task | File/Mục liên quan | Done when |
|---|---|---|---|
| P0.1 | Dựng cây thư mục + env setup | Mục 1, 2 | `pytest tests/` chạy sạch trên logic thuần Python |
| P0.2 | Implement SSG + scan_order + gate_utils | Mục 3 | `test_ssg_shape`, `test_scan_order_invertible` pass |
| P0.3 | Implement B1, B2 + param_flop_check | Mục 4 | `test_param_match` pass, `param_flop_report.json` có "YES" cho cả 2 |
| P0.4 | Wrapper tích hợp YOLO26 | Mục 5 | Regression test (Identity gate) shape khớp B0 gốc |
| P0.5 | Data pipeline Bosch + size_bucket + leakage check | Mục 6.1–6.3 | `verify_leakage.py` in "NO LEAKAGE DETECTED" cho Bosch |
| P0.6 | Train B0 baseline thật trên Bosch | Mục 7.1 | `metrics.json` sinh ra đúng schema, có số liệu thật (không phải dummy) |
| P0.7 | Ablation A1 (scale P3/P4/P5) — pilot 1 seed | Mục 8 | `run_ablation.py --which a1_scale --seeds 0` hoàn thành, `summary.csv` có 4 dòng |
| P0.8 | Ablation A3 (size-stratified mAP), A4 (B0-B3), A7 (B3 vs B4) — multi-seed n=3 | Mục 8, 9 | `summary.md` cho mỗi ablation, đủ 3 seed |
| P0.9 | Statistical Significance Test (paired t-test, Wilcoxon, Cohen's d) cho A3/A4 | Mục 20 | `test_statistics.py` pass; `summary.md` A3/A4 có cột `p_value`, `cohens_d` |
| P0.10 | Error Analysis (phân loại FP/FN theo nguyên nhân) trên B0 vs B3 | Mục 21 | `error_breakdown` không null trong `metrics.json` của B0/B3 trên Bosch |
| P0.11 | Failure Case Gallery (top-50 case/nhóm) | Mục 22 | `results/.../failure_gallery/` có đủ 6 nhóm, mỗi nhóm ≥8 ảnh |
| P0.12 | Complexity Analysis lý thuyết (Conv vs Attention vs Selective Scan) | Mục 23 | `docs/complexity_analysis.md` sinh ra, `test_complexity_formula.py` pass |
| P0.13 | Robustness Benchmark (8 loại corruption × severity) trên B0/B3 | Mục 24 | `robustness` không null trong `metrics.json` của B0/B3 cho ≥1 dataset |

### Phase P1 (rất quan trọng)

| # | Task | File/Mục liên quan | Done when |
|---|---|---|---|
| P1.1 | Ablation A2 (scan strategy) tại scale tối ưu đã chốt từ P0.7 | Mục 3.2, 8 | `summary.csv` 3 dòng (row_major/bidirectional/cross_scan) × 3 seed |
| P1.2 | context_transform.py + Ablation A5 (Context Dependency) | Mục 6.4 | `test_context_transform` pass + `summary.csv` A5 có đủ B0/B3 × 3 context × 3 seed |
| P1.3 | annotation_normalize.py + Ablation A6 (cross-domain: Bosch → Test-Dataset, BLOCKED-ON-RESOURCE cho đến khi có dataset test) | Mục 6.5, 9.2 | `summary.csv` A6 có experiment A (Bosch/Bosch, tái dùng checkpoint A3/A4) + B (Bosch/Test-Dataset, zero-shot) |
| P1.4 | Efficiency metrics đầy đủ (GFLOPs/FPS/latency NMS vs no-NMS/Memory) | Mục 10, 25.6 | field `efficiency` trong mọi `metrics.json` không null, gồm memory |
| P1.5 | Visualization A8 (gate heatmap + Grad-CAM) | Mục 11 | output ảnh lưu ở `results/.../viz/` |
| P1.6 | Calibration (ECE + reliability diagram) trên B0/B3 | Mục 25.1 | `calibration` không null trong `metrics.json` |
| P1.7 | Occlusion Analysis (Recall/Precision/mAP theo 3 mức occlusion) | Mục 25.2 | `occlusion_stratified` không null, cần metadata occlusion (nếu dataset không có nhãn occlusion, ghi rõ `BLOCKED-ON-RESOURCE` và bỏ qua có ghi log) |
| P1.8 | Fine-grained Tiny Bucket (0-8/8-12/12-16/16-20 px) | Mục 25.3 | `tiny_fine_bucket` không null trong `metrics.json` |
| P1.9 | Day/Night/Weather Evaluation (nếu dataset có `condition_tags`) | Mục 25.4 | `metrics.ap_by_condition` mở rộng đủ điều kiện có trong metadata thật, không bịa điều kiện thiếu |
| P1.10 | Gate Statistics (histogram/mean/var/entropy của σ(g)) | Mục 25.5 | `results/.../viz/gate_statistics.png` + `gate_stats.json` |
| P1.11 | Feature Visualization (t-SNE/UMAP/PCA trước-sau SSG) | Mục 25.7 | `results/.../viz/feature_embedding_{tsne,umap,pca}.png` |
| P1.12 | PR Curve + F1 (bổ sung mAP) | Mục 25.8 | `results/.../viz/pr_curve.png`, `metrics.f1` không null |
| P1.13 | Ablation d_state (8/16/32/64) và expand (1/2/4) | Mục 26.1, 26.2 | `summary.csv` riêng cho từng ablation, ≥1 seed pilot |

### Phase P2 (nếu còn thời gian)

| # | Task |
|---|---|
| P2.1 | B5 (SSG đa scale) |
| P2.2 | B6 (YOLO11 + SSG) |
| P2.3 | Dataset thứ 3 (Cityscapes TL++ / BDD100K) |
| P2.4 | Edge deployment (Jetson) |
| P2.5 | Ablation Sequence Length (20x20/40x40/80x80) — Mục 26.3 |
| P2.6 | Ablation Gate Placement (Before/Inside/After Neck) — Mục 26.4 |
| P2.7 | Energy Consumption, TensorRT Benchmark, Jetson Deployment |

**AGENT TASK**: không bắt đầu P1 khi P0 chưa `DONE` toàn bộ; không bắt đầu P2 khi P1 chưa `DONE` toàn bộ. Nếu bị block bởi tài nguyên (GPU/dataset access), agent chuyển sang task logic-only kế tiếp trong cùng phase thay vì nhảy sang phase sau.

---

## 14. LỖI THƯỜNG GẶP KHI TÍCH HỢP MAMBA VÀO DETECTOR (agent cần biết trước, tránh mất thời gian debug)

1. **Thiếu `--no-build-isolation` khi cài `mamba-ssm`** → build sai kernel hoặc dùng nhầm torch-cpu. Luôn cài đúng theo Mục 2.2.
2. **Precision**: theo README gốc, SSM nhạy với recurrent dynamics ở precision thấp — nếu dùng mixed-precision training (AMP) của Ultralytics, theo dõi kỹ NaN loss ở giai đoạn đầu train B3/B4; nếu instability xảy ra, thử giữ tham số SSM ở fp32 (giữ pattern AMP chuẩn: params fp32, cast fp16 khi cần) thay vì fp16 toàn bộ.
3. **Initialization của `Δ` (dt_proj bias)**: kế thừa từ S4, có phạm vi init riêng theo thiết kế gốc. Nếu training framework có post-init hook (ví dụ zero hết bias `nn.Linear`), hook đó có thể vô tình ghi đè lên init đặc biệt này của Mamba — agent phải kiểm tra thứ tự init hook trong `models/registry.py`, đảm bảo không có global bias-zeroing chạy sau khi `Mamba(...)` đã khởi tạo.
4. **Shape mismatch B/C/H/W vs B/L/C**: lỗi phổ biến nhất khi wrap CNN feature map vào Mamba (vốn thiết kế cho sequence). Luôn viết test round-trip (Mục 9) trước khi tích hợp vào pipeline train thật.
5. **Non-selective patch (B4) làm sai lệch param count**: nếu implement B4 bằng cách thay hẳn bằng `nn.Conv1d` thay vì patch đúng trên `Mamba` gốc, kết quả không còn là "SSM non-selective" mà là một kiến trúc khác hẳn — làm hỏng tiêu chí (d) Mục 3 research plan. Bắt buộc patch trên chính instance `Mamba`, xem 3.1.
6. **Ultralytics API đổi theo version**: không hardcode layer index của P3/P4/P5 từ trí nhớ — luôn chạy `scripts/inspect_yolo26_layers.py` để lấy index thật của version đang cài (xem Mục 5, DONE WHEN #1).

---

## 15. TÀI LIỆU THAM CHIẾU BẮT BUỘC ĐỌC TRƯỚC KHI CODE

- `state-spaces/mamba` README + `mamba_ssm/modules/mamba_simple.py` + `mamba_ssm/ops/selective_scan_interface.py` — bắt buộc đọc trước khi implement Mục 3 (đặc biệt phần non-selective patch, Mục 3.1).
- Ultralytics YOLO26 docs (bản đang cài, không phải bản nhớ từ training data) — bắt buộc đọc trước Mục 5.
- `ContextMamba_Research_Plan_Final.md` — nguồn duy nhất cho mọi ngưỡng định lượng (tiêu chí (a)-(e) Mục 3, bucket size Mục 5, ablation table Mục 10) — **không tự suy luận lại các con số này**, luôn tra cứu lại file đó khi viết docstring/comment giải thích "vì sao".

---

## 16. GHI CHÚ CUỐI

Tài liệu này là spec sống — khi có quyết định kỹ thuật mới phát sinh trong lúc code (ví dụ đổi `reduction_ratio` mặc định của B1 sau khi `param_flot_check` chạy xong), agent cập nhật lại đúng mục tương ứng trong file này (không chỉ trong code/config), để tài liệu luôn phản ánh đúng trạng thái thực thi — tránh tình trạng "spec nói một đằng, code chạy một nẻo" khi có agent/người khác tiếp tục dự án sau này.

---

## 17. FALLBACK & ERROR RECOVERY POLICY (bắt buộc — không phải "nice to have")

Nguyên tắc chủ đạo: **một lỗi bị nuốt âm thầm (silent failure) nguy hiểm hơn một lỗi crash rõ ràng**, vì lỗi âm thầm có thể tạo ra số liệu trông hợp lệ nhưng sai — phá hỏng toàn bộ chuỗi bằng chứng khoa học (xem PROJECT_SPEC.md Mục 2.3). Mọi fallback dưới đây phải **log rõ** hành động tự động đã thực hiện, không chỉ tự sửa và chạy tiếp như không có gì.

### 17.1. GPU Out-of-Memory (OOM)

- Bắt `torch.cuda.OutOfMemoryError` (hoặc `RuntimeError` chứa "CUDA out of memory") ở vòng lặp train step.
- Fallback tự động: gọi `torch.cuda.empty_cache()`, giảm `batch_size` hiện tại đi một nửa (tối thiểu còn 1), retry step đó — tối đa **3 lần giảm**.
- Nếu vẫn OOM ở `batch_size=1`: dừng job này (không dừng cả `run_ablation.py` batch — xem 17.4), ghi `status.json = "FAILED"`, lý do `"OOM_UNRECOVERABLE"`.
- **Bắt buộc ghi vào `config_resolved.yaml`** giá trị `batch_size` thực tế cuối cùng đã dùng (khác giá trị config gốc nếu có auto-giảm) — nếu không ghi, kết quả không tái lập được (vi phạm PROJECT_SPEC Mục 2.5).
- Không tự động tăng lại `batch_size` giữa các seed của cùng 1 ablation — mỗi seed dùng `batch_size` cố định đã log, để so sánh giữa seed công bằng.

### 17.2. Lỗi tải dataset / download script (`download_bosch.sh`, `download_dtld.sh`)

- Retry với exponential backoff: 3 lần, delay 5s → 15s → 45s, trước khi coi là fail hẳn.
- Verify checksum (SHA256, agent tự tính và lưu vào `configs/_dataset_checksums.yaml` lần tải thành công đầu tiên) sau mỗi lần tải — nếu mismatch, xoá file lỗi và retry, không giữ file corrupt lại rồi dùng nhầm.
- Nếu server hỗ trợ HTTP Range request, resume phần đã tải (không tải lại từ đầu mỗi lần retry) — nếu không rõ server có hỗ trợ, mặc định tải lại từ đầu, không giả định.
- Sau khi hết retry mà vẫn fail: script exit code ≠ 0 kèm message rõ URL/step nào fail, và ghi `BLOCKED-ON-RESOURCE` vào `docs/failure_log.md` (Mục 17.7) — **không** để pipeline downstream (data pipeline, training) chạy tiếp với dataset thiếu/rỗng.

### 17.3. Training bị ngắt giữa chừng (crash, kill, mất điện, hết giờ cluster job)

- `train.py` phải checkpoint `checkpoints/last.pt` (state_dict model + optimizer + scheduler + epoch hiện tại + seed state của `torch`/`numpy`/`random`) sau **mỗi epoch**, không chỉ lúc kết thúc.
- Hỗ trợ flag `--resume`: nếu `checkpoints/last.pt` tồn tại và `status.json` đang ở `"RUNNING"` (nghĩa là job trước bị ngắt, không kết thúc sạch), `train.py --resume` load lại đúng epoch/optimizer state, tiếp tục — **không train lại từ epoch 0**.
- Trước khi resume, verify `config_resolved.yaml` đã lưu khớp với config đang được gọi lại (hash config) — nếu lệch, refuse resume và báo lỗi rõ ràng (tránh resume nhầm config khác vào checkpoint của config khác).
- `status.json` chuyển `"RUNNING"` ngay khi bắt đầu, chỉ chuyển `"SUCCESS"` sau khi `evaluate.py` ghi xong `metrics.json` đúng schema — nếu process chết giữa đường, `status.json` vẫn ở `"RUNNING"`, đây chính là cờ báo cho `--resume` ở lần chạy sau.

### 17.4. Một job lỗi trong `run_ablation.py` không được làm hỏng cả batch

- Mỗi job (1 tổ hợp model×dataset×seed) chạy trong try/except riêng ở tầng orchestration.
- Job fail (do OOM không phục hồi được, dataset lỗi, NaN abort...) → ghi vào `results/{ablation_id}/failed_jobs.log` (dòng gồm: run_id, lý do, timestamp), **tiếp tục job kế tiếp**, không dừng cả batch.
- Cuối batch, `aggregate_results.py` **PHẢI refuse tính mean±std/CI** cho bất kỳ cấu hình nào thiếu seed (ví dụ ablation cần n=3 mà chỉ có 2 seed SUCCESS) — raise lỗi rõ liệt kê seed nào thiếu, không âm thầm tính trên seed còn lại (vi phạm research contract PROJECT_SPEC Mục 5.6 về n≥3). `summary.csv`/`summary.md` phải có cột riêng ghi rõ "N seed hoàn thành / N seed yêu cầu" cho mỗi dòng.

### 17.5. NaN/Inf loss trong quá trình train (đặc biệt B3/B4 — xem Mục 14.2)

- Theo dõi loss mỗi step; nếu NaN/Inf xuất hiện **3 step liên tiếp**, tự động abort training job đó (không phải toàn bộ chương trình).
- Trước khi abort: dump vào `results/.../nan_debug/` gồm batch input gần nhất (ảnh + annotation), state_dict tại step đó, và giá trị loss 10 step gần nhất — để debug sau, không cần train lại để tái hiện.
- Ghi `status.json = "FAILED"`, lý do `"NAN_LOSS"`. Job này **không** được có `metrics.json` — nếu `evaluate.py` vô tình được gọi trên checkpoint hỏng, phải tự kiểm tra `status.json` trước và refuse eval nếu không phải `"SUCCESS"`.
- Đây không phải lỗi cần "sửa cho ra số đẹp" (xem PROJECT_SPEC Mục 2.4) — nếu B3 liên tục NaN mà B0 không, đó là finding kỹ thuật cần ghi vào `CHANGELOG_RESEARCH.md`/discussion, không phải lý do để lặng lẽ đổi hyperparameter rồi chạy lại như thể lần đầu.

### 17.6. Chống chạy trùng / ghi đè kết quả

- Mỗi job tạo file `.lock` trong `output_dir` ngay khi bắt đầu (chứa PID + timestamp), xoá khi kết thúc (SUCCESS hoặc FAILED đều xoá lock, chỉ giữ `status.json`).
- Nếu `train.py` được gọi với `output_dir` đã có `status.json = "SUCCESS"`: refuse chạy lại, in rõ "run đã SUCCESS, dùng `--force` để chạy đè" — không âm thầm ghi đè kết quả cũ (một kết quả cũ bị đè mất không dấu vết là vi phạm reproducibility, PROJECT_SPEC Mục 2.5).
- Nếu có `.lock` còn "sống" (PID đang chạy thật) mà lại gọi cùng `output_dir`: refuse, tránh 2 process ghi đồng thời vào cùng checkpoint/log.

### 17.7. `docs/failure_log.md` — nhật ký lỗi tự sinh

**AGENT TASK**: mọi lần một script hạ tầng (download, setup_env, leakage check) fail hẳn (không tự phục hồi được) phải append 1 dòng vào `docs/failure_log.md` theo format:

```
## [YYYY-MM-DD HH:MM] <script/job> — <loại lỗi>
- Context: <run_id hoặc bước cụ thể>
- Nguyên nhân: <message lỗi gốc, không diễn giải lại>
- Đã tự phục hồi: <có/không, hành động cụ thể nếu có>
- Cần người can thiệp: <có/không, việc cụ thể cần làm>
```

File này khác `CHANGELOG_RESEARCH.md` (PROJECT_SPEC Mục 5) — `failure_log.md` ghi lỗi kỹ thuật/hạ tầng, `CHANGELOG_RESEARCH.md` ghi thay đổi tiêu chí/thiết kế khoa học. Không trộn 2 loại vào 1 file.

**DONE WHEN**: `tests/test_nan_abort.py` và `tests/test_resume_from_checkpoint.py` (Mục 9) pass; `run_ablation.py` chạy trên 1 batch giả lập có chèn sẵn 1 config lỗi cố ý (ví dụ dataset path sai) vẫn hoàn thành các job còn lại và `failed_jobs.log` ghi đúng đúng 1 dòng.

---

## 18. INTEGRATION & END-TO-END TESTS (bổ sung Mục 9 — Mục 9 chỉ cover unit test logic thuần)

Unit test (Mục 9) verify từng hàm/module độc lập; mục này verify **các module ghép lại chạy đúng luồng thật**, kể cả đường lỗi (không chỉ đường happy-path).

| File | Kiểm tra | Vì sao cần (không chỉ unit test là đủ) |
|---|---|---|
| `tests/integration/test_e2e_dry_run.py` | `train.py --fast_dev_run` → `evaluate.py` trên checkpoint vừa tạo → `metrics.json` đúng schema Mục 10, toàn bộ trên dummy data/CPU | Unit test từng hàm pass không đảm bảo pipeline ghép lại không lỗi shape/type ở điểm nối giữa module |
| `tests/integration/test_resume_e2e.py` | Kill process training thật (SIGKILL) ở step ngẫu nhiên, gọi lại `--resume`, so sánh checkpoint cuối với 1 lần train liên tục không bị kill (trên dummy data, cùng seed) — 2 kết quả phải giống trong tolerance nhỏ | Test crash-recovery cần mô phỏng crash thật (kill process), không thể unit-test bằng mock hàm đơn lẻ |
| `tests/integration/test_ablation_partial_failure.py` | Chạy `run_ablation.py --which a1_scale --dry_run=false` trên bộ config giả có 1 config cố ý lỗi (path dataset sai) → assert batch không dừng, `failed_jobs.log` đúng, `aggregate_results.py` refuse tính CI cho config thiếu seed | Đây chính là Mục 17.4 — cần test tích hợp vì liên quan tương tác giữa orchestrator + aggregator |
| `tests/integration/test_config_override_matrix.py` | Với mỗi 1 trong 7 file `configs/model/*.yaml`, Hydra dry-run resolve config không lỗi thiếu field (mở rộng DONE WHEN của Mục 12 thành test tự động, không chỉ chạy tay 1 lần) | Mục 12 hiện chỉ có DONE WHEN thủ công — cần test để không bị regress khi thêm model mới |
| `tests/integration/test_leakage_gate_blocks_train.py` | Xoá/làm hỏng leakage report → gọi `train.py` → assert refuse chạy đúng như mô tả Mục 6.3/7.1 bước 1 (test đường lỗi, không chỉ đường leakage-pass) | Mục 6.3 mô tả hành vi refuse nhưng chưa có test tự động cho chính hành vi refuse đó |

**AGENT TASK**: các test integration chạy chậm hơn unit test (có training step thật, dù rất ngắn trên dummy data) — tách riêng thành `pytest -m integration`, không chạy chung mặc định với `pytest tests/` (unit test, nhanh). CI (`.github/workflows/test.yml`) chạy cả 2 nhóm nhưng ở step riêng, để fail unit test báo nhanh, không phải đợi integration test chạy xong mới biết.

**DONE WHEN**: `pytest tests/ -m "not integration"` (unit) và `pytest tests/ -m integration` (integration) đều pass trên CPU trước khi agent chuyển sang Phase P0.6 (train B0 thật, Mục 13).

---

## 19. LOGGING STANDARD

Để `docs/failure_log.md`, `train.log`, và log console nhất quán, dễ grep khi debug nhiều run song song:

- Mọi log line bắt buộc có prefix `[run_id] [LEVEL]` — ví dụ `[b3__bosch__p3__row_major__seed0] [WARNING] batch_size auto-reduced 16->8 (OOM)`.
- `LEVEL` dùng đúng 4 mức: `INFO` (tiến trình bình thường), `WARNING` (fallback tự động đã kích hoạt — xem Mục 17), `ERROR` (job fail, đã ghi `status.json=FAILED`), `CRITICAL` (lỗi hạ tầng ảnh hưởng nhiều job, ví dụ dataset mount lỗi) — không tự sáng tạo thêm level khác.
- Không log giá trị số liệu mAP/loss dạng tự do trong text — mọi số liệu dùng để so sánh phải đi qua `metrics.json`/`efficiency` (Mục 10); log text chỉ để debug tiến trình, không dùng log text làm nguồn số liệu cho báo cáo (tránh lệch số giữa log và file kết quả chính thức).

**AGENT TASK**: implement 1 hàm logging helper chung (`src/tinylight_mamba/logging_utils.py`) dùng xuyên suốt `train.py`, `evaluate.py`, `run_ablation.py`, script download — không để mỗi file tự `print()` theo format khác nhau.

**DONE WHEN**: `grep -E "^\[.+\] \[(INFO|WARNING|ERROR|CRITICAL)\]"` khớp 100% số dòng log sinh ra từ 1 lần `train.py --fast_dev_run`.

---

## 20. STATISTICAL SIGNIFICANCE TESTING (bổ sung theo Evaluation Review 2026-07-23 — P0, bắt buộc)

Lý do bắt buộc: `Δ mAP = +1.2` không tự nó là bằng chứng khoa học nếu không đi kèm ý nghĩa thống kê — đây là câu hỏi Q1 mà reviewer CVPR/ICCV/ECCV/TITS gần như chắc chắn hỏi (xem `Cải thiện Mamba.md` Mục 6).

### 20.1. `src/tinylight_mamba/eval_extra/statistics.py`

**AGENT TASK**: implement, input là 2 tập số liệu mAP (hoặc bất kỳ metric nào) theo từng seed của 2 cấu hình cần so sánh (ví dụ B0 vs B3, n=3 mỗi bên — hoặc nhiều hơn nếu agent chạy thêm seed):

```python
from scipy import stats

def paired_ttest(scores_a: list[float], scores_b: list[float]) -> dict:
    """Paired t-test — dùng khi 2 tập số liệu cùng seed (matched pairs)."""
    t_stat, p_value = stats.ttest_rel(scores_a, scores_b)
    return {"test": "paired_ttest", "t_stat": t_stat, "p_value": p_value}

def wilcoxon_signed_rank(scores_a: list[float], scores_b: list[float]) -> dict:
    """Non-parametric fallback. Với n=3, Wilcoxon gần như không đủ mẫu để có
    p-value ý nghĩa — agent PHẢI ghi rõ cảnh báo này trong output, không chỉ
    in con số suông (xem 20.2)."""
    stat, p_value = stats.wilcoxon(scores_a, scores_b)
    return {"test": "wilcoxon_signed_rank", "stat": stat, "p_value": p_value}

def cohens_d(scores_a: list[float], scores_b: list[float]) -> float:
    """Effect size — quan trọng hơn p-value khi n nhỏ (n=3), vì p-value với
    n nhỏ không ổn định. Cohen's d cho biết độ lớn khác biệt tính theo std gộp."""
    import numpy as np
    diff = np.mean(scores_b) - np.mean(scores_a)
    pooled_std = np.sqrt((np.std(scores_a, ddof=1)**2 + np.std(scores_b, ddof=1)**2) / 2)
    return diff / pooled_std if pooled_std > 0 else float("nan")
```

**Ràng buộc quan trọng (agent không được bỏ qua)**:
- n=3 (mức tối thiểu pre-registered ở `PROJECT_SPEC.md`) là mẫu rất nhỏ cho bất kỳ test thống kê nào — `p_value` với n=3 dễ gây hiểu nhầm nếu đọc một mình. **Luôn báo cáo song song `cohens_d` và CI 95% (Mục 10 gốc) cùng `p_value`**, không chỉ in `p_value` riêng lẻ. Nếu paper cần kết luận mạnh, khuyến nghị agent đề xuất tăng seed lên n≥5 cho các ablation dùng làm bằng chứng chính (A3, A4, A5) — ghi đề xuất này vào `CHANGELOG_RESEARCH.md` mục "Proposed, not yet approved" (không tự ý tăng seed ngầm mà không ghi log).
- Không chạy statistical test trên seed thiếu (job FAILED) — refuse giống nguyên tắc Mục 17.4.
- `aggregate_results.py` (Mục 10) gọi cả 3 hàm trên cho mỗi cặp so sánh cần trong `summary.md` (B0 vs B3 là bắt buộc; B3 vs B1/B2 cho tiêu chí (c); B3 vs B4 cho tiêu chí (d)).

**DONE WHEN**: `tests/test_statistics.py` verify cả 3 hàm trên dữ liệu giả có kết quả đã biết trước (2 mảng giống hệt nhau → `p_value` gần 1.0, `cohens_d` gần 0; 2 mảng cách biệt lớn, phương sai nhỏ → `p_value` nhỏ, `cohens_d` lớn).

---

## 21. ERROR ANALYSIS (P0, bắt buộc)

Trả lời câu hỏi Q2 (`Cải thiện Mamba.md` Mục 6): **model sai ở đâu?**

### 21.1. `src/tinylight_mamba/eval_extra/error_analysis.py`

**AGENT TASK**: sau khi `evaluate.py` chạy xong (có predictions + ground truth đã match theo IoU), phân loại:

```
False Positive: tail_light | reflection | street_lamp | traffic_sign | other
False Negative: too_tiny | heavy_occlusion | night | motion_blur | backlight | other
```

Phân loại tự động dùng kết hợp (a) heuristic ảnh (Laplacian variance cho motion blur, tương phản cho backlight), (b) metadata có sẵn (occlusion/condition_tags nếu dataset cung cấp), (c) nếu không phân loại được rõ ràng, gán vào `other` — **không được ép logic để giảm số lượng `other` xuống 0**; `other` cao là tín hiệu trung thực cho biết heuristic chưa đủ tốt, phải ghi nhận vào `docs/failure_log.md`.

Agent phải đọc thực tế nhãn metadata mà `bosch_dataset.py`/`dtld_dataset.py` (Mục 6.2) cung cấp trước khi hardcode nhóm nào khả dụng — nếu dataset không có nhãn occlusion/condition, nhóm tương ứng để `null`, không suy diễn.

**DONE WHEN**: `tests/test_error_taxonomy.py` verify mỗi FP/FN test case tổng hợp (dummy) rơi đúng 1 nhóm duy nhất (không chồng lấp), tổng số case trong `fp_by_cause`/`fn_by_cause` khớp đúng tổng FP/FN thật từ evaluate.py.

---

## 22. FAILURE CASE GALLERY (P0, bắt buộc)

### 22.1. `src/tinylight_mamba/eval_extra/failure_gallery.py`

**AGENT TASK**: dựa trên output Mục 21, trích ảnh + overlay (GT xanh, prediction đỏ) cho 6 nhóm: `Missed Tiny, Wrong Color, Wrong Class, False Positive, Heavy Occlusion, Extreme Lighting`. Mỗi nhóm lấy tối đa 8-10 ảnh, ưu tiên case "khó nhất" (confidence cao nhất cho FP, GT area nhỏ nhất cho Missed Tiny), không lấy ngẫu nhiên.

Output: `results/{ablation_id}/.../failure_gallery/{group_name}/*.png` + `failure_gallery/index.md`.

**Ràng buộc license**: nếu Bosch giới hạn công bố lại ảnh gốc, ghi chú rõ trong `index.md` trước khi coi gallery là artifact công khai được.

**DONE WHEN**: `results/.../failure_gallery/` có đủ 6 thư mục con, mỗi thư mục ≥8 ảnh (nếu nhóm có ít hơn 8 case thật, lấy hết và ghi rõ số lượng thật, không lặp ảnh cho đủ số).

---

## 23. COMPLEXITY ANALYSIS (P0, bắt buộc)

Trả lời câu hỏi Q3/Q6 (`Cải thiện Mamba.md` Mục 2.4, 6): vì sao scan strategy không làm tăng complexity quá nhiều.

### 23.1. `src/tinylight_mamba/eval_extra/complexity_analysis.py`

**AGENT TASK**: tính (theo công thức lý thuyết, không phải profiler) độ phức tạp, với `N = H×W`:

```python
def theoretical_complexity(H: int, W: int, C: int, kernel_size: int = 3) -> dict:
    N = H * W
    return {
        "conv":           {"formula": "O(k^2 * H * W * C^2)", "flops_order": kernel_size**2 * N * C**2},
        "self_attention": {"formula": "O((H*W)^2 * C)",       "flops_order": (N**2) * C},
        "selective_scan": {"formula": "O(H*W * C * d_state)", "flops_order": N * C},
    }
```

**AGENT TASK**: sinh `docs/complexity_analysis.md` (tự sinh, không viết tay): (1) bảng so sánh 3 công thức tại kích thước P3/P4/P5 thật (lấy từ `configs/_yolo26_layer_map.yaml`, Mục 5); (2) giải thích selective_scan tuyến tính theo N trong khi self_attention bậc hai — lý do lý thuyết bổ sung cho GFLOPs đo thực tế (`param_flop_report.json`, Mục 4.3); (3) đối chiếu lý thuyết vs đo thực tế — nếu mâu thuẫn xu hướng, ghi vào `CHANGELOG_RESEARCH.md`, không che giấu.

**DONE WHEN**: `tests/test_complexity_formula.py` verify công thức cho ≥3 cặp `(H,W,C)` khác nhau (gồm 1 cặp N rất lớn để thấy rõ chênh lệch bậc hai vs tuyến tính); `docs/complexity_analysis.md` sinh không lỗi sau khi `configs/_yolo26_layer_map.yaml` tồn tại.

---

## 24. ROBUSTNESS BENCHMARK (⚠ CHỜ DUYỆT — xem ghi chú dưới, KHÔNG phải P0 mặc định)

> **[SỬA — rà soát 2026-07-24]** Mục này đưa toàn bộ Mục 24 vào P0 bắt buộc trong bản v3, nhưng đây là **một trục thực nghiệm hoàn toàn mới ngoài A1-A8** — `PROJECT_SPEC.md` Mục 5 item 4 khoá cứng danh sách ablation, và Mục 8 (Non-goals) cấm thêm ablation mới mà không ghi `CHANGELOG_RESEARCH.md` trước. `EVAL_REVIEW_INTEGRATION.md` Mục 2 (dòng 2.5) đã phân loại đúng đây là **Nhóm B** — đề xuất xếp **A9, ưu tiên P2 (stretch)**, không phải P0. Việc v3 tự ý xếp thành P0.13 mà không qua bước ghi changelog/xin duyệt là sai quy trình.
> **Hành động bắt buộc trước khi code phần này**: ghi entry vào `CHANGELOG_RESEARCH.md` theo mẫu ở `EVAL_REVIEW_INTEGRATION.md` Mục 3.3, và **dừng, chờ người phụ trách dự án duyệt**. Trong lúc chờ, KHÔNG dùng việc thiếu Robustness Benchmark để chặn việc coi B0-B3 (P0.6-P0.8 cùng P0.9-P0.12) là Research-Done — chỉ có tiêu chí (a)-(e) mới quyết định rigor của core hypothesis, Robustness là bằng chứng bổ sung thuyết phục reviewer, không phải điều kiện khoá P0→P1.

Trả lời câu hỏi Q3 (`Cải thiện Mamba.md` Mục 6): có robust với điều kiện thực tế không?

### 24.1. `src/tinylight_mamba/eval_extra/robustness.py`

**AGENT TASK**: implement 8 loại corruption, mỗi loại ≥3 mức severity (tham số cụ thể ghi vào `configs/_robustness_severity.yaml` tự sinh, không hardcode ẩn):

```
gaussian_noise, motion_blur, jpeg_compression, brightness, contrast, gamma, rain, fog
```

`rain/fog` là synthetic approximation (overlay heuristic) — **ghi rõ trong docstring/paper đây không phải rain/fog thật**.

**AGENT TASK**: `evaluate.py` (Mục 7.2) hỗ trợ flag `--robustness_eval` — eval lại trên cùng tập test gốc đã áp mỗi corruption × severity, ghi vào `metrics.json["robustness"][corruption_name]`.

**Ràng buộc quan trọng**: corruption chỉ áp dụng tại eval, không trộn vào training augmentation mặc định của B0/B3 (tránh confound giữa "học từ augmentation" và "robust từ kiến trúc").

**DONE WHEN**: `tests/test_robustness_pipeline.py` verify 8 loại corruption chạy không lỗi trên ảnh dummy ở cả 3 severity, shape không đổi; sau khi chạy `evaluate.py --robustness_eval` trên B0 và B3, `metrics.json["robustness"]` có đủ 8×3 entry không null.

---

## 25. NHÓM P1 BỔ SUNG (calibration, occlusion, day/night, fine-grained bucket, gate statistics, feature viz, memory, PR curve)

**25.1 Calibration** (`eval_extra/calibration.py`): tính ECE (15 bins mặc định), vẽ Reliability Diagram + Confidence Histogram từ confidence + correctness (IoU match). DONE WHEN: `calibration.ece` trong `metrics.json`, ảnh lưu ở `results/.../calibration/`.

**25.2 Occlusion Analysis** (`eval_extra/occlusion_eval.py`): nếu dataset có nhãn occlusion, chia `fully_visible/partial_occlusion/heavy_occlusion`, báo P/R/mAP50 riêng từng nhóm. Nếu không có nhãn gốc, dùng heuristic (IoU giữa bbox chồng lấp) và ghi rõ là heuristic trong `docs/annotation_mismatch_report.md`.

**25.3 Fine-grained Tiny Bucket** (⚠ CHỜ DUYỆT — `EVAL_REVIEW_INTEGRATION.md` Mục 2, dòng 3.3 phân loại đây là **Nhóm B**, vì đụng trực tiếp định nghĩa size bucket khoá cứng ở `PROJECT_SPEC.md` Mục 5 item 2. Ghi `CHANGELOG_RESEARCH.md` trước khi code, dù mục đích chỉ là exploratory): mở rộng `size_bucket.py` thêm `fine_tiny_bucket_of(area)` chia `0-8/8-12/12-16/16-20px` — chỉ chia nhỏ **bên trong** bucket tiny cho mục đích phân tích, không thay thế bucket chính dùng cho tiêu chí (a)-(e) (Mục 5 quyết định đã chốt không đổi), và **không được dùng trong báo cáo tiêu chí (a)-(e) chính thức**, chỉ dùng làm phân tích bổ trợ.

**25.4 Day/Night/Weather Evaluation**: dùng `condition_tags` thật từ Mục 6.2, mở rộng `ap_by_condition` theo mọi tag thực tế có trong metadata (không giới hạn cứng "day/night"), liệt kê tag khả dụng trong `docs/annotation_mismatch_report.md`.

**25.5 Gate Statistics** (`viz/gate_statistics.py`): thêm histogram/mean/variance/entropy của `σ(g)` theo channel, so sánh batch nhiều object Tiny vs chỉ Large — **vẫn chỉ là bằng chứng bổ trợ, không thay thế Ablation A5** (giữ nguyên tắc Mục 11.1).

**25.6 Memory Benchmark** (`eval_extra/memory_profile.py`): dùng `torch.cuda.max_memory_allocated()` đo `peak_gpu_memory_mb_train`, `peak_gpu_memory_mb_infer`, ước lượng `activation_memory_mb` qua forward hook. Ghi vào `efficiency` (schema Mục 10).

**25.7 Feature Visualization** (`viz/feature_embedding.py`): trích feature tại SSG (trước/sau residual) trên tập mẫu cố định (seed cố định để tái lập), giảm chiều bằng t-SNE + UMAP + PCA (cả 3), tô màu theo size bucket.

**25.8 PR Curve + F1**: `evaluate.py` xuất PR curve đầy đủ, F1 tại điểm tối ưu, lưu `pr_curve.png` + `metrics.f1`.

**DONE WHEN (chung Mục 25)**: mỗi mục con có ≥1 test/DONE WHEN kiểm chứng tự động hoặc file output đúng vị trí; trường hợp thiếu metadata dataset phải ghi `BLOCKED-ON-RESOURCE`, không bịa dữ liệu.

---

## 26. ABLATION BỔ SUNG (theo Evaluation Review Mục 4) — ⚠ TOÀN BỘ MỤC NÀY LÀ NHÓM B, CHỜ DUYỆT

> **[SỬA — rà soát 2026-07-24]** `d_state`/`expand`/Gate Placement là các biến ablation hoàn toàn mới ngoài A1-A7 đã khoá (`PROJECT_SPEC.md` Mục 5 item 4). `EVAL_REVIEW_INTEGRATION.md` Mục 2 (dòng 4.1, 4.2, 4.4) phân loại cả 3 là **Nhóm B — cần xin duyệt trước**, đề xuất gộp thành **A10 (d_state × expand), P2 stretch** — không phải P1 như v3 đã ghi ở 26.1/26.2 dưới đây. Riêng Gate Placement còn có **cảnh báo xung đột Non-goal**: `PROJECT_SPEC.md` Mục 8 cấm "redesign backbone/neck YOLO26", và thử nhiều vị trí gate quanh neck có nguy cơ bị coi là bắt đầu redesign neck. **Trước khi code bất kỳ mục nào trong Mục 26**: ghi entry `CHANGELOG_RESEARCH.md` theo mẫu `EVAL_REVIEW_INTEGRATION.md` Mục 3.3 và chờ người phụ trách dự án duyệt — không tự ý chạy như một phần core pipeline (`PROJECT_SPEC.md` Mục 8). 26.3 (Sequence Length) là ngoại lệ — theo `EVAL_REVIEW_INTEGRATION.md` dòng 4.3, đây **không phải ablation mới** mà chỉ là cách đọc lại kết quả A1 đã có theo trục khác, nên không cần duyệt.

**26.1 `d_state`** (đề xuất P2, KHÔNG phải P1 — xem cảnh báo trên): `configs/experiment/a_dstate/*.yaml`, biến thiên `model.d_state ∈ {8,16,32,64}`, cố định scale/scan đã chốt từ A1/A2, ≥1 seed pilot, báo trade-off Accuracy vs GFLOPs.

**26.2 `expand`** (đề xuất P2, KHÔNG phải P1 — xem cảnh báo trên): tương tự, `configs/experiment/a_expand/*.yaml`, `model.expand ∈ {1,2,4}`.

**26.3 Sequence Length** (P2, không cần duyệt — chỉ là cách đọc lại A1, không phải ablation mới): đánh giá tại độ phân giải `20x20/40x40/80x80`, chỉ sau P1.

**26.4 Gate Placement** (P2, chờ duyệt — xem cảnh báo Non-goal ở trên): so sánh `Before Neck / Inside Neck / After Neck` (khác biến `scale` P3/P4/P5 ở Mục 5 — đây là biến vị trí theo chiều sâu kiến trúc), cần mở rộng `yolo26_wrapper.py`, chỉ sau P1, và chỉ sau khi CHANGELOG_RESEARCH.md ghi rõ đây vẫn là "chèn gate tại điểm nối cố định của neck có sẵn", không phải sửa cấu trúc neck.

**Nguyên tắc chung**: mọi ablation mới tuân thủ "cô lập biến số" (Mục 8) — chỉ biến thiên đúng 1 biến, giữ nguyên các biến đã chốt từ ablation trước theo đúng thứ tự Mục 13.

---

## 27. NGUỒN GỐC CÁC MỤC BỔ SUNG (20-26)

Mục 20-26 thêm vào dựa trên `Cải thiện Mamba.md` (Technical Review, 2026-07-23) nhằm nâng chuẩn evaluation đủ thuyết phục cho reviewer venue A* (CVPR/ICCV/ECCV) hoặc IEEE TITS. Mức ưu tiên P0/P1/P2 giữ nguyên theo đề xuất gốc (Mục 7 file review), đã tích hợp vào bảng lộ trình Mục 13.

Nguyên tắc áp dụng: Mục 20-24 (P0) là **điều kiện cần** trước khi coi P0 hoàn thành — không tick `[x]` P0.6-P0.8 ở `CONTEXT.md` nếu P0.9-P0.13 tương ứng chưa Research-Done, vì thiếu chúng đồng nghĩa chưa đủ rigor theo triết lý `PROJECT_SPEC.md` Mục 1-2.
