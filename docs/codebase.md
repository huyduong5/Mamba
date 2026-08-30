
# Codebase tham chiếu

## Mamba / State Space Models
- **Repository**: https://github.com/state-spaces/mamba
- **Mamba-2 (SSD)**: `mamba_ssm.modules.mamba2_simple` — engine chính của dự án (v4)
- **Mamba-3**: `mamba_ssm.modules.mamba3` — ablation engine version (P2.8, stretch)
- **Mamba-1 (S6)**: `mamba_ssm.modules.mamba_simple` — để so sánh (P2.8)

## YOLO26
- **Repository**: https://github.com/ultralytics/ultralytics
- **Paper**: arXiv:2606.03748 (Jocher et al., 2026)
- **Key features**: DFL-free, NMS-free đuôi one-to-one, STAL (Small-Target-Aware Label Assignment), MuSGD optimizer, Progressive Loss
- **P2 scale**: `ultralytics/cfg/models/26/yolo26-p2.yaml` (small-object head, stride ~4)

## Bosch BSTLD
- **Page**: https://hci.iwr.uni-heidelberg.de/node/6132
- **Description**: Bosch Small Traffic Lights Dataset — dataset core duy nhất cho P0-P1
