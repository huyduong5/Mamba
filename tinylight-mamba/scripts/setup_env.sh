#!/usr/bin/env bash
set -e

echo "=== TinyLight-Mamba Environment Setup ==="
echo ""

echo "[1/5] Installing PyTorch..."
pip install torch torchvision --quiet

echo "[2/5] Installing causal-conv1d..."
pip install "causal-conv1d>=1.4.0" --no-build-isolation --quiet || echo "WARNING: causal-conv1d optional, continuing..."

echo "[3/5] Installing mamba-ssm (Mamba-2 engine)..."
pip install "mamba-ssm>=2.2.0" --no-build-isolation --quiet || echo "WARNING: mamba-ssm requires CUDA GPU"

echo "[4/5] Installing ultralytics (YOLO26)..."
pip install "ultralytics>=8.3.0" --quiet

echo "[5/5] Installing project dependencies..."
pip install -e . --quiet

echo ""
echo "=== Setup complete! ==="
echo "Verify: python -c \"from ultralytics import YOLO; print('YOLO OK')\""
