# Code validation

- Local CPU: torch 2.14.1+cpu, ultralytics 8.4.175.
- Server CUDA: torch 2.6.0+cu124, ultralytics 8.4.175, mamba-ssm 2.2.4; RTX4090; CC=/usr/bin/gcc-12.
- `check_blocks.py`: tensor shapes, gate gradients, identity residual, zero/shifted/empty-box loss — PASS.
- `check_model.py`: disabled adapter equals baseline; NWD installed in both native E2E branches — PASS.
- `integration.py` CNN control CPU: synthetic 4 train / 4 val images, one epoch, optimizer, saved checkpoint, reload, predict and native eval — PASS.
- `cuda_smoke.py`: real Mamba2 forward/backward under AMP, half checkpoint round trip — PASS.

Resolved CUDA issues: head dimension 32 caused causal-conv channel-last stride alignment failures for the small hidden dimension. Head dimension 8 satisfies alignment; combined fused Mamba path remains disabled. Missing default C compiler fixed through explicit CC, without changing existing training jobs.

Data labels must quote `off` in YAML. Validation fails if YAML resolves it to a boolean. CPU fallback is only the explicitly named cnn_control; Mamba failures never silently become CNN.

These checks establish executable code, not detection accuracy. Full-size 1536 pilot, interrupted resume equivalence, parameter matching, shared-scorer numerical equivalence and GPU-exclusive latency remain required before interpreting scientific results. No ONNX/TensorRT support claimed.

- GPU synthetic Mamba + NWD end-to-end train/reload/predict/native eval — PASS (`/tmp/lumen-integration-6ej7hj2e`).
- During native JSON evaluation Ultralytics automatically installed faster-coco-eval. Subsequent package entry points explicitly disable YOLO_AUTOINSTALL to prevent implicit dependency changes.
