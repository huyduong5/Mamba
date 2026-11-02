# A5 Context Dependency

Train B3 once; evaluate with `--context-transform full|local_crop|context_masked`.

```bash
python -m tinylight_mamba.run_ablation --which a5_context --seeds 0,1,2
```

Transforms implemented in `src/tinylight_mamba/data/context_transform.py`.
