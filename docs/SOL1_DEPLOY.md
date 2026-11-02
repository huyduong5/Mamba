# Deploy TinyLight-Mamba on sol1

**Never put passwords in this repo or in scripts.** Use SSH keys only.

## 1. SSH key (local machine)

```bash
ssh-keygen -t ed25519 -C "tinylight-sol1" -f ~/.ssh/id_ed25519_sol1
ssh-copy-id -i ~/.ssh/id_ed25519_sol1.pub -p 8000 huydq@sol1.swin.edu.vn
```

Add to `~/.ssh/config`:

```
Host sol1
  HostName sol1.swin.edu.vn
  User huydq
  Port 8000
  IdentityFile ~/.ssh/id_ed25519_sol1
```

Test: `ssh sol1 'nvidia-smi && df -h ~'`

## 2. Sync code

```bash
cd tinylight-mamba
bash scripts/sol1_sync.sh
```

## 3. Environment on sol1

```bash
ssh sol1
cd ~/tinylight-mamba
bash scripts/setup_env.sh
# Ensure CUDA matches causal-conv1d / mamba-ssm wheels
pip install -e ".[mamba,dev]"
```

## 4. Data

```bash
# From local (large — run once):
rsync -avz -e ssh ../bstld-DatasetNinja/ sol1:~/bstld-DatasetNinja/
# Or sync prepared YOLO data:
rsync -avz -e ssh data/bosch/ sol1:~/tinylight-mamba/data/bosch/

ssh sol1 'cd ~/tinylight-mamba && python scripts/prepare_bosch.py \
  --input ~/bstld-DatasetNinja --output data/bosch && \
  python scripts/verify_leakage.py --data-root data/bosch'
```

## 5. Train

```bash
ssh sol1
cd ~/tinylight-mamba
tmux new -s tinylight
bash scripts/sol1_train.sh smoke   # verify
bash scripts/sol1_train.sh core    # B0/A1/A4/A7 multi-seed + go-nogo
```

## 6. After Phase 4 GO

```bash
bash scripts/sol1_train.sh hybrid
python -m tinylight_mamba.run_ablation --which a5_context --seeds 0,1,2
```
