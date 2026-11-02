#!/usr/bin/env bash
# Sync tinylight-mamba code to sol1 (SSH key auth only — never embed passwords).
#
# Prerequisites:
#   ssh-keygen -t ed25519 -C "tinylight-sol1"
#   ssh-copy-id -p 8000 huydq@sol1.swin.edu.vn
# Optional ~/.ssh/config:
#   Host sol1
#     HostName sol1.swin.edu.vn
#     User huydq
#     Port 8000
#     IdentityFile ~/.ssh/id_ed25519
set -euo pipefail

# Prefer absolute host when ~/.ssh/config Host sol1 is missing.
HOST="${SOL1_HOST:-huydq@sol1.swin.edu.vn}"
PORT="${SOL1_PORT:-8000}"
IDENTITY="${SOL1_IDENTITY:-$HOME/.ssh/id_ed25519}"
# Production path on sol1 (watcher default); override with SOL1_REMOTE_DIR if needed.
REMOTE_DIR="${SOL1_REMOTE_DIR:-/mnt/data8tb/huydq/projects/tinylight-mamba}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SSH_CMD=(ssh -p "$PORT" -i "$IDENTITY" -o BatchMode=yes)

echo "Syncing $ROOT → ${HOST}:${REMOTE_DIR}"
rsync -avz --progress \
  --exclude '.git' \
  --exclude 'data/' \
  --exclude 'runs/' \
  --exclude 'results/' \
  --exclude '__pycache__' \
  --exclude '*.pt' \
  --exclude '.pytest_cache' \
  -e "ssh -p ${PORT} -i ${IDENTITY} -o BatchMode=yes" \
  "$ROOT/" "${HOST}:${REMOTE_DIR}/"

echo "Done. Launch on sol1 (mkdir log dir first):"
echo "  ssh -p ${PORT} -i ${IDENTITY} ${HOST} 'bash -s' < scripts/sol1_run_remaining.sh"
echo "Or interactive:"
echo "  ssh -p ${PORT} -i ${IDENTITY} ${HOST}"
echo "  cd ${REMOTE_DIR} && bash scripts/sol1_run_remaining.sh"
