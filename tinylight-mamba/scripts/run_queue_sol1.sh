#!/usr/bin/env bash
# Alias queue launcher on sol1 — always audits labels before train.
# Usage (on server): bash scripts/run_queue_sol1.sh [smoke|b0|a1|core|hybrid]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MODE="${1:-core}"
exec bash scripts/sol1_train.sh "${MODE}"
