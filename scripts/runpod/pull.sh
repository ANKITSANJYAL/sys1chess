#!/usr/bin/env bash
# ON THE MAC: copy the pod's results back into ./runs (bench JSONs, logs, training.json and the
# trained models), then rebuild docs/RESULTS.md locally.
#   bash scripts/runpod/pull.sh <pod public ip> <ssh port>
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -eq 2 ] || { echo "usage: pull.sh <ip> <port>"; exit 2; }
KEY=${RUNPOD_SSH_KEY:-$HOME/.ssh/runpod_ed25519}
SSH="ssh -i $KEY -p $2 -o StrictHostKeyChecking=accept-new"

rsync -az --partial --stats --exclude "best_epoch/" --exclude ".setup-ok" -e "$SSH" \
  "root@$1:/workspace/sys1chess/runs/" runs/
uv run python -m sys1chess.bench --report
echo "pulled runs/ and rebuilt docs/RESULTS.md"
