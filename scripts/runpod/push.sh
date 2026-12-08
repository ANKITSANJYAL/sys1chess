#!/usr/bin/env bash
# ON THE MAC: copy the code (git-tracked files, as they are in the working tree) and the datasets
# to the pod over SSH. Models are NOT copied: setup.sh downloads them, pinned and hash-checked.
#   bash scripts/runpod/push.sh <pod public ip> <ssh port>
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -eq 2 ] || { echo "usage: push.sh <ip> <port>"; exit 2; }
KEY=${RUNPOD_SSH_KEY:-$HOME/.ssh/runpod_ed25519}
SSH="ssh -i $KEY -p $2 -o StrictHostKeyChecking=accept-new"
DEST=root@$1:/workspace/sys1chess

$SSH "root@$1" "mkdir -p /workspace/sys1chess"
git ls-files -z | rsync -az --from0 --files-from=- -e "$SSH" ./ "$DEST/"
for d in data/v1 data/v2; do
  [ -s "$d/train.jsonl" ] || { echo "missing $d (build it first)"; exit 1; }
done
rsync -azR --partial --stats -e "$SSH" data/v1/*.jsonl data/v1/meta.json data/v2/*.jsonl data/v2/meta.json "$DEST/"
echo "pushed code + data/v1 + data/v2 to $DEST"
