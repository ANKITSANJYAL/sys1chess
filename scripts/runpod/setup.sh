#!/usr/bin/env bash
# ON THE POD, once: tools, Stockfish 19, Python env, base models, then a GPU + test smoke check.
#   bash /workspace/sys1chess/scripts/runpod/setup.sh
# Idempotent: safe to re-run after a restart. Everything lives under /workspace (the pod's volume).
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD
export UV_CACHE_DIR=/workspace/.uv-cache UV_PYTHON_INSTALL_DIR=/workspace/.uv-python
export HF_HOME=/workspace/.hf

# Same engine build that labelled the data and played the Mac baselines (Stockfish 19). The hash was
# computed from the official release asset on 2026-12-08 and is checked before anything runs.
SF_URL=https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz
SF_SHA256=9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f
SF_BIN=/workspace/bin/stockfish

echo "== tools"
command -v rsync >/dev/null && command -v tmux >/dev/null || \
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync tmux >/dev/null)
command -v uv >/dev/null || python3 -m pip install -q --root-user-action=ignore uv
uv --version

echo "== stockfish 19"
if [ ! -x "$SF_BIN" ]; then
  mkdir -p /workspace/bin /workspace/dl
  curl -fsSL -o /workspace/dl/sf19.tar.gz "$SF_URL"
  echo "$SF_SHA256  /workspace/dl/sf19.tar.gz" | sha256sum -c -
  tar -xzf /workspace/dl/sf19.tar.gz -C /workspace/dl
  install -m 755 /workspace/dl/stockfish/stockfish-linux-x86-64-universal "$SF_BIN"
fi
ln -sf "$SF_BIN" /usr/local/bin/stockfish
printf 'uci\nquit\n' | stockfish | grep -m1 '^id name'

echo "== python env (uv.lock, frozen)"
uv sync --frozen
uv run python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; \
print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), \
round(torch.cuda.get_device_properties(0).total_memory / 2**30), 'GB')"

echo "== base models (pinned revisions, sha256-verified)"
uv run python scripts/runpod/fetch_models.py --dest data/models

echo "== data"
for d in data/v1 data/v2; do
  for f in train val test; do [ -s "$d/$f.jsonl" ] || { echo "missing $d/$f.jsonl (run push.sh)"; exit 1; }; done
  echo "$d: $(wc -l < $d/train.jsonl) train rows"
done

echo "== tests"
STOCKFISH=/usr/local/bin/stockfish uv run pytest -q -x
mkdir -p runs && echo "SETUP OK $(date -u +%FT%TZ)" | tee runs/.setup-ok
