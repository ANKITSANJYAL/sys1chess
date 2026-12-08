#!/usr/bin/env bash
# ON THE POD, after setup.sh:
#   bash scripts/runpod/run.sh          start both lanes in the background (survives SSH disconnects)
#   bash scripts/runpod/run.sh status   progress, last log lines, GPU use
#
# Train lane (GPU):   train v1 (control) -> train v2 (100k positions)
# Bench lane (CPU+GPU): baselines (random, Laya TD, Laya ML, Julia-1) -> bench each trained model as
#                       soon as its training.json appears. All benches use the v1 test split.
# Resumable: a step whose output exists is skipped, so after a restart just run it again.
# Note: the two lanes share the GPU, so the benches' "median ms" latencies are measured under load.
set -uo pipefail
cd "$(dirname "$0")/../.."
export UV_CACHE_DIR=/workspace/.uv-cache UV_PYTHON_INSTALL_DIR=/workspace/.uv-python HF_HOME=/workspace/.hf
export STOCKFISH=/usr/local/bin/stockfish PYTHONUNBUFFERED=1
LOG=runs/logs
mkdir -p "$LOG"
EPOCHS=${EPOCHS:-3}

note() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG/pipeline.log"; }

train_lane() {
  for spec in "v1 v1-first" "v2 v2-first"; do
    set -- $spec
    local data=$1 run=$2
    if [ -s "runs/$run/training.json" ]; then note "skip train $run (done)"; continue; fi
    rm -f "runs/$run/FAILED"
    note "start train $run on data/$data ($EPOCHS epochs)"
    if uv run python -m sys1chess.train --data "data/$data" --run "$run" --epochs "$EPOCHS" \
         > "$LOG/train-$run.log" 2>&1; then
      note "done train $run"
    else
      note "FAILED train $run (see $LOG/train-$run.log)"
      mkdir -p "runs/$run" && touch "runs/$run/FAILED"
    fi
  done
  note "TRAIN LANE DONE"
}

bench_one() {
  local name=$1 out=$2 player=$3
  if [ -s "$out/$name.json" ]; then note "skip bench $name (done)"; return; fi
  note "start bench $name ($player)"
  if uv run python -m sys1chess.bench --player "$player" --name "$name" --out "$out" \
       --test data/v1/test.jsonl --positions 1000 --games 20 --seed bench-v1 > "$LOG/bench-$name.log" 2>&1; then
    note "done bench $name"
  else
    note "FAILED bench $name (see $LOG/bench-$name.log)"
  fi
}

bench_lane() {
  bench_one random-mover runs/baseline random
  bench_one laya-td-base runs/baseline laya:data/models/laya-typed-decisions
  bench_one laya-ml-base runs/baseline laya:data/models/laya-multilingual
  bench_one julia-1      runs/baseline julia:data/models/julia-1
  for spec in "v1-first sys1chess-v1" "v2-first sys1chess-v2"; do
    set -- $spec
    local run=$1 name=$2
    until [ -s "runs/$run/training.json" ] || [ -e "runs/$run/FAILED" ]; do sleep 60; done
    if [ -e "runs/$run/FAILED" ]; then note "skip bench $name (training failed)"; continue; fi
    bench_one "$name" runs/eval "laya:runs/$run/model"
  done
  note "BENCH LANE DONE"
}

case "${1:-start}" in
  start)
    [ -e runs/.setup-ok ] || { echo "run scripts/runpod/setup.sh first"; exit 1; }
    pgrep -f "run.sh _(train|bench)" >/dev/null && { echo "already running"; exit 1; }
    nohup setsid bash "$0" _train > "$LOG/lane-train.out" 2>&1 < /dev/null &
    nohup setsid bash "$0" _bench > "$LOG/lane-bench.out" 2>&1 < /dev/null &
    note "started train + bench lanes"
    ;;
  _train) train_lane ;;
  _bench) bench_lane ;;
  status)
    tail -n 15 "$LOG/pipeline.log" 2>/dev/null
    for f in "$LOG"/train-*.log "$LOG"/bench-*.log; do
      [ -e "$f" ] && { echo "== $f"; tail -n 2 "$f"; }
    done
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
    if grep -q "TRAIN LANE DONE" "$LOG/pipeline.log" 2>/dev/null && \
       grep -q "BENCH LANE DONE" "$LOG/pipeline.log" 2>/dev/null; then echo "ALL DONE"; fi
    ;;
  *) echo "usage: run.sh [start|status]"; exit 2 ;;
esac
