# sys1chess progress log

A running log, updated at the end of every step. Newest entries go at the bottom.

Goal: a fine-tuned System One decision model (Laya first, Julia-1 later) that picks chess moves, gets benchmarked, is published to systemonemodels.ai, and gets entered into the chess arena.

---

## Step 1: Recon (2026-12-08). Done

**Did**
- Added `vendor/` to `.gitignore`. Cloned, without changes:
  - `vendor/LayaStudio` @ `71f1a01`;
  - `vendor/systemonemodels-sdk` @ `48a0c90` (v0.7.1);
  - `vendor/laya` @ `f6b464f3`.
- Read the Studio, the SDK and the upstream laya trainer and sequence code, plus `laya/AGENTS.md`. That is the only AGENTS.md in the three repos.
- Fetched the site pages. They render client-side (curl gets "Loading …"), so I used three other sources:
  - the Markdown docs (`/docs/*.md`, `/skill.md`, `/llms*.txt`);
  - a headless browser render;
  - the site's JS bundles.
- Pulled the public Arena API (`api.systemonemodels.ai/v1/live/...`), including full exports of 10 chess matches.
- Checked the machine: M4 Pro, 24 GB RAM, macOS 26.6.2, Python 3.14.4, Stockfish 19 at `/opt/homebrew/bin/stockfish`, uv 0.12.5, `systemone` 0.7.1 (not signed in).
- Wrote [RECON.md](RECON.md).

**Key findings** (details and sources in RECON.md)
- The Arena has **no entry API**; admins choose the players. Only 3 players today, all "untrained baseline".
- The arena asks at most 20 options per question. Above 20 legal moves it uses `ceil(n/20)` balanced groups, then a final between the group winners.
- Moves are **sampled** (inverse-CDF with a seeded `u`), not argmax. I verified this on 533 of 533 questions.
- Option labels are confirmed (SAN key + `"<piece> <from>-<to>[, captures X][, check|mate][, repeats position][, promotes to X]"`).
- The exact state text, the move-question wording and the "you win" question text (format `chess/v1`) are **UNKNOWN**.
- Studio datasets have fixed questions, so per-row legal moves are impossible there. Upstream `laya-train` supports per-row `questions` natively.
- Julia-1 can't be trained in the Studio: it has no `rl_agent_config.json`, and it isn't in the Studio's catalogue.

**Open questions for the user**
1. Ask the admins (`ceo@systemonemodels.tech` per `/skill.md`) how to get a model into the chess arena, and for the `chess/v1` state format and question wording.
2. Train with upstream `laya-train` (per-row questions, no vendor patch), or fork the Studio outside `vendor/` with the small per-row-questions change listed in RECON §b?
3. Which base: English Laya (512 tokens, 192-token option budget) or typed-decisions or multilingual (1024 tokens, 256-token budget)? Twenty chess options probably need the 256 budget.

**Not done / notes**
- The empty `RECON.md` at the repo root (it existed before this step) was left untouched; the real one is `docs/RECON.md`.
- No project code written. Nothing committed.

---

## Step 2: Plan (2026-12-08). Draft, waiting for approval

**Did**
- Wrote [PLAN.md](PLAN.md): decisions D1-D7, the layout, the arena-format placeholders, milestones M0-M7 with exit criteria, and the risks.
- Checked `vendor/laya`: `laya-train` writes a standard Laya checkpoint (`rl_agent_config.json` with fitted temperatures), takes per-row `noul` questions, and renders options as `label: description`.

**Key decisions (pending approval)**
- Train with upstream `laya-train`, so `train.py` is needed: the Studio can't do per-row options.
- Base model: typed-decisions (256-token option budget), checked in M1.
- Soft-ce loss on Stockfish soft labels, with option shuffling.
- Every UNKNOWN arena-format detail goes in `sys1chess/chess_v1.toml`.

**Not done / notes**
- No code written. Nothing committed.

---

## Step 3: Dataset milestone (2026-12-08). Smoke run done, 20k run not started

**Did** (TDD, branch `m2-dataset`; RED `90d02dc`, GREEN `e0e0e5e`; evidence in [tdd/dataset.tdd.md](tdd/dataset.tdd.md))
- Set up the uv project with Python 3.12, `chess` and `zstandard`, and pytest + pytest-cov for development.
- Added `sys1chess/chess_v1.toml`: the arena format, with every placeholder flagged UNKNOWN. Added `sys1chess/dataset.toml`: generation settings, including `teacher.label_temperature`.
- Wrote four modules:
  - `board_text.py`: state text, option labels, grouping, questions;
  - `teacher.py`: Stockfish scoring all legal moves, soft labels, P(win) from WDL;
  - `positions.py`: Lichess streaming and sampling, self-play;
  - `dataset.py`: splits, duplicate cap, phase quotas, rows, JSONL, CLI.
- Fetched 42 arena exports and turned them into a test fixture, `tests/fixtures/arena_exports.json.gz`.
- **This resolved two RECON UNKNOWNs from real data:**
  - castling is `king e1-g1, castles kingside` / `castles queenside`;
  - en passant is `captures pawn en passant`;
  - "repeats position" means the position has occurred before in the game.
- 63 tests pass, with 91% coverage.
- Smoke run: `uv run python -m sys1chess.dataset --positions 2000 --out data/smoke`.
  - Took 92 s.
  - 2,000 positions: 1,200 from Lichess (Nov 2026, the first 1,920 games streamed, about 3 MB) and 800 from self-play.
  - 3,680 rows: 405 full, 1,595 group, 1,595 final, 85 subset; 976 win questions.
  - Phase mix: 423 opening, 943 middlegame, 634 endgame.
  - Labels: on main rows, 91% of the mass is within 5 win-% points of the best move, and 0.02% is on blunders of 20 points or more.

**Open issue, needs a decision**
- Win probability saturates in decided positions. When one side is clearly winning (or losing), every move that keeps that outcome gets nearly equal probability, so the labels don't teach converting the win (or holding out). Example: row `p000150:full`, where the best move gets 0.085.
- Proposed fix: add a small eval-based tiebreak in decided positions. It would be a config value.
- Stockfish's WDL is calibrated for Stockfish-level play. The arena's weak players draw over 90% of games by the move limit, so a P(win) of 1.0 will score badly on Win Brier there. This matters for calibration later.

**Projection for `--positions 20000`**: about 15 minutes, about 37k rows, about 47k training sequences per epoch.

---

## Step 4: Tiebreak and the v1 dataset (2026-12-08). Done

- Added a decided-position tiebreak to the teacher's values (TDD, `22720e7` → `191c69d`).
  - Formula: v = winprob + 0.2 · |2·winprob(best) − 1|⁴ · tanh(cp/1000). All three numbers are config values.
  - In balanced positions the labels are unchanged. In won positions +2000 now beats +1000 by 8.6× (it was 2.2×).
  - Mates sit above every non-mate.
- Rows now carry `start_fen`, `history` and per-move `cp` in `meta`, for the bench.
- Pools shut down on SIGTERM. The first 20k build was stopped to add the meta fields, and its orphaned workers were killed.
- `data/v1` (1,004 s):
  - 20,000 positions: 17,103 train, 965 val, 1,932 test. 12,000 from Lichess (Nov 2026, 19,200 games streamed) and 8,000 from self-play.
  - 36,968 rows: 3,859 full, 16,141 group, 16,141 final, 827 subset; 9,880 win questions.
  - Phases: 4,210 opening, 9,663 middlegame, 6,127 endgame.
  - Average top probability on main rows is 0.427 (0.396 before the tiebreak).

## Step 5: Bench, arena simulator and play (2026-12-08). Done; baselines running

- `arena_sim.py` follows the arena rules:
  - seeded inverse-CDF sampling (reproduces every exported arena draw);
  - shuffled options; two rounds above 20 moves; forced moves not asked;
  - the win question every other move;
  - automatic threefold and fifty-move draws, the 200-ply cap, legs with sides swapped;
  - batch Elo from 1500, provisional under 20 matches.
- `players.py` has five players:
  - Laya through laya_mlx;
  - Julia-1 through its own plain-torch `TransformerEngine` (its code was read first; the native router is not used);
  - Stockfish at a skill level;
  - the random mover;
  - a human.
- `bench.py` measures:
  - top-1 agreement (argmax and sampled), ACPL, blunder rate, ECE and first-option bias on the test split;
  - W/D/L with a Wilson CI and Win Brier against each opponent;
  - batch Elo. It writes `runs/<dir>/<name>.json` and rebuilds `docs/RESULTS.md`.
- `play.py`: a terminal game against any player, and `--uci` exposes a model as a UCI engine.
- Base checkpoints are in `data/models/` (gitignored):
  - `laya-typed-decisions` and `laya-multilingual`: `convaiinnovations/laya@ed6524f5`. These are the arena's Laya TD and Laya ML seats, torch names, which settles risk R4.
  - `julia-1`: `SupersonicLabs/Julia-1@9c4e0c5`.
- `laya==0.5.13` is installed from PyPI (the same version as vendor), so `vendor/` isn't even touched by build artifacts.

## Step 6: First training run (2026-12-08). Stopped locally, moved to Runpod

- RECON §b says the Studio can't do per-row options, so `train.py` composes upstream `laya.train`'s functions. It adds per-epoch validation on `val.jsonl`, best-epoch selection, patience 2, temperatures refit on validation, and the Studio checkpoint layout (`questions.json`, `laya_finetune.json`, a `fine_tuned` block).
- The recipe:
  - full fine-tune, because upstream has no LoRA; the Studio's Balanced LoRA is MLX-only;
  - soft-ce loss with options shuffled;
  - effective batch 64 (8 × 8 accumulation), learning rates 2.5e-5 (encoder) and 1e-4 (head);
  - gradient checkpointing; at most 3 epochs.
- Measured cost: about 0.3 s per training item on MPS, so about 3.6 hours per epoch; peak MPS memory about 10 GB.
- The chain is baselines first, then `uv run python -m sys1chess.train --data data/v1 --run v1-first --epochs 3`. The log is in `runs/chain.log`.
- Stopped on the user's request before training started: the Mac ran low on memory. Only the
  random-mover baseline finished (`runs/baseline/random-mover.json`); the laya-td-base bench was
  killed partway and saved nothing. Baselines and training move to a rented GPU (step 7).

## Step 7: Move compute to Runpod (2026-12-08). In progress

- Plan (user chose option C, Community Cloud): one A100 SXM 80GB pod at $1.39/hr (live catalog read,
  stock HIGH). Run the three baselines, train on v1 (control) and on v2 (100k positions), and bench
  both on the v1 test split. Estimate ~8.5-10.5 GPU-hours, ~$12-14.50.
- Size check: fine-tuning keeps the base's 421.3M parameters (843 MB fp16). systemonemodels.ai states
  no parameter cap for publishing or the chess arena. Its CPU serving runs models up to ~2.5B params
  (/docs/engine), and hosted files are limited to 50 GB per file and per namespace (/docs/api).
- `data/v2` (100k positions, same seed/config as v1) is building locally on CPU (`data/v2_build.log`).
  Before training, check that no v1 test position is in v2 train.
- CUDA changes (TDD; RED 789c467):
  - `players.pick_device()` picks cuda > mps > cpu; `laya_backend()` picks mlx on macOS, torch
    elsewhere. `laya:<dir>` chooses automatically; `laya-torch:` and `laya-mlx:` force a backend.
    On the base checkpoint, torch and mlx agree to within 0.01 (measured max diff ~0.002).
  - JuliaPlayer defaults to the auto device. On CUDA its engine uses bf16 autocast, so pod numbers
    can differ slightly from the Mac.
  - `train.py`: TF32 matmuls on CUDA by default (`--no-tf32` turns them off; recorded as
    `hyperparameters.tf32`). Generic `peak_device_gb` / `peak_device_metric` replace
    `peak_mps_driver_gb` (exact on CUDA, sampled on MPS). Frees the CUDA cache after validation.
  - `mlx` and `laya-mlx` are macOS-only in pyproject. The Linux lock resolves torch 2.15 with CUDA 13
    wheels, so the pod needs a host with CUDA >= 13.0.
  - 121 tests pass.
- Pod scripts in `scripts/runpod/`:
  - `push.sh <ip> <port>` (Mac): rsyncs the git-tracked code and `data/v{1,2}` over SSH with
    `~/.ssh/runpod_ed25519` (already registered on the account). Uses openrsync-compatible flags.
  - `setup.sh` (pod):
    - installs uv, rsync and tmux;
    - installs Stockfish 19 from the official `sf_19` linux-x86-64-universal asset, sha256
      `9defc0d4…611f`, checked before use;
    - runs `uv sync --frozen` and checks that CUDA is available;
    - runs `fetch_models.py`, which downloads only the files listed in `models.lock.json` at the
      pinned revisions and checks every file's sha256 against the Mac copies;
    - checks that the data is present, runs the full test suite, and writes `runs/.setup-ok`.
  - `run.sh [start|status]` (pod): two resumable lanes under nohup/setsid.
    - Train lane: v1-first, then v2-first, 3 epochs each.
    - Bench lane: four baselines into `runs/baseline`, then `sys1chess-v1` and `sys1chess-v2` into
      `runs/eval`, all on the v1 test split.
    - Benches share the GPU with training, so their latency figures are measured under load.
  - `pull.sh <ip> <port>` (Mac): rsyncs `runs/` back and rebuilds `docs/RESULTS.md`.
- Julia-1's CUDA path (`julia/cuda.py`) was read before use: it only sets torch flags (bf16, TF32,
  seeds) and loads no native code.
- Fixes (TDD):
  - Stockfish path: `$STOCKFISH`, then `stockfish` on PATH, then Homebrew.
  - `write_results` now reads only bench JSONs (files with `games`), so `runs/<run>/training.json`
    no longer breaks `docs/RESULTS.md`.
  - 123 tests pass.
- Next: finish v2, check v1-test/v2-train overlap, create the pod, push, setup, run, pull, terminate.
