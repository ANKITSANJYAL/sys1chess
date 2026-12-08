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
