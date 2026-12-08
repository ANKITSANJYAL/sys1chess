# sys1chess: Plan

Date: 2026-12-08. Status: **draft, waiting for approval. No code until approved.**
Based on [RECON.md](RECON.md). Section references such as "RECON §f" point there.

---

## 1. Goal

Fine-tune a Laya System One decision model so it plays chess on exactly the inputs the systemonemodels.ai chess arena sends:
- the same state text, question wording and option labels;
- the same option shuffling;
- the same two-round grouping above 20 legal moves;
- the same "you win this game" question.

Then:
- benchmark it honestly against baselines that match the arena's real players;
- publish it to systemonemodels.ai;
- prepare a submission package for the arena admins. There is no entry API (RECON §f), so a person has to send the package.

### Success criteria

| # | Criterion | How it is measured |
|---|---|---|
| S1 | Option labels and grouping match the arena exactly | 100% of the options in every downloaded arena export are reproduced from the FEN and move history |
| S2 | Sampling matches the arena | Inverse-CDF sampling with the export's `u` and `p` picks the move that was actually played, on 100% of exported questions |
| S3 | The fine-tune beats the untrained base | In `arena_sim`, the fine-tune scores better than its own untrained base checkpoint (the arena's "Laya TD" or "Laya ML"), with a 95% CI that excludes 50% |
| S4 | Honest numbers | Every number in the model card comes from a held-out set with fixed seeds, reports a CI, and states every placeholder it depends on |
| S5 | Ready to publish | `systemone validate` passes and `systemone push --dry-run` is clean. The real push waits for a login and your go-ahead |
| S6 | Submission ready | `docs/SUBMISSION.md` and a draft email to the admins exist. You send it |

Non-goals for now: Julia-1 (it can't be trained in the Studio, RECON §g), patching anything in `vendor/`, and beating Stockfish.

---

## 2. Decisions this plan makes (change any before approving)

| # | Decision | Why |
|---|---|---|
| D1 | **Train with upstream `laya-train`, so `train.py` is needed.** | The Studio has fixed questions per dataset and can't take per-row legal moves (RECON §b). `laya-train` reads `questions` per row and supports `shuffle_options=("choice",)` (RECON §a, §b). This needs no vendor patch and no Studio fork. |
| D2 | **Base model: `laya-typed-decisions` (ModernBERT-large 421M, `max_len` 1024, 256-token option budget).** English Laya (192 tokens) is the fallback. | 20 chess options need about 180-200 tokens of the option budget (RECON §c), which is too tight at 192. Typed-decisions is also the arena's "Laya TD" baseline, which gives a like-for-like comparison. **Check in M1** that a torch (not only MLX) checkpoint exists for `laya-train`; see risk R4. |
| D3 | **Loss: `soft-ce` on Stockfish soft labels, with `shuffle_options=("choice",)` on.** | Laya measured no gain from `rlcd` (`train.py` docstring). Shuffling removes the first-option bias the arena reports, which is +18 points for Julia 1. |
| D4 | **Teacher: local Stockfish 19.** It scores every legal move (multi-PV = all moves) with the full move history, not just the FEN. Soft labels come from `softmax(eval / τ)` over win-probability-converted scores. The win target comes from Stockfish's WDL output. | The arena samples moves (RECON §f), so the shape of the distribution matters, not just top-1. The move history lets Stockfish see repetitions, and with them the `repeats position` label. |
| D5 | **Every UNKNOWN format detail lives in one file, `sys1chess/chess_v1.toml`.** Every entry is marked `# UNKNOWN: placeholder`. | When the admins answer, only that file changes, followed by regenerating the data and retraining. See §4. |
| D6 | **Python 3.12 pinned with `uv python pin 3.12`**, not the system 3.14. | Torch and MLX wheels lag behind new Python releases. The Studio needs ≥3.11. |
| D7 | **`laya` installed as a uv path dependency on `vendor/laya`.** It is installed, not edited. | Keeps the "never edit vendor/" rule. |

---

## 3. Layout

```
sys1chess/
  chess_v1.toml       # ALL arena-format placeholders (UNKNOWNs flagged). Single source of truth.
  config.py           # loads chess_v1.toml + paths (data/, runs/, stockfish path)
  board_text.py       # state text, option labels, grouping, shuffling, the question objects
  teacher.py          # Stockfish wrapper: all-moves multipv, WDL, soft labels
  dataset.py          # position generation → rows in laya-train {state, questions, gold} schema
  train.py            # thin wrapper over laya.train.finetune with our config; writes runs/<id>/
  arena_sim.py        # full arena rules: rounds, legs, grouping, seeded sampling, win question, draws, Elo
  bench.py            # baselines + offline decision metrics + arena_sim matches + CIs → runs/<id>/bench.json
  play.py             # watch model-vs-X, or play against it yourself in the terminal
  arena_api.py        # keyless fetch/cache of /v1/live exports into data/arena_exports/ (rate-limited)
  publish/
    card.py           # README.md model card from bench.json (states placeholders + CIs)
    manifest.py       # systemone.yaml from the spec (RECON §e), eval.json writer
    scrub.py          # strips absolute paths from records before push (RECON §e warning)
    submission.py     # docs/SUBMISSION.md + admin email draft
tests/
  test_board_text.py  test_grouping.py  test_sampling.py  test_teacher.py
  test_dataset.py     test_arena_sim.py  test_publish.py  test_export_replay.py
data/   (gitignored)  arena_exports/, positions/, datasets/<name>/rows.jsonl
runs/   (gitignored)  <run-id>/{model/, train.json, eval.json, bench.json}
pyproject.toml  uv.lock  .gitignore (+ data/, runs/)
```

There is no project code yet to copy patterns from. The one in-repo reference is `vendor/LayaStudio/layastudio/snake.py` (RECON §d). We mirror its split into render / teacher / generate / bench and its rule that the board text states facts the engine already knows and never advice. Tests use pytest, with plain asserts and fixtures from cached arena exports.

---

## 4. The arena input format (`chess_v1.toml`)

### Confirmed from exports (implemented exactly, checked by S1/S2)
- **Option key** is SAN. **Option text** is `<piece> <from>-<to>`, then effects in this fixed order: `captures <piece>`, `check` | `mate`, `repeats position`, `promotes to <piece>` (RECON §f table).
- **Grouping:**
  - n ≤ 20 legal moves: one question, `move`.
  - n > 20: `k = ceil(n/20)` questions `move.0 … move.{k-1}`. Group sizes are balanced and differ by at most 1, the first groups taking the extra (21→11+10, 41→14+14+13, 52→18+17+17).
  - Round 2 is one question, `move`, over the k winners. Each round-1 winner is **sampled**, not argmax.
- **Forced moves:** exactly 1 legal move means the model is not asked.
- **Shuffling:** every question's options are shuffled from the match seed. **Sampling** is inverse-CDF over the options in the order sent, using `u`.
- **Rules:** 200-ply cap; threefold repetition, the 50-move rule and insufficient material are automatic draws; pairs play two legs with sides swapped.

### UNKNOWN, so placeholders (each flagged in the TOML and listed in the model card)

| Key | Placeholder | Note |
|---|---|---|
| `state.template` | `"Chess. You play {side}. Move {fullmove}.\nFEN: {fen}\n{ascii_board}\nLast move: {last_san}\nCastling: {castling}. {check_line}"` | Facts only, no advice, as in snake.py. **Measure the tokens** (M1). The state gets `max_len - head - 1` tokens and is cut from the end. |
| `move.instructions` | `"Choose your next move."` | |
| `option.render` | `"key_and_text"`, giving `Nf3: knight g1-f3` | The alternative is `"text_only"`. Laya renders criteria as `label: description` (`common.py:136-137`), so `{key: text}` criteria are most likely. |
| `option.castling_text` | `"king e1-g1, castles kingside"` / `"…, castles queenside"` | The house rules mention castling, but no example was seen. |
| `option.en_passant_text` | `"pawn e5-d6, captures pawn"` | Treated as an ordinary capture. |
| `win.type` / `win.instructions` | `noul`, `"You win this game."` | The match page shows "Black wins", so an alternative is `"{Side} wins this game."`. |
| `win.cadence` | the model's own 1st, 3rd, 5th … non-forced moves | Matches about 91% of the data (RECON §f). Only affects arena_sim, not training. |
| `request.round1_batching` | all `move.i` sent in one request (≤8 questions) | This only matters for latency. Laya scores each question as its own sequence. A position with more than 160 moves (k > 8) is split into several requests. |
| `shuffle.rng` | Python `random.Random(seed ^ hash(ply, qid))` | We can't reproduce the arena's RNG. We only match the fact that the order is uniformly random. |

**Hedge:** in about 20% of training rows, the `move.instructions` and `win.instructions` wording is randomised from a short list of plausible phrasings. That keeps the model from being brittle about wording we can't see. The state template is **not** randomised: one format, until the admins confirm the real one. Revisit after their reply.

---

## 5. Milestones

Each milestone ends with tests green, a `docs/PROGRESS.md` entry, and a short report to you.

### M0: Ask the admins (you, in parallel, day 0)
- I draft an email to `ceo@systemonemodels.tech` (address from `/skill.md`). It asks for:
  1. the exact `chess/v1` state text and question wordings;
  2. the castling and en passant labels;
  3. whether the model sees `key: text`;
  4. the entry criteria (Engine or NoulXP serving? which labels?).
- **You send it.** Nothing in M1-M5 waits on the reply. A reply means editing `chess_v1.toml`, regenerating the data and retraining.

### M1: Scaffold, exact format and baseline numbers (complexity: Medium)
1. `uv init`, pin Python 3.12, add deps: `python-chess`, `laya` (path dep on vendor, D7), `torch`, `numpy`, `pytest`, `httpx`, `tomli-w`. Add `data/` and `runs/` to `.gitignore`.
2. `arena_api.py`: download and cache all available chess exports (politely: sequential, with backoff) into `data/arena_exports/`.
3. `board_text.py` + `chess_v1.toml`: labels, grouping, shuffling, question objects, state text.
4. Tests:
   - `test_export_replay.py`: **S1**. Rebuild every exported question's option set from the move history and compare labels and group sizes. Must be 100%.
   - `test_sampling.py`: **S2**. Inverse-CDF with the recorded `u` and `p` gives the played move.
   - Unit tests for grouping (n = 20, 21, 39, 40, 41, 52, 218) and for every label effect.
5. **Token budget:** render 10k random and real positions with 20 options, then tokenize with the base model's tokenizer. Report state tokens, option tokens and how often they get truncated, for both base candidates. This settles D2.
6. `teacher.py`: Stockfish wrapper with fixed `nodes` per position (reproducible), all-moves multi-PV, WDL. Tests: mate-in-1 gets nearly all the mass; repetition is seen through the move history.
7. `arena_sim.py` (complete rules, minus model loading) and `bench.py` baselines:
   - **Random-legal sampler**: the floor.
   - **Untrained base Laya** (typed-decisions, plus English Laya if available) under our format. This is the stand-in for the arena's "Laya TD/ML".
   - **Teacher ceiling**: Stockfish's soft labels, sampled the way the arena samples.
   - **Elo ladder**: Stockfish at `UCI_LimitStrength` levels, to put numbers on a familiar scale.
   - Metrics on a fixed held-out set of **2,000 positions**, split by game, with FENs deduplicated against training. That includes **all arena-export positions, which are never trained on**:
     - top-1 agreement with the teacher;
     - **expected win% loss under sampling**, `Σ pᵢ·(best − evalᵢ)` in win-probability space;
     - blunder mass (p on moves losing ≥ 20 win%);
     - mate-in-1 conversion rate;
     - ECE;
     - Win Brier on the win question;
     - first-option bias;
     - median and p95 latency.
   - Match play: ≥200 games per pairing in `arena_sim` (two legs, fixed seeds), reporting W-D-L, score with a Wilson 95% CI, and Elo difference with a CI.
- **Exit:** S1 and S2 at 100%; `runs/baseline/bench.json` holds the numbers above; D2 confirmed or switched.

### M2: Dataset (complexity: Medium)
- **Where positions come from.** Arena games are chaotic, since the baselines play close to random and over 90% end in draws by move limit (RECON §f), so the mix covers what our model will actually face:
  - 35%: random-sampler games (the positions weak opponents produce);
  - 35%: teacher games with ε = 0.2 exploration (the snake.py pattern);
  - 20%: limited-strength Stockfish against random;
  - 10%: endgames and mating positions, oversampled from those games, to teach **converting** won positions instead of drawing by move limit.
- Every stored position keeps its move history. Positions with one legal move are dropped, as in the arena.
- **Rows** use the `laya-train` schema: `{state, questions, gold}`.
  - n ≤ 20: the `move` question.
  - n > 20: one row per round-1 group (`move.i`, shuffled grouping), plus one round-2 row over the teacher's best move from each group. Round 2 only ever sees options that won their group.
  - The `win` noul goes on a share of rows that matches the arena cadence, with gold `{false, true}` taken from the WDL score of the side to move (draw counts as not-win, because the question asks "you **win**").
- **Teacher τ** is a dataset parameter. Default: τ = 3 win% (sharp). Also generate τ ∈ {1.5, 6} so M5 can sweep it.
- **Sizes:** v1 = 60k positions (about 80k rows). Rough cost: about 0.1 s per position per core × 12 cores ≈ 10 min. Later up to 300k.
- **Splits** are made by game id: train 90% and calibration 10% (`laya-train`'s `split_calibration`). The M1 held-out test set is never touched.
- Tests: the schema validates against `laya.train.items_from_rows` on a sample; soft labels sum to 1; no test FEN appears in train.
- **Exit:** `data/datasets/v1/rows.jsonl` plus `stats.json` (the spread of option counts, the mix, label entropy).

### M3: First training run (complexity: Medium)
- `train.py` calls `laya.train.finetune(data, model_dir, output_dir, config)` with: soft-ce, `shuffle_options=("choice",)`, LoRA defaults like the Studio (r16/α32, 4 epochs, early-stop patience 2), seed fixed, device MPS.
- It records git SHA, dataset hash, config and `chess_v1.toml` hash into `runs/<id>/train.json`.
- It checks the warnings `finetune` gives about calibration temperatures resting on too few items or a collapse to the class prior (`train.py` docstring) and **fails the run** on them.
- **First:** a 2k-row smoke run (minutes), then v1.
- **Exit:** the checkpoint loads in `laya` inference and answers a 20-option `move` question and the `win` noul.

### M4: Eval (complexity: Low, the code exists from M1)
- `bench.py --model runs/<id>` on exactly the M1 held-out set and the M1 match pairings, with the same seeds.
- Report a table: random / base / fine-tune / teacher, every metric with a CI.
- **Watch the calibration temperature.** `laya-train` fits temperatures that may **flatten** a sharp model, which puts more mass on blunders under sampling. Report results at the fitted temperature (what gets served). If flattening hurts play, M5 handles it openly.
- **Exit:** S3 checked. The result is written up in PROGRESS whether or not S3 passes.

### M5: Iterate (complexity: Medium; bounded at ≤ 6 runs unless you extend it)
Change one thing at a time, in this order of expected payoff:
1. teacher τ (1.5 / 3 / 6);
2. dataset size (60k → 150k → 300k);
3. more endgame and mating positions;
4. the base model (if D2 was close);
5. epochs and LoRA rank;
6. the weight of the win question.

- Model selection uses **only** a validation set carved out of the training games. The M1 test set is used once per candidate, for the final table, never to choose between candidates.
- **Stop** when a change's gain falls inside its CI twice in a row.
- **Exit:** a chosen run, with the ablation table in `docs/PROGRESS.md`.

### M6: Publish (complexity: Medium)
- `publish/manifest.py` writes `systemone.yaml`:
  - `spec_version 0.1`, `category system-one`, `architecture laya`, `capabilities [choice, noul]`, `runtime.framework torch`, `license apache-2.0`;
  - `base_model` + `base_model_source`;
  - `evaluation` from our `eval.json` (decision_accuracy = top-1 teacher agreement on the held-out set, ECE, latencies, `suite: sys1chess-heldout-v1`).
- `publish/card.py` writes `README.md`:
  - what the model is;
  - the exact format it was trained on, with **every placeholder listed**;
  - the bench table with CIs;
  - the baselines and how to reproduce them;
  - known limits.
- `publish/scrub.py` removes absolute paths (from `train.json` and laya records).
- Steps:
  1. `systemone validate systemone.yaml` (no login needed).
  2. `systemone push runs/<id>/model --dry-run` (no login needed).
  3. **Stop and ask you.** The real push needs `systemone login` in the browser, which you do.
  4. Then `systemone push --private`, so it's private first. Making it public is your call.
- **NoulXP / Engine compatibility:**
  - First try `python -m layastudio.export --target noulxp` on our checkpoint.
  - If it only takes `run:<id>`, copy the checkpoint into a Studio workspace run folder. That is user data, not vendor code.
  - Whether the arena *needs* NoulXP is UNKNOWN (M0 question).
- **Exit:** S5. Push done only after your OK.

### M7: Submission package (complexity: Low)
- `docs/SUBMISSION.md` covers:
  - the model URL;
  - which `chess/v1` assumptions were placeholders and how quickly we can retrain once they're known (the time for one data + train cycle, as measured);
  - the bench table;
  - latency against the arena players (Julia 1.0 s, Laya TD 10 s per move);
  - reproduction commands;
  - a contact line.
- A short email draft to the admins with the link. **You send it.**
- **Exit:** S6.

---

## 6. Risks

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | The real `chess/v1` state text differs from our placeholder, so the model sees a different input in the arena | **High** | High | M0 asks early. All placeholders are in one TOML. The wording hedge covers the instructions. The retrain cycle is measured so we can quote it. The card says plainly what the model was trained on. |
| R2 | The arena's calibration-free sampling plus a flattening calibration temperature → blunders get played | Medium | High | Sharp teacher τ, measure blunder mass, sweep τ in M5. A served temperature override is shown openly in the card, never hidden. |
| R3 | 20 options plus a long state overflow the token budget (192/256 head, 512/1024 total) | Medium | Medium | Measured in M1 before anything else. Fall back to a shorter state template, or the 256-budget base. |
| R4 | `laya-train` needs a **torch** checkpoint, but typed-decisions may only be published as MLX | Medium | Medium | Check in M1 step 1. Fall back to `convaiinnovations/laya` (torch, 192 head) or convert it. Report which one was used. |
| R5 | We can't run Julia 1 locally, so there's no local benchmark against the arena's strongest player | High | Low | Benchmark against the base Laya models (the same checkpoints as Laya TD/ML) and a Stockfish ladder. Julia 1 is optional later, through its own published code. |
| R6 | Admins decline, or don't reply | Medium | Medium (it doesn't block publishing) | The model is still published and documented. The submission package is ready whenever they do. |
| R7 | MPS training is slow or unstable on 421M | Low-Med | Medium | Smoke run first. Fall back to fewer rows, the smaller base, or CPU. A cloud GPU only with your OK (it costs money). |
| R8 | Arena API rate limits or changes ("may change", RECON §f) | Low | Low | Cache the exports once in M1. Tests run from the cache. |
| R9 | Overfitting to the arena-export positions | Low | High (dishonest numbers) | Export positions are test-only, deduplicated against train, and never used for model selection. |

---

## 7. Validation commands (once code exists)

```bash
uv run pytest -q                                   # all unit + export-replay tests
uv run python -m sys1chess.arena_api fetch         # cache exports
uv run python -m sys1chess.bench --baselines       # M1 numbers → runs/baseline/bench.json
uv run python -m sys1chess.dataset build v1        # M2
uv run python -m sys1chess.train --data v1         # M3
uv run python -m sys1chess.bench --model runs/<id> # M4
uv run python -m sys1chess.play --model runs/<id> --vs human|random|base|stockfish:<lvl>
systemone validate systemone.yaml && systemone push runs/<id>/model --dry-run   # M6
```

## 8. Needs you

1. **Approve this plan**, or change D1-D7.
2. **M0:** send the admin email I draft (I won't send anything).
3. **M6:** run `systemone login` in the browser, then OK the push (private first, public later).
4. Anything that costs money, such as a cloud GPU, only with your explicit OK.

## Estimated effort
M1 is the biggest piece: about a day of work, plus test runs. M2 and M3 take about half a day each, plus compute (data in tens of minutes; a 421M LoRA run on MPS in hours, to be measured). The M5 runs dominate the wall-clock time. M6 and M7 take about half a day. **Overall: Medium-High.**
