# sys1chess: Step 1 recon

Date: 2026-12-08. Research only; no project code written.

**Sources.** Repos cloned into `vendor/` (git-ignored, unmodified):

| Repo | Commit | Date |
|---|---|---|
| `vendor/LayaStudio` (System One Studio) | `71f1a01` | 2026-10-04 |
| `vendor/systemonemodels-sdk` (`systemone` CLI, v0.7.1) | `48a0c90` | 2026-10-07 |
| `vendor/laya` (upstream Laya) | `f6b464f3` | 2026-12-07 |

The website pages are Next.js and render client-side. Plain `curl` of `/arena`, `/arena/chess`, `/arena/models`, `/docs/manifest` and `/docs/fine-tuning` returns only page chrome plus "Loading the Arena …" or "Loading the page …". So I used three other sources:
- the docs' Markdown versions (`/docs/*.md`, `/llms.txt`, `/llms-full.txt`, `/skill.md`);
- the public, keyless Arena JSON API at `https://api.systemonemodels.ai/v1/live/...`;
- a headless browser render of the JS pages, plus a grep of the site's JS bundles.

Every claim below names its source. **UNKNOWN** means I looked and could not confirm it.

---

## TL;DR: what changes the plan

1. **No API enters a model into the Arena.** "Admins choose the players: there is no API to enter a model." (`https://systemonemodels.ai/skill.md` §8.) Only three players exist today: Julia 1, Laya ML and Laya TD, all labelled "untrained baseline".
2. **The arena never shows a model more than 20 options.** With more than 20 legal moves it splits them into `ceil(n/20)` balanced groups, then holds a final between the group winners. Every model the Engine serves has `limits.options = 20`.
3. **The exact state text and question wording the arena sends are UNKNOWN.** Only the format's name, `chess/v1`, and the option labels are public. We will have to infer the format or ask the admins.
4. **Moves are sampled, not argmax.** Each move is drawn by inverse-CDF sampling over the model's probabilities, using a seeded uniform `u`; I verified this on 533 of 533 questions. Calibration and the shape of the distribution matter, not just top-1 accuracy.
5. **The Studio cannot train per-row options.** Its questions are fixed per dataset. **Upstream `laya-train` can**: each row carries its own `questions`.
6. **Julia-1 cannot be trained in the Studio today.**

---

## Machine

| Item | Value | Source |
|---|---|---|
| Chip | Apple M4 Pro (10 performance + 4 efficiency CPU cores, 20-core GPU) | `sysctl machdep.cpu.brand_string`, `system_profiler SPDisplaysDataType` |
| RAM | 24 GB | `sysctl hw.memsize` |
| macOS | 26.6.2 (build 25G83) | `sw_vers` |
| Python | 3.14.4 (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`) | `python3 --version` |
| Stockfish | Stockfish 19 at `/opt/homebrew/bin/stockfish` (answers `uci`) | `which stockfish` |
| uv | 0.12.5 at `~/.local/bin/uv` | `uv --version` |
| `systemone` CLI | 0.7.1 already installed (same as the clone); **not signed in** | `systemone version`, `systemone whoami` → "Not signed in" |

The Studio needs Python ≥3.11 (`vendor/LayaStudio/pyproject.toml:20`). Training on Apple silicon uses MLX (`mlx>=0.32.2,<0.33`, `pyproject.toml:24`). With uv, the Studio runs from its own lock file (`vendor/systemonemodels-sdk/src/systemone/studio.py:273-274`). Its memory estimate for 421M Laya LoRA is about 5.3 GB (`families.py:429-430`), so 24 GB is ample.

---

## a. Training dataset schema

There are two schemas, and they differ in a way that matters for chess.

### System One Studio (`vendor/LayaStudio/layastudio/engine.py`)

A dataset is **one `questions` object for the whole dataset** plus labelled rows.

**Questions** are keyed by question id. Ids must match `[A-Za-z0-9_.-]{1,64}` (`engine.py:226-238`).
```json
{"move": {"type": "choice", "instructions": "…", "criteria": {"UP": "one cell up", "DOWN": "…"}}}
```
- `type` is `choice`, `score` or `noul`. `instructions` is required (`engine.py:170-205`).
- `choice` criteria are a non-empty dict `{label: description}` or a list of unique labels (`engine.py:186-196`).
- `score` criteria are a non-empty list of levels. `noul` criteria are an optional `{false, true}` dict.

**Row** fields (`normalize_record`, `engine.py:354-390`):
- **state**: the first key found among `state`, `text`, `input`, `message`, `content` (`engine.py:83`). It can be a string, a JSON object or a chat list.
- **answers**: `{qid: value}`. Without `answers`, top-level keys that match question ids are used. A row may label any subset of the questions.
- **Answer values** (`answer_target`, `engine.py:283-310`):
  - `choice` → the label string (case-folded match allowed, `engine.py:241-254`).
  - `score` → a level index or the level text.
  - `noul` → true/false, or a probability.
- **Soft labels**: a dict `{label: p}`. It is normalised to sum to 1 (`engine.py:288-298`). This is how to distil Stockfish's move distribution.
- **split**: `"split": "train" | "val" | "test"`; `valid` and `validation` map to `val` (`engine.py:84`, `383-387`). Rows without a split are split 80/10/10, stratified on the first question's argmax (`assign_splits`, `engine.py:406-428`). A separately uploaded test file is forced to `test` (`engine.py:456-460`).
- **id**: optional (`engine.py:388-389`).
- At least 10 valid rows are required (`engine.py:462-464`).
- **Stored layout** (`engine.py:472-495`):
  - `workspace/datasets/<slug>-<sha8>/questions.json`;
  - `rows.jsonl`, rows normalised to `{"state", "targets": {qid: [p…]}, "split", "id"}`;
  - `meta.json`.

The README documents the same schema at `vendor/LayaStudio/README.md:321-350`.

### Upstream laya trainer (`vendor/laya/laya/train.py`)

Rows are `{state, questions, gold}` or `{state, questions, expected}`. **Each row brings its own `questions`** (`items_from_rows`, `train.py:317-362`; `finetune` docstring, `train.py:989-997`).
- `gold[qid] = {"probabilities": {label: p}}`, a soft label. It is normalised, and an all-zero row becomes uniform (`target_from_gold`, `train.py:167-193`).
- `expected[qid]` is a single label, with optional `label_smoothing` (`train.py:196-284`).
- There is no `split` field. Calibration and eval items are carved off by `split_calibration` (`train.py:474`).
- CLI: `laya-train` (`vendor/laya/pyproject.toml:118`, `laya/train_cli.py:20`). Device order is cuda → mps → xpu → cpu (`train.py:528-538`), so it runs on this Mac via MPS.

---

## b. Per-row options (legal moves change every turn)

**Studio: no.** Questions are defined once per dataset, and every row is encoded against `questions[qid]`. See `encode_items` (`engine.py:677-703`, specifically `680`/`684`), `evaluate` (`engine.py:1486-1495`), `paired_latency` (`engine.py:1548`), `label_counts` (`engine.py:431-440`) and `class_weights` (`engine.py:706-717`). The PyTorch path reuses the same `encode_items` and `load_dataset` (`torch_engine.py:33-34`, `419-436`). A chess label like `Nf3` would have to sit in one fixed criteria list, which cannot represent "the 20-ish legal moves of this position".

A Studio hack, without code changes, would be one question id per row (`move.<rowid>`). It is technically valid, but it bloats `questions.json` and the per-question metrics and reports. Not recommended.

**Upstream laya-train: yes, natively.** `row["questions"]` is read per row (`train.py:335`). Option-order shuffling is supported through `shuffle_options=("choice",)` (`train.py:11-17`, `105`).

**The smallest change to the Studio** would be optional per-row `questions` that fall back to the dataset's:
1. `normalize_record` (`engine.py:354-390`): accept `record["questions"]`, validate it with `validate_questions`, keep it on the row, and resolve answers against it.
2. `encode_items` (`engine.py:680-688`): `qdef = row.get("questions", {}).get(qid) or questions[qid]`, then `internal_question(qdef)` per row.
3. `evaluate` (`engine.py:1486-1495`) and `paired_latency` (`engine.py:1548`): build `qs` from the row's questions; `probabilities()` takes the row's qdef.
4. `label_counts`, `class_weights` and the per-question confusion matrix (`engine.py:1436-1449`): skip, or key by label string, for rows with their own questions. Label indices mean nothing across positions.
5. `analyze_dataset` (`engine.py:606-626`): measure the token budget per row, not per dataset.

The dataset-level `questions.json` still has to exist (`validate_questions` rejects an empty one). Use a template `move` question.

**Recommendation:** generate data in the upstream `{state, questions, gold}` schema and train with `laya-train`. That avoids patching vendor code, which is forbidden anyway. Alternatively, fork the Studio outside `vendor/`. Decide in step 2.

---

## c. Option count and token limits for Laya

| Limit | Value | Source |
|---|---|---|
| Architecture | No fixed option cap: one `[MASK]` marker per option, scored by the head | `vendor/laya/laya/common.py:226-322` (`build_head`) |
| Tokens per option | Each option is `[MASK]` + ≤48 tokens of `"label: description"` | `common.py:243-251`, rendering at `common.py:128-139` |
| Option budget (`head_max_len`) | 192 tokens (English Laya); 256 (multilingual, typed-decisions). Below 16 tokens of budget left, every option is clipped to `max(4, (head_max_len-16)//k)` tokens. Options that collapse to identical spans are dropped from training | `common.py:253-259`; `train.py:309-310`; configs below |
| Total sequence (`max_len`) | 512 (`convaiinnovations/laya`, `aac6fef/laya-mlx`, ModernBERT-large 421M); 1024 (`aac6fef/laya-multilingual-mlx` mmBERT-base 322M, and `aac6fef/laya-typed-decisions-mlx` ModernBERT-large 421M). The state gets `max_len - head - 1` tokens and is cut from the end | `rl_agent_config.json` of each repo on Hugging Face (fetched 2026-12-08); `common.py:198-209`; `engine.py:63-68` |
| `laya.structured` schema enum cap | 32 options (schema helper only) | `vendor/laya/laya/structured.py:26`, `120-121` |
| **System One Engine / inference API** | **2-20 options per choice**, ≤8 questions, ≤8000 state chars, ≤200 chars per option, ≤10 score levels; the same for every served model, Laya and Julia-1 included | `GET https://api.systemonemodels.ai/v1/systemone/models` (`limits`); `https://systemonemodels.ai/docs/inference.md` ("`choice` picks one of 2 to 20 options") |
| NoulXP packages | `max_options` from the package manifest (20 in Studio tests) | `vendor/LayaStudio/layastudio/noulxp_package.py:211-235`; `tests/test_noulxp.py:188` |

**Practical number: 20 options.** The arena enforces it through grouping (see f). A chess option such as `Nf3: knight g1-f3` is about 8-10 tokens with its marker, so 20 options use roughly 180-200 tokens. That is tight against 192 on English Laya and comfortable on the 256-token checkpoints. Measure it in step 2.

---

## d. How `snake.py` builds its board, teacher and bench (`vendor/LayaStudio/layastudio/snake.py`)

- **Question** (`snake.py:32-46`): a single `choice` question `move` whose criteria are the four fixed directions with plain descriptions ("one cell up", …). The instruction states the goal and no advice.
- **Board text, `render`** (`snake.py:50-82`):
  - a header: `Snake 12x8. Head (x, y). Food (x, y) (N up and M right). Length L.`;
  - `Next to the head: UP free, DOWN wall, …`, the engine's legality facts, not advice;
  - a legend line, then the grid top row first, with `.` empty, `H` head, `o` body, `F` food.
  - The docstring says it gives observations a game engine already has, never "which move is good".
- **Teacher** (`snake.py:85-124`): a greedy planner. Among legal moves it prefers those leaving at least the snake's length of reachable space (flood fill, `free_space`), then the shortest Manhattan distance to food. It outputs a **hard label** (one direction).
- **Dataset** (`snake.py:127-170`):
  - `generate()` plays teacher games and records `{"state": render(game), "answers": {"move": best}}` (`snake.py:144`).
  - With probability `explore=0.2` it plays a random legal move instead, so the data covers boards a fumbling model reaches (`snake.py:145-146`). Rows are shuffled.
  - It produces 2600 train rows (seed 11) and 600 test rows (seed 11+5000), registered through `create_dataset` (`snake.py:154-170`).
- **Bench** (`snake.py:173-234`):
  - **Unassisted** play over N seeded games (`seed=101+i`, `max_ticks=500`). It runs the model's **top-1** choice with no safety shield, so an illegal move kills the game (`snake.py:182-187`).
  - Metrics per game: moves, score, length, won, death reason, `legal_rate`, `teacher_agreement`, median ms per decision. `summarize` aggregates them (`snake.py:207-224`).
  - It warms the kernels with 3 predictions before timing (`snake.py:231-232`).
  - `teacher_benchmark` scores the planner itself as the ceiling (`snake.py:237-257`).
- **CLI**: `python -m layastudio.snake dataset | bench --model run:<id> | teacher` (`snake.py:260-287`).

**Chess differences to plan for:**
- The arena **samples**; it does not take top-1.
- Options are per-position.
- The natural teacher is Stockfish with **soft labels** (multi-PV scores → a distribution), which the Studio schema supports (`engine.py:288-298`).

---

## e. Publish flow: export → manifest → validate → push

1. **Train** in the Studio. That produces the run's `runs/<id>/model/`, a standard Laya checkpoint:
   - `model.safetensors`, `rl_agent_config.json` with calibrated temperatures and a `fine_tuned` block, `encoder/`, `tokenizer/`;
   - `questions.json`, `laya_finetune.json`;
   - plus `runs/<id>/eval.json`, `training.json` and `comparison.json`.

   Sources: `engine.py:1114-1144`, `1338-1345`, `1364-1373`.
2. **Export (optional)**: `python -m layastudio.export run:<id> --target onnx|coreml|noulxp` (`vendor/LayaStudio/layastudio/export.py:1-30`). Every export is verified against the MLX runtime. The `noulxp` target builds a NoulXP package, checked on CPU and kept in `runs/<id>/noulxp/` (`README.md:398-417`).
3. **Publish from the Studio**: `python -m layastudio.publish_systemone run:<id> [--repo ns/name] [--private] [--dry-run] [--skip-noulxp]`, or the **Publish to System One** button (`publish_systemone.py:83-147`, `177-204`). It:
   - builds or reuses the NoulXP package, and uploads nothing if the package fails (`:110`);
   - writes the `README.md` model card from the run's measurements (`:114-127`);
   - shells out to `systemone push <model_dir> --yes [--repo] [--private]` (`:129-140`).
4. **Manifest (`systemone.yaml`)**: `push` infers it unless you pass `--manifest` (`build_manifest`, `vendor/systemonemodels-sdk/src/systemone/inspect.py:416-448`). Inferred values:
   - `spec_version: "0.1"`, `model`, `namespace`, `category: system-one`;
   - `architecture: laya`, `license` (default `apache-2.0`);
   - `summary`, plus `base_model` and `base_model_source` from the card or `rl_agent_config.fine_tuned.base_model`;
   - `capabilities` from the question types in `questions.json`;
   - `tags`, and `runtime.framework` (e.g. `mlx`) with `runtime.hardware`;
   - `evaluation` from `eval.json`: `decision_accuracy`, `calibration_error` (ECE), `median_latency_ms`, `p95_latency_ms` and `suite` (`inspect.py:228-262`).

   **Field spec** (`https://systemonemodels.ai/docs/manifest.md`; machine-readable at `https://api.systemonemodels.ai/v1/manifest/spec`):

   | Field | Required | Rule |
   |---|---|---|
   | `spec_version` | yes | `"0.1"` |
   | `model` | yes | lowercase, 2-64 chars |
   | `namespace` | yes | |
   | `category` | yes | `system-one` |
   | `architecture` | yes | |
   | `capabilities` | yes | ≥1 of `choice`, `score`, `noul`, `rank`, `classify`, `extract`, `route` |
   | `runtime.framework` | yes | |
   | `license` | no | SPDX subset, or `other` + `license_name` |
   | `base_model`, `base_model_source` | no | `huggingface` or `github` |
   | `summary` | no | ≤280 chars |
   | `tags` | no | ≤20, lowercase |
   | `artifacts`, `evaluation`, `availability`, `hosted` | no | |

   Unknown fields are rejected.
5. **Validate**: `systemone validate systemone.yaml` → `POST https://api.systemonemodels.ai/v1/manifest/validate`, which returns every issue at once (`cli.py:326-342`; docs/manifest). `push` also validates server-side before uploading (`cli.py:833-837`).
6. **Push**: `systemone push [folder] [--repo ns/name] [--version] [--manifest] [--readme] [--license] [--private] [--all] [--yes] [--dry-run]` (`cli.py:890-1122`). It:
   - checks sign-in first (`cli.py:955-963`);
   - discovers models and their variants (one repo per model, one folder per variant);
   - creates the repo if new (`cli.py:840`);
   - uploads files straight to storage with deduplication;
   - publishes an immutable version, by default the next minor from 0.1.0 (`cli.py:1020-1033`, `878`);
   - warns when files mention your home folder (`publish.py:143-168`). Studio records such as `laya_finetune.json` contain absolute paths.

**What needs the browser login:**

| Step | Needs login? | Source |
|---|---|---|
| `systemone login` | **Yes, the browser.** Device flow: a one-time code, then approve in the browser (`--no-browser` prints a URL to open on any device). Or `--token` / `--paste` / `SYSTEMONE_TOKEN` for CI. The token is stored at mode 0600 | `cli.py:83-152`; `auth.py:23` |
| Train, export, NoulXP check | No (local) | |
| `systemone validate` | No (the API takes unauthenticated `curl`) | docs/manifest |
| `systemone push --dry-run` | No (skips the sign-in check, shows the manifest and card) | `cli.py:955`, `1085-1101` |
| `systemone push` / Publish button | **Yes**: the token from `systemone login` | `cli.py:955-963`; `publish_systemone.py:141-145` |

Status: not signed in yet. `systemone run studio` signs you in as part of startup (`README.md:79-82`).

---

## f. The Arena

### Is there arena code in these repos?
**No.** The only "arena" is the Studio's local **Snake** arena, base model versus fine-tune side by side (`vendor/LayaStudio/layastudio/server.py:262-421`, `936-946`, UI at `2076-2123`). The SDK and upstream laya have none; the only hits were unrelated uses of "CUDA arena". There is no chess code anywhere.

### Listing a model
- "Admins choose the players: there is no API to enter a model." (`/skill.md` §8, also in the site bundle.) The help contact listed is `ceo@systemonemodels.tech` (`/skill.md`, end).
- The current field is 3 players: `julia-1`, `laya-typed` and `laya-multilingual` (`GET /v1/live/players`).
- Player records have fields such as `label: "untrained baseline"`, `unofficial: true|false`, `maker_url` and `state` (`playing`, `sitting_out`, `retired`).
- Abort reasons include `not_servable`, `model_update` and `bad_answer` (site JS), and the seats wait on "the engine". So players appear to run on the **System One Engine**.
- **UNKNOWN:** the criteria admins use; whether a model must be deployed on the Engine or NoulXP compatible first; and what label a fine-tuned entrant gets.

### Format and question wording sent to the model
- What is public:
  - "The model gets the position and one choice question. The options are the legal moves, each labelled only with what it does now." (site primer, JS bundle `04z6pxi834q93.js`).
  - The format name is "Question format chess/v1: how positions and moves are written for the model" (match page; export `rules.encoding = "chess/v1"`). It is plain text, not a link.
- **UNKNOWN: the exact state text** (FEN, ASCII board, move history, side to move …).
- **UNKNOWN: the exact `instructions` string** of the move question.
- What the API stores per move: FEN snapshots (`snapshot.fen`), not the prompt.

### Option labels (confirmed from 9 exported matches)
- Each option is `[key, text, p]`. The key is SAN; the text is `<piece> <from>-<to>` plus comma-separated effects in a fixed order: capture, check or mate, repeated position, promotion. Real examples:

| Key | Text |
|---|---|
| `d4` | `pawn d2-d4` |
| `Bb5+` | `bishop f1-b5, check` |
| `Nxd5` | `knight c3-d5, captures pawn` |
| `Qxg6+` | `queen g4-g6, captures pawn, check` |
| `Qc5#` | `queen e7-c5, mate` |
| `Rf1` | `rook f3-f1, repeats position` |
| `Nd8+` | `knight c6-d8, check, repeats position` |
| `a8=Q` | `pawn a7-a8, promotes to queen` |
| `dxe8=Q+` | `pawn d7-e8, captures queen, check, promotes to queen` |
| `gxh8=N` | `pawn g7-h8, captures rook, promotes to knight` |

- The house rules say labels cover "a capture, check, mate, promotion or castling. Nothing looks further ahead."
- **UNKNOWN:** the castling and en passant label text (not seen in the sample).
- **UNKNOWN:** whether the model sees `key: text` (the Laya criteria rendering `label: description`, `common.py:136-137`) or only the text.

Sources: `/v1/live/chess/matches/{n}/export` for n = 400, 500, 600, 640, 700, 742-747; house rules on `/arena/chess`.

### Grouping above 20 legal moves (two rounds)
- Verified on all exported moves. With `n ≤ 20` legal moves: one question, id `move`, with all options.
- With `n > 20`: **round 1** asks `k = ceil(n/20)` questions `move.0 … move.{k-1}`. Group sizes are balanced and differ by at most 1, the first groups taking the extra:

  | Legal moves | Groups |
  |---|---|
  | 21 | 11 + 10 |
  | 39 | 20 + 19 |
  | 40 | 20 + 20 |
  | 41 | 14 + 14 + 13 |
  | 52 | 18 + 17 + 17 |

- **Round 2** asks one question, `move`, over the `k` round-1 winners. The played move's reported `p` is its round-2 probability.
- Each round-1 winner is **sampled**, not argmax (e.g. `move.0` chose `Nh3` at p=0.136 over `g4` at 0.147).
- Moves are "shuffled groups" (UI: "Above 20 legal moves the question is asked in two rounds: shuffled groups of moves first, then a final over the groups' winners").
- Option order is shuffled for every question, from the seed. The arena reports each model's "first-option bias", e.g. Julia 1 at +18 pts (`/arena/chess` decisions table).
- With exactly 1 legal move, the model is not asked (`kind: "forced"`).

### The "you win this game" question
- UI: "Every other move, each model also answers 'you win this game' with a probability. It is each model's own answer, asked separately, so both can be high."
- On the match page the same answer is labelled "Its own answer to 'Black wins'" (match 747 page, live render), so the prompt may name the side. Each answer is stored as the move's `win` (0-1).
- Cadence in the data: asked on the model's 1st, 3rd, 5th … own move. 421 of 461 even-indexed own moves had it, and 39 of 453 odd-indexed ones did; the parity seems to shift after forced moves.
- It is scored as **Win Brier** in the standings (Julia 1 0.14, Laya ML 0.98, Laya TD 0.32; "always saying 50% scores 0.25").
- **UNKNOWN:** the exact question text and type (most likely a `noul`, given the single probability).

### Sampling
- "every move sampled from the model's own probabilities over the legal moves" (`/skill.md` §8).
- The match page says: "The draw: 0.29 from the published seed. In the order the options were sent, the first whose running total passes 0.29 is played."
- The export's per-question `u` confirms inverse-CDF sampling over the options in sent order: **533 of 533 questions reproduced** (match 747).
- The per-match `seed` is published after the match, e.g. `d154cbbb0e14ac56694e9b060ce3f68d`.
- Implication: probability mass on blunders gets played. Training should push mass onto good moves (sharp, low-entropy distributions) without miscalibrating the win question.

### Rating
- "Ratings start at 1,500 and are recomputed after each pair of matches; a 100-point gap means the higher model is expected to score about 64% against the lower. Provisional: fewer than 20 rated matches." (`RATING_NOTE`, site bundle `0ody6es_6-78l.js`; shown on `/arena/chess` and `/arena/models`.)
- 64% at 100 points is the standard Elo logistic, `1/(1+10^(-100/400)) = 0.640`.
- Standings carry `lo`/`hi` bounds (about ±6 after about 500 games), and ratings are per game and per season (season 1 began 2026-10-07, `rules_version 1`).
- **UNKNOWN:** the exact fitting algorithm (incremental Elo versus batch Bradley-Terry). "Recomputed" and the confidence bounds suggest a batch fit.

### Match structure
- Pairs play two matches back to back, swapping sides (`leg` 1/2, `other_leg`).
- Rounds have 6 matches, which with 3 players is a double round robin of pairs (`round`, `match_in_round`, `matches_in_round` in the API).
- Draw rules: threefold repetition, the 50-move rule and insufficient material are automatic draws; there is a 200-ply cap (`rules.ply_cap = 200`; house rules).
- Current standings (2026-12-08):

  | Player | Rating | W-D-L |
  |---|---|---|
  | Julia 1 | 1503 | 23-459-16 |
  | Laya ML | 1499 | 15-464-18 |
  | Laya TD | 1498 | 14-467-18 |

  Over 90% are draws, mostly by move limit. Any model that reliably converts to mate would separate quickly.
- Engine time per move (median): Julia 1.0 s, Laya ML 5.0 s, Laya TD 10.0 s.

### Watching from code (keyless, rate-limited, "not in the API reference, so it may change")
- `GET https://api.systemonemodels.ai/v1/live`, `/v1/live/status`, `/v1/live/players`, `/v1/live/players/{slug}`.
- `/v1/live/{game}`, `/v1/live/{game}/standings?season=`, `/v1/live/{game}/matches?player=&result=&before=&limit=`.
- `/v1/live/{game}/matches/{n}`, plus `/export` (adds `u`, `seed`, `rules`) and `/pgn`.
- `/v1/live/stream?scope=all` (server-sent events).

Source: `/skill.md` §8; all of these responded 200 on 2026-12-08. **The exports are a ready source of real arena decision records** for evaluating against the exact option sets the arena produces.

---

## g. Can Julia-1 be trained in the Studio today?

**No.**
- Julia-1 is not in the Studio's catalogue (`vendor/LayaStudio/layastudio/families.py:140-418`).
- Its architecture is `julia`: mmBERT-small, 144M, with its own Python package rather than transformers or laya (registry record `GET https://api.systemonemodels.ai/v1/models/supersonic-labs/julia-1`; README there).
- The Studio's registry import marks a model trainable only if it has Laya's files: `model.safetensors`, `rl_agent_config.json`, `encoder/config.json` and `tokenizer/tokenizer.json` (`families.py:596-610`). Julia-1's published files include `model.safetensors`, `encoder/config.json` and `tokenizer/*`, but **no `rl_agent_config.json`**. They add `julia_config.json`, `julia/model.py`, `julia/data.py` and other files of its own (`/v1/models/supersonic-labs/julia-1/versions`).
- So `import_from_registry` would record it with `trainable: false`.
- Only the `laya` family has `trainer: "ready"` (`families.py:21-28`). NoulXP lists a `julia` runtime for conformance, but Julia-1 is `noulxp_compatible: false`.
- Training Julia-1 would mean using its own repo's code (`julia/data.py`, `scripts/reproduce_typed.py` are published) outside the Studio. That is a later step.

---

## Other notes

- **Name drift.** The SDK (0.7.1) runs the Studio as `systemone-studio` but falls back to `layastudio` for older checkouts (`studio.py:250-254`). The cloned Studio (2026-10-04) still declares only `layastudio` (`pyproject.toml:53`). The site and SDK say `systemonemodels.ai`; older Studio text says `systemonemodels.tech`.
- **Default Studio hyperparameters** (`engine.py:87-117`): LoRA r16/α32 with the `proper` objective, 4 epochs, batch 8×2, `shuffle_options: true`, early-stop patience 2. Per-type and per-option-count temperatures are fitted on the validation split (`engine.py:1049-1071`). Per-option-count calibration matters for the arena's mix of 2- to 20-option questions.
- **Inference API option cap.** A model we publish and call through the inference API also gets ≤20 options (docs/inference.md).
