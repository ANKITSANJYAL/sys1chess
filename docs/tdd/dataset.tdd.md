# TDD evidence: dataset milestone (M2)

Source plan: [docs/PLAN.md](../PLAN.md) M2, as narrowed by the user's request on 2026-12-08:
- positions from Lichess plus mixed-skill self-play;
- labels from Stockfish scoring all legal moves, as low-temperature soft labels;
- subset rows sized like the arena's groups;
- the win question;
- options shuffled on every row;
- splits made by game, with a cap on duplicate positions;
- JSONL in the laya-train schema.

Branch `m2-dataset`.

| Stage | Commit | Command | Result |
|---|---|---|---|
| RED | `90d02dc` | `uv run pytest -q` | 4 collection errors: `ImportError` for `board_text`, `teacher`, `positions` and `dataset`, which were not written yet |
| GREEN | `e0e0e5e` | `uv run pytest -q` | 63 passed |
| Coverage | | `uv run pytest -q --cov=sys1chess` | 91% total: board_text 99%, config 100%, dataset 85% (the rest is the `main()` CLI, which the smoke run exercises), positions 95%, teacher 93% |

Three test mistakes were found and fixed during GREEN. None of them was a code bug:
- an expected FEN with an en passant square that python-chess omits when no en passant capture is legal;
- a "narrow" FEN that actually had 21 legal moves;
- a win-probability bound that a queen-up position doesn't reach (0.89).

## What the tests guarantee

| # | Guarantee | Test |
|---|---|---|
| 1 | Option key and text match the arena on all 1,900 checked plies of 42 real matches, including castling, en passant, promotion, mate and repetition | `test_board_text.py::test_labels_match_every_checked_arena_option` |
| 2 | Round-1 group sizes match all 6,021 grouped arena plies | `test_group_sizes_match_every_grouped_arena_ply` |
| 3 | A "full" row has every legal move exactly once; every row has 2-20 legal, distinct options | `test_dataset.py::test_full_row_has_every_legal_move_exactly_once`, `test_every_row_has_legal_distinct_options_within_arena_cap` |
| 4 | Move and win labels sum to 1; a subset row's labels equal the teacher restricted to that subset | `test_move_labels_sum_to_one_and_cover_the_options`, `test_win_label_soft_and_hard`, `test_subset_labels_are_the_teacher_restricted_to_the_subset` |
| 5 | Low temperature: a 40-point blunder gets less than 1e-5 of the mass; the temperature is a config value | `test_teacher.py::test_soft_labels_sum_to_one_and_crush_blunders`, `test_soft_label_temperature_controls_sharpness` |
| 6 | Stockfish scores every legal move, sees the game history (a threefold repetition scores as a draw) and finds mate | `test_engine_scores_every_legal_move`, `test_engine_sees_repetition_through_history` |
| 7 | No game appears in two splits | `test_split_is_a_function_of_the_game_only`, `test_build_no_game_in_two_splits` |
| 8 | Duplicate cap: at most `max_per_position` copies of a position, and each position lives in one split only (train preferred) | `test_duplicate_cap_*`, `test_build_duplicate_cap_and_no_position_in_two_splits` |
| 9 | Option order is shuffled on every row: 300 rows give more than 250 distinct orders, and the best move never favours a slot | `test_option_order_is_shuffled_on_every_row` |
| 10 | Rows follow chess_v1.toml: state equals the template; question type, ids and wording come from the config or its listed variants | `test_rows_follow_the_format_config`, `test_state_text_is_the_config_template`, `test_move_question_*`, `test_win_question_follows_config` |
| 11 | Written JSONL passes the checks laya-train makes (question shape, gold keys, sums) | `test_build_writes_the_laya_train_schema` |
| 12 | Lichess download streams and stops after N games, caches, and falls back a month on 404; rating bands are balanced | `test_positions.py::test_stream_lichess_*`, `test_lichess_candidates_balance_rating_bands` |
| 13 | Labels are identical in one process and across a pool | `test_label_positions_with_stockfish_pool_matches_single_process` |

## Known gaps
- The schema is checked by a mirror of laya's checks, not by `laya.train.items_from_rows` itself, which needs torch and a tokenizer. That check happens in M3.
- Self-play games are not bit-reproducible, because Stockfish's skill handicap uses its own randomness. The labels are reproducible.

---

# Round 2 (2026-12-08): tiebreak, bench and arena simulator, train.py

| Stage | Commit | Command | Result |
|---|---|---|---|
| RED: tiebreak | `22720e7` | `uv run pytest -q` | 6 failed (`move_values`, `MATE_CP` and the config keys were missing) |
| GREEN: tiebreak | `191c69d` | `uv run pytest -q` | 69 passed |
| RED → GREEN: history and cp in rows, SIGTERM-safe pools | `2260e52` | `uv run pytest -q` | 1 failed → 70 passed |
| RED: arena_sim, players, bench, play | `f77c99c` | `uv run pytest -q` | 4 collection errors (modules missing) |
| GREEN: arena_sim, players, bench, play | `2fc028a` | `uv run pytest -q` | 104 passed; arena_sim 96%, players 92%, bench 70% and play 79% coverage (the misses are the CLI `main()`s) |
| RED: train.py | `41865a7` | `uv run pytest -q tests/test_train.py` | collection error |
| GREEN: train.py + build-fix | `d7a52a9` | `pytest tests/test_train.py` and a 64-row, 2-epoch smoke run | 7 passed; the smoke run keeps best epoch 1 (val 1.491 against base 1.616) and the result loads in laya_mlx |
| RED → GREEN: JuliaPlayer | `5e737dd` | `uv run pytest -q` | 1 failed → 112 passed |

Two corrections were made to the tests themselves during GREEN:
- the won-position example moved to +1000/+2000, where win% actually saturates;
- a forced-move fixture that was really stalemate was replaced.

**build-fix (MPS out of memory in epoch 2).**
- Root cause: validating inside `on_epoch_end` left the model in eval mode. `laya.train.train_model` calls `model.train()` only once, and transformers checkpoints only when `self.training` is true. So from epoch 2 on, training ran without gradient checkpointing (and without dropout).
- Fix: `val_loss` restores train mode and empties the MPS cache.
- A regression test was added.

| # | Guarantee | Test |
|---|---|---|
| 14 | Tiebreak leaves balanced positions unchanged, prefers converting won positions (8.6× against 2.2×) and resisting in lost ones; a draw stays at 0.5; mates stay on top | `test_teacher.py::test_tiebreak_*` |
| 15 | Rows rebuild the exact position (history included) and carry every move's centipawns | `test_rows_carry_history_and_centipawns_for_the_bench` |
| 16 | **Sampling reproduces every exported arena draw** (u, p, chosen; 1,260 questions) | `test_arena_sim.py::test_sampling_reproduces_every_exported_arena_draw` |
| 17 | Positions with 20 or fewer moves get one question over all legal moves; above 20, the arena's balanced round-1 groups, then a final over the sampled winners | `test_narrow_position_*`, `test_wide_position_is_two_rounds` |
| 18 | Same seed gives the same game; options are shuffled per seed and ply; a first-slot bias is neutralised | `test_same_seed_*`, `test_options_are_shuffled_*`, `test_first_option_bias_*` |
| 19 | Forced moves are not asked; the win question comes on the 1st, 3rd, 5th... asked move; ply cap, checkmate and threefold (at the actual third occurrence) end the game; legs swap colours | `test_forced_*`, `test_win_question_*`, `test_ply_cap_*`, `test_checkmate_*`, `test_threefold_*`, `test_match_pair_*` |
| 20 | Elo: 100 points = 64%, start 1500, provisional under 20 matches, all-win records stay finite | `test_elo_*`, `test_ratings_*`, `test_all_wins_*` |
| 21 | Players: Stockfish finds mate; the human re-prompts and can resign; Laya and Julia-1 answer every option and the win question | `test_players.py` |
| 22 | Bench: an oracle gets top-1 1.0 and ACPL 0, a random mover doesn't; ECE, Wilson interval, cp cap; the report lists every run | `test_bench.py` |
| 23 | UCI engine speaks the protocol and returns legal moves; a terminal game reaches a result | `test_play.py` |
| 24 | train.py: soft cross-entropy, best epoch plus patience, Studio layout, validation restores train mode | `test_train.py` |
