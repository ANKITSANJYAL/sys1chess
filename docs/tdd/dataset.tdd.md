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
