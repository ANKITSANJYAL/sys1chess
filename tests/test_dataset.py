"""dataset: splits by game, duplicate cap, phase quotas, rows (options, labels, shuffling,
format), the laya-train JSONL schema, and the CLI."""
import collections
import hashlib
import json
import math
import random

import chess
import pytest

from sys1chess import board_text as bt
from sys1chess import dataset as ds
from sys1chess.positions import Position
from sys1chess.teacher import Analysis


# ---------------------------------------------------------------- helpers

def fake_analyse(board):
    """Deterministic stand-in for Stockfish: a pseudo-random value per (position, move)."""
    values = {}
    key = bt.position_key(board)
    for m in board.legal_moves:
        h = hashlib.sha256((key + m.uci()).encode()).digest()
        values[board.san(m)] = h[0] / 255
    cp = {k: int((v - 0.5) * 800) for k, v in values.items()}
    return Analysis(values=values, win_prob=(hashlib.sha256(key.encode()).digest()[0]) / 255, cp=cp)


def random_positions(n_games, seed, per_game=3, plies=60):
    rng = random.Random(seed)
    out = []
    for g in range(n_games):
        b = chess.Board()
        moves = []
        for _ in range(plies):
            if b.is_game_over(claim_draw=True):
                break
            m = rng.choice(list(b.legal_moves))
            moves.append(m.uci())
            b.push(m)
        plies_ok = [i for i in range(len(moves))]
        for i in rng.sample(plies_ok, min(per_game, len(plies_ok))):
            p = Position(f"rand:{seed}-{g}", "random", chess.STARTING_FEN, moves[:i])
            bb = p.board()
            if not bb.is_game_over(claim_draw=True) and bb.legal_moves.count() >= 2:
                out.append(p)
    return out


WIDE_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5"    # > 20 moves
NARROW_FEN = "6k1/5ppp/8/8/3N4/8/5PPP/6K1 w - - 0 30"                               # 16 moves
assert chess.Board(WIDE_FEN).legal_moves.count() > 20
assert 2 < chess.Board(NARROW_FEN).legal_moves.count() <= 20


def pos_from_fen(fen, game="g"):
    return Position(game, "test", fen, [])


def rows_for(fen, dcfg, fmt, seed=0, game="g"):
    p = pos_from_fen(fen, game)
    p.split = "train"
    return ds.make_rows(p, fake_analyse(p.board()), fmt, dcfg, random.Random(seed), pos_id="p0")


def legal_labels(board, fmt):
    return {bt.option_label(o, fmt) for o in bt.option_labels(board)}


# ---------------------------------------------------------------- splits by game

def test_split_is_a_function_of_the_game_only(dcfg):
    assert ds.assign_split("lichess:abc", dcfg) == ds.assign_split("lichess:abc", dcfg)
    counts = collections.Counter(ds.assign_split(f"g{i}", dcfg) for i in range(20000))
    for split in ("train", "val", "test"):
        assert counts[split] / 20000 == pytest.approx(dcfg["splits"][split], abs=0.015)


# ---------------------------------------------------------------- duplicate cap

def test_duplicate_cap_limits_copies_and_keeps_one_split(dcfg):
    start = [Position(f"g{i}", "test", chess.STARTING_FEN, []) for i in range(40)]
    for p in start:
        p.split = ds.assign_split(p.game_id, dcfg)
    assert {p.split for p in start} == {"train", "val", "test"}       # the copies span splits
    kept = ds.cap_duplicates(start, max_per_position=3, exclusive_splits=True)
    assert len(kept) == 3
    assert {p.split for p in kept} == {"train"}


def test_duplicate_cap_without_train_copies_prefers_val(dcfg):
    ps_ = [Position(f"g{i}", "test", chess.STARTING_FEN, []) for i in range(4)]
    for p, s in zip(ps_, ["test", "val", "test", "val"]):
        p.split = s
    kept = ds.cap_duplicates(ps_, max_per_position=3, exclusive_splits=True)
    assert [p.split for p in kept] == ["val", "val"]


def test_duplicate_cap_keeps_distinct_positions():
    a = Position("g1", "test", chess.STARTING_FEN, ["e2e4"])
    b = Position("g2", "test", chess.STARTING_FEN, ["d2d4"])
    for p in (a, b):
        p.split = "train"
    assert ds.cap_duplicates([a, b], 1, True) == [a, b]


# ---------------------------------------------------------------- phase quotas

def test_select_by_phase_hits_targets(dcfg):
    cands = random_positions(400, seed=1, per_game=4, plies=120)
    targets = dcfg["phases"]
    chosen = ds.select_by_phase(cands, 300, dcfg, random.Random(0))
    assert len(chosen) == 300
    phases = collections.Counter(p.meta["phase"] for p in chosen)
    available = collections.Counter(p.meta["phase"] for p in cands)
    for ph in ("opening", "middlegame", "endgame"):
        want = min(round(300 * targets[ph]), available[ph])
        assert phases[ph] >= want - 2


# ---------------------------------------------------------------- rows: options

def test_full_row_has_every_legal_move_exactly_once(dcfg, fmt):
    board = chess.Board(NARROW_FEN)
    rows = rows_for(NARROW_FEN, dcfg, fmt)
    full = [r for r in rows if r["meta"]["kind"] == "full"]
    assert len(full) == 1
    crit = full[0]["questions"]["move"]["criteria"]
    assert set(crit) == legal_labels(board, fmt) and len(crit) == board.legal_moves.count()


def test_wide_position_gets_arena_group_and_final_rows(dcfg, fmt):
    board = chess.Board(WIDE_FEN)
    n = board.legal_moves.count()
    assert n > 20
    rows = rows_for(WIDE_FEN, dcfg, fmt)
    kinds = collections.Counter(r["meta"]["kind"] for r in rows)
    assert kinds["group"] == 1 and kinds["final"] == 1 and kinds["full"] == 0
    legal = legal_labels(board, fmt)
    group = next(r for r in rows if r["meta"]["kind"] == "group")
    final = next(r for r in rows if r["meta"]["kind"] == "final")
    assert len(group["questions"]["move"]["criteria"]) in bt.group_sizes(n)
    assert len(final["questions"]["move"]["criteria"]) == len(bt.group_sizes(n))
    for r in (group, final):
        assert set(r["questions"]["move"]["criteria"]) <= legal


def test_every_row_has_legal_distinct_options_within_arena_cap(dcfg, fmt):
    for p in random_positions(60, seed=2):
        p.split = "train"
        board = p.board()
        legal = legal_labels(board, fmt)
        for r in ds.make_rows(p, fake_analyse(board), fmt, dcfg, random.Random(0), pos_id="x"):
            crit = list(r["questions"]["move"]["criteria"])
            assert 2 <= len(crit) <= fmt["move"]["max_options"]
            assert len(set(crit)) == len(crit)
            assert set(crit) <= legal
            if r["meta"]["kind"] == "full":
                assert set(crit) == legal


def test_subset_rows_appear_at_configured_rate(dcfg, fmt):
    dcfg["rows"]["subset_rate"] = 1.0
    rows = rows_for(NARROW_FEN, dcfg, fmt)
    sub = [r for r in rows if r["meta"]["kind"] == "subset"]
    assert len(sub) == 1
    assert 2 <= len(sub[0]["questions"]["move"]["criteria"]) < chess.Board(NARROW_FEN).legal_moves.count()
    dcfg["rows"]["subset_rate"] = 0.0
    assert not [r for r in rows_for(NARROW_FEN, dcfg, fmt) if r["meta"]["kind"] == "subset"]


def test_rows_carry_history_and_centipawns_for_the_bench(dcfg, fmt):
    p = random_positions(5, seed=11)[0]
    p.split = "train"
    a = fake_analyse(p.board())
    rows = ds.make_rows(p, a, fmt, dcfg, random.Random(0), pos_id="x")
    for r in rows:
        assert r["meta"]["start_fen"] == p.start_fen and r["meta"]["history"] == p.history
        assert r["meta"]["cp"] == a.cp
        rebuilt = Position("x", "t", r["meta"]["start_fen"], r["meta"]["history"]).board()
        assert bt.state_text(rebuilt, fmt) == r["state"]          # the exact position, history included


# ---------------------------------------------------------------- rows: labels

def test_move_labels_sum_to_one_and_cover_the_options(dcfg, fmt):
    for p in random_positions(40, seed=3):
        p.split = "train"
        for r in ds.make_rows(p, fake_analyse(p.board()), fmt, dcfg, random.Random(1), pos_id="x"):
            probs = r["gold"]["move"]["probabilities"]
            assert set(probs) == set(r["questions"]["move"]["criteria"])
            assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-6)
            assert all(v >= 0 for v in probs.values())


def test_subset_labels_are_the_teacher_restricted_to_the_subset(dcfg, fmt):
    p = pos_from_fen(WIDE_FEN)
    p.split = "train"
    a = fake_analyse(p.board())
    full = ds.soft_labels_for(p.board(), a, fmt, dcfg)
    group = next(r for r in ds.make_rows(p, a, fmt, dcfg, random.Random(0), pos_id="x")
                 if r["meta"]["kind"] == "group")
    probs = group["gold"]["move"]["probabilities"]
    total = sum(full[k] for k in probs)
    for k, v in probs.items():
        assert v == pytest.approx(full[k] / total, abs=1e-6)


def test_win_label_soft_and_hard(dcfg, fmt):
    dcfg["rows"]["win_rate"] = 1.0
    p = pos_from_fen(NARROW_FEN)
    p.split = "train"
    a = Analysis(values=fake_analyse(p.board()).values, win_prob=0.8)
    main = ds.make_rows(p, a, fmt, dcfg, random.Random(0), pos_id="x")[0]
    wid = fmt["win"]["question_id"]
    assert main["gold"][wid]["probabilities"] == pytest.approx({"false": 0.2, "true": 0.8})
    dcfg["rows"]["win_label"] = "hard"
    main = ds.make_rows(p, a, fmt, dcfg, random.Random(0), pos_id="x")[0]
    assert main["gold"][wid]["probabilities"] == {"false": 0.0, "true": 1.0}


def test_win_question_only_on_main_rows_at_configured_rate(dcfg, fmt):
    wid = fmt["win"]["question_id"]
    with_win = total = 0
    for seed in range(400):
        rows = rows_for(NARROW_FEN, dcfg, fmt, seed=seed)
        total += 1
        with_win += wid in rows[0]["questions"]
        assert all(wid not in r["questions"] for r in rows[1:])
    assert with_win / total == pytest.approx(dcfg["rows"]["win_rate"], abs=0.08)


# ---------------------------------------------------------------- rows: shuffling

def test_option_order_is_shuffled_on_every_row(dcfg, fmt):
    board = chess.Board(NARROW_FEN)
    generation_order = [bt.option_label(o, fmt) for o in bt.option_labels(board)]
    best = max(fake_analyse(board).values.items(), key=lambda kv: kv[1])[0]
    orders, best_slots = set(), collections.Counter()
    for seed in range(300):
        full = rows_for(NARROW_FEN, dcfg, fmt, seed=seed)[0]
        order = list(full["questions"]["move"]["criteria"])
        orders.add(tuple(order))
        best_slots[order.index(best)] += 1
    assert tuple(generation_order) not in orders or len(orders) > 250
    assert len(orders) > 250                                  # nearly every row has its own order
    assert len(best_slots) >= len(generation_order) - 2       # the best move lands everywhere
    assert max(best_slots.values()) < 300 * 0.15              # and never favours a slot


# ---------------------------------------------------------------- rows: format = config

def test_rows_follow_the_format_config(dcfg, fmt):
    dcfg["rows"]["win_rate"] = 1.0
    dcfg["rows"]["instruction_variant_rate"] = 0.5
    mv, wn = fmt["move"], fmt["win"]
    seen_move, seen_win = set(), set()
    for seed in range(200):
        for r in rows_for(WIDE_FEN, dcfg, fmt, seed=seed):
            assert r["state"] == bt.state_text(chess.Board(WIDE_FEN), fmt)
            q = r["questions"]["move"]
            assert q["type"] == "choice"
            assert q["instructions"] in [mv["instructions"], *mv["instruction_variants"]]
            seen_move.add(q["instructions"])
            if wn["question_id"] in r["questions"]:
                w = r["questions"][wn["question_id"]]
                assert w["type"] == wn["type"]
                allowed = [wn["instructions"], *[v.format(side="White") for v in wn["instruction_variants"]]]
                assert w["instructions"] in allowed
                seen_win.add(w["instructions"])
    assert mv["instructions"] in seen_move and len(seen_move) > 1
    assert wn["instructions"] in seen_win and len(seen_win) > 1


def test_variant_rate_zero_uses_only_the_placeholder_wording(dcfg, fmt):
    dcfg["rows"]["instruction_variant_rate"] = 0.0
    for seed in range(50):
        for r in rows_for(WIDE_FEN, dcfg, fmt, seed=seed):
            assert r["questions"]["move"]["instructions"] == fmt["move"]["instructions"]


# ---------------------------------------------------------------- end to end: JSONL schema

def laya_check_row(row):
    """The checks laya-train's items_from_rows / Agent._check_question / target_from_gold make."""
    assert isinstance(row["state"], str) and row["state"].strip()
    for qid, q in row["questions"].items():
        assert q["type"] in ("choice", "noul") and isinstance(q["instructions"], str) and q["instructions"]
        gold = row["gold"][qid]["probabilities"]
        if q["type"] == "choice":
            assert isinstance(q["criteria"], dict) and q["criteria"]
            assert set(gold) <= set(q["criteria"])
        else:
            assert set(gold) == {"false", "true"}
        assert math.isclose(sum(gold.values()), 1.0, abs_tol=1e-6)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture()
def built(tmp_path, dcfg, fmt):
    cands = random_positions(300, seed=4, per_game=4)
    # Plant heavy duplication: 30 games that all contain the start position after 1.e4.
    cands += [Position(f"dup:{i}", "random", chess.STARTING_FEN, ["e2e4"]) for i in range(30)]
    meta = ds.build_dataset(cands, 400, dcfg, fmt, tmp_path, analyse=fake_analyse, workers=1)
    return tmp_path, meta


def test_build_writes_the_laya_train_schema(built):
    out, meta = built
    for split in ("train", "val", "test"):
        rows = read_jsonl(out / f"{split}.jsonl")
        assert rows
        for r in rows:
            assert set(r) == {"id", "game_id", "split", "state", "questions", "gold", "meta"}
            assert r["split"] == split
            laya_check_row(r)
    assert json.loads((out / "meta.json").read_text())["counts"] == meta["counts"]


def test_build_no_game_in_two_splits(built):
    out, _ = built
    games = {s: {r["game_id"] for r in read_jsonl(out / f"{s}.jsonl")} for s in ("train", "val", "test")}
    assert not games["train"] & games["val"]
    assert not games["train"] & games["test"]
    assert not games["val"] & games["test"]


def test_build_duplicate_cap_and_no_position_in_two_splits(built, dcfg):
    out, _ = built
    by_key = collections.defaultdict(set)          # position key -> {(split, pos_id)}
    for s in ("train", "val", "test"):
        for r in read_jsonl(out / f"{s}.jsonl"):
            by_key[r["meta"]["position_key"]].add((s, r["meta"]["pos_id"]))
    assert max(len(v) for v in by_key.values()) <= dcfg["dedup"]["max_per_position"]
    assert all(len({s for s, _ in v}) == 1 for v in by_key.values())
    after_e4 = bt.position_key(Position("x", "t", chess.STARTING_FEN, ["e2e4"]).board())
    assert 1 <= len(by_key[after_e4]) <= dcfg["dedup"]["max_per_position"]


def test_tiebreak_settings_are_in_the_dataset_config(dcfg):
    t = dcfg["teacher"]
    assert t["tiebreak_weight"] > 0 and t["tiebreak_scale"] > 0 and t["tiebreak_power"] >= 1


def test_build_meta_reports_mix(built):
    _, meta = built
    assert sum(meta["counts"]["positions"].values()) == 400
    assert set(meta["phases"]) <= {"opening", "middlegame", "endgame"}
    assert meta["config"]["teacher"]["label_temperature"] == 0.03


def test_label_positions_with_stockfish_pool_matches_single_process(dcfg, stockfish_path):
    dcfg["teacher"].update(stockfish=stockfish_path, depth=6)
    positions = random_positions(3, seed=9, per_game=1)
    one = ds.label_positions(positions, dcfg, workers=1)
    two = ds.label_positions(positions, dcfg, workers=2)
    for p, a, b in zip(positions, one, two):
        assert set(a.values) == {p.board().san(m) for m in p.board().legal_moves}
        assert a.values == b.values and a.win_prob == b.win_prob      # deterministic across processes


def test_cli_args():
    a = ds.parse_args(["--positions", "2000", "--out", "data/smoke"])
    assert a.positions == 2000 and str(a.out) == "data/smoke"
