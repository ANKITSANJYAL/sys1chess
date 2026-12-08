"""teacher: Stockfish over ALL legal moves -> sharp soft labels + win probability."""
import math

import chess
import chess.engine
import pytest

from sys1chess import teacher as tc


def test_cp_to_win_prob_is_monotone_and_centered():
    assert tc.win_prob_from_cp(0) == pytest.approx(0.5)
    assert tc.win_prob_from_cp(300) > tc.win_prob_from_cp(100) > 0.5
    assert tc.win_prob_from_cp(-300) == pytest.approx(1 - tc.win_prob_from_cp(300))


def test_mate_values_prefer_faster_mates_and_slower_losses():
    v = lambda s: tc.score_value(s, mate_bonus=0.1)
    assert v(chess.engine.Mate(1)) > v(chess.engine.Mate(3)) > v(chess.engine.Cp(2000)) > 0.9
    assert v(chess.engine.Mate(-1)) < v(chess.engine.Mate(-5)) < v(chess.engine.Cp(-2000))


def test_soft_labels_sum_to_one_and_crush_blunders():
    values = {"best": 0.60, "ok": 0.57, "meh": 0.50, "blunder": 0.20}
    p = tc.soft_labels(values, temperature=0.03)
    assert math.isclose(sum(p.values()), 1.0, abs_tol=1e-9)
    assert p["best"] > p["ok"] > p["meh"] > p["blunder"]
    assert p["best"] > 0.6
    assert p["blunder"] < 1e-5


def test_soft_label_temperature_controls_sharpness():
    values = {"a": 0.6, "b": 0.55}
    assert tc.soft_labels(values, 0.01)["a"] > tc.soft_labels(values, 0.1)["a"]


def test_restrict_renormalises_over_subset():
    p = {"a": 0.7, "b": 0.2, "c": 0.1}
    r = tc.restrict(p, ["b", "c"])
    assert r == pytest.approx({"b": 2 / 3, "c": 1 / 3})


# ---------------------------------------------------------------- decided-position tiebreak

TB = dict(mate_bonus=0.1, tiebreak_weight=0.2, tiebreak_scale=1000, tiebreak_power=4)
Cp, Mate = chess.engine.Cp, chess.engine.Mate


def test_tiebreak_leaves_balanced_positions_alone():
    scores = {"a": Cp(30), "b": Cp(0), "c": Cp(-60)}
    with_tb = tc.move_values(scores, **TB)
    without = tc.move_values(scores, **{**TB, "tiebreak_weight": 0.0})
    for k in scores:
        assert with_tb[k] == pytest.approx(without[k], abs=2e-4)


def test_tiebreak_prefers_converting_in_won_positions():
    scores = {"crush": Cp(2000), "keep": Cp(1000), "mate2": Mate(2), "mate5": Mate(5)}
    off = tc.move_values(scores, **{**TB, "tiebreak_weight": 0.0})
    p_off = tc.soft_labels({k: off[k] for k in ("crush", "keep")}, 0.03)
    assert p_off["crush"] / p_off["keep"] < 3                # the saturation problem
    v = tc.move_values(scores, **TB)
    p = tc.soft_labels({k: v[k] for k in ("crush", "keep")}, 0.03)
    assert p["crush"] / p["keep"] > 5                       # fixed by the tiebreak
    assert v["mate2"] > v["mate5"] > v["crush"] > v["keep"]   # mates still on top


def test_tiebreak_prefers_resistance_in_lost_positions():
    v = tc.move_values({"hold": Cp(-600), "collapse": Cp(-1500), "mated": Mate(-3)}, **TB)
    p = tc.soft_labels(v, 0.03)
    assert p["hold"] / p["collapse"] > 5
    assert v["collapse"] > v["mated"]


def test_tiebreak_keeps_draw_at_one_half():
    v = tc.move_values({"draw": Cp(0), "win": Cp(900)}, **TB)
    assert v["draw"] == pytest.approx(0.5)


def test_analysis_carries_centipawns(stockfish_path):
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    with tc.Teacher(stockfish_path, depth=8, **TB) as t:
        a = t.analyse(board)
    assert set(a.cp) == set(a.values)
    assert a.cp["Qxf7#"] >= tc.MATE_CP - 1                 # mate reported as a huge cp
    assert a.cp["Qxf7#"] == max(a.cp.values())


def test_engine_scores_every_legal_move(stockfish_path):
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    with tc.Teacher(stockfish_path, depth=8) as t:
        a = t.analyse(board)
    assert set(a.values) == {board.san(m) for m in board.legal_moves}
    p = tc.soft_labels(a.values, 0.03)
    assert p["Qxf7#"] > 0.99                     # scholar's mate is found and dominates
    assert 0.0 <= a.win_prob <= 1.0 and a.win_prob > 0.9


def test_engine_sees_repetition_through_history(stockfish_path):
    # White is a queen up. With the game history, Qd1 completes a threefold repetition (a draw);
    # on a fresh board with the same FEN it is just a quiet winning move.
    board = chess.Board("6k1/8/8/8/8/8/8/3Q2K1 w - - 0 1")
    for san in ["Qd2", "Kh8", "Qd1", "Kg8", "Qd2", "Kh8"]:
        board.push_san(san)
    fresh = chess.Board(board.fen())
    with tc.Teacher(stockfish_path, depth=8) as t:
        with_history = t.analyse(board).values["Qd1"]
        without = t.analyse(fresh).values["Qd1"]
    assert with_history == pytest.approx(0.5, abs=0.02)
    assert without > 0.8
