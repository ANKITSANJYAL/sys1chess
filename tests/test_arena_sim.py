"""arena_sim: the arena's rules (RECON §f) -- seeded inverse-CDF sampling, shuffled options,
two rounds above 20 legal moves, forced moves, the win question cadence, draws, Elo."""
import collections
import hashlib

import chess
import pytest

from sys1chess import arena_sim as ar
from sys1chess import board_text as bt


class SpyPlayer:
    """Question-answering player with deterministic, uneven probabilities; records every call."""
    asks_questions = True

    def __init__(self, name="spy", favour_first=False):
        self.name = name
        self.calls, self.win_calls = [], []
        self.favour_first = favour_first

    def answer(self, state, questions):
        self.calls.append(questions)
        out = {}
        for qid, q in questions.items():
            labels = list(q["criteria"])
            if self.favour_first:
                w = [10.0] + [1.0] * (len(labels) - 1)
            else:
                w = [1 + hashlib.sha256(l.encode()).digest()[0] for l in labels]
            out[qid] = {l: x / sum(w) for l, x in zip(labels, w)}
        return out

    def win(self, state, question):
        self.win_calls.append(question)
        return 0.7

    def close(self):
        pass


class Scripted:
    asks_questions, name = False, "scripted"

    def __init__(self, sans, name="scripted"):
        self.sans, self.i, self.name = list(sans), 0, name

    def pick(self, board):
        m = board.parse_san(self.sans[self.i % len(self.sans)])
        self.i += 1
        return m

    def close(self):
        pass


# ---------------------------------------------------------------- sampling (CONFIRMED)

def test_sampling_reproduces_every_exported_arena_draw(arena_exports):
    n = 0
    for match in arena_exports:
        for dec in match["u_checks"]:
            for rnd in dec["rounds"]:
                for q in rnd:
                    assert q["keys"][ar.sample_index(q["p"], q["u"])] == q["chosen"]
                    n += 1
    assert n > 1000


def test_sample_index_edges():
    assert ar.sample_index([0.2, 0.3, 0.5], 0.0) == 0
    assert ar.sample_index([0.2, 0.3, 0.5], 0.2) == 1        # running total must PASS u
    assert ar.sample_index([0.2, 0.3, 0.5], 0.9999) == 2
    assert ar.sample_index([0.3, 0.3, 0.3], 0.95) == 2        # rounding short of 1: last option
    assert ar.sample_index([0.0, 0.0], 0.5) in (0, 1)         # all-zero: uniform fallback


# ---------------------------------------------------------------- one decision

NARROW = "6k1/5ppp/8/8/3N4/8/5PPP/6K1 w - - 0 30"                                   # 16 moves
WIDE = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5"      # 32 moves


def test_narrow_position_is_one_question_over_all_legal_moves(fmt):
    board, p = chess.Board(NARROW), SpyPlayer()
    move, rec = ar.decide_move(p, board, fmt, seed="s", ply=0)
    assert len(p.calls) == 1 and list(p.calls[0]) == ["move"]
    labels = list(p.calls[0]["move"]["criteria"])
    assert set(labels) == {board.san(m) for m in board.legal_moves}
    q = rec["rounds"][0][0]
    assert q["keys"][ar.sample_index(q["p"], q["u"])] == board.san(move) == q["chosen"]


def test_wide_position_is_two_rounds(fmt):
    board, p = chess.Board(WIDE), SpyPlayer()
    n = board.legal_moves.count()
    move, rec = ar.decide_move(p, board, fmt, seed="s", ply=0)
    r1, r2 = p.calls
    assert list(r1) == [f"move.{i}" for i in range(len(bt.group_sizes(n)))]
    assert [len(q["criteria"]) for q in r1.values()] == bt.group_sizes(n)
    assert sorted(l for q in r1.values() for l in q["criteria"]) == sorted(board.san(m) for m in board.legal_moves)
    assert list(r2) == ["move"]
    winners = [q["chosen"] for q in rec["rounds"][0]]
    assert sorted(r2["move"]["criteria"]) == sorted(winners)
    assert board.san(move) == rec["rounds"][1][0]["chosen"] and move in board.legal_moves


def test_options_are_shuffled_by_seed_and_ply(fmt):
    board = chess.Board(NARROW)
    orders = set()
    for ply in range(40):
        p = SpyPlayer()
        ar.decide_move(p, board, fmt, seed="s", ply=ply)
        orders.add(tuple(p.calls[0]["move"]["criteria"]))
    assert len(orders) > 35


def test_first_option_bias_is_neutralised_by_shuffling(fmt):
    board = chess.Board(NARROW)
    picks = collections.Counter()
    for ply in range(300):
        move, _ = ar.decide_move(SpyPlayer(favour_first=True), board, fmt, seed="b", ply=ply)
        picks[move] += 1
    assert len(picks) == board.legal_moves.count()           # the favoured slot holds a different move each time


def test_argmax_policy_takes_the_top_option(fmt):
    board, p = chess.Board(NARROW), SpyPlayer()
    move, rec = ar.decide_move(p, board, fmt, seed="s", ply=0, policy="argmax")
    q = rec["rounds"][0][0]
    assert q["chosen"] == q["keys"][max(range(len(q["p"])), key=q["p"].__getitem__)]


# ---------------------------------------------------------------- games

def test_same_seed_same_game_different_seed_different_game(fmt):
    g1 = ar.play_game(ar.RandomPlayer(), ar.RandomPlayer(), fmt, seed="abc", max_plies=40)
    g2 = ar.play_game(ar.RandomPlayer(), ar.RandomPlayer(), fmt, seed="abc", max_plies=40)
    g3 = ar.play_game(ar.RandomPlayer(), ar.RandomPlayer(), fmt, seed="xyz", max_plies=40)
    assert g1["moves"] == g2["moves"] and g1["moves"] != g3["moves"]


def test_ply_cap_is_a_draw_by_move_limit(fmt):
    g = ar.play_game(ar.RandomPlayer(), ar.RandomPlayer(), fmt, seed="cap", max_plies=10)
    assert g["plies"] == 10 and g["result"] == "1/2-1/2" and g["termination"] == "move_limit"


def test_checkmate_ends_the_game(fmt):
    g = ar.play_game(Scripted(["f3", "g4"]), Scripted(["e5", "Qh4#"]), fmt, seed="m")
    assert g["result"] == "0-1" and g["termination"] == "checkmate" and g["moves"][-1] == "Qh4#"


def test_threefold_repetition_is_an_automatic_draw(fmt):
    g = ar.play_game(Scripted(["Nf3", "Ng1"]), Scripted(["Nf6", "Ng8"]), fmt, seed="r")
    assert g["result"] == "1/2-1/2" and g["termination"] == "threefold_repetition" and g["plies"] == 8


def test_forced_moves_are_not_asked(fmt):
    start = "k7/8/8/8/8/8/8/1R4K1 b - - 0 1"                 # Black's only legal move is Ka7
    assert chess.Board(start).legal_moves.count() == 1
    p = SpyPlayer()
    g = ar.play_game(ar.RandomPlayer(), p, fmt, seed="f", max_plies=1, start_fen=start)
    assert p.calls == [] and g["decisions"][0]["kind"] == "forced" and g["moves"] == ["Ka7"]


def test_win_question_on_every_other_asked_move(fmt):
    p = SpyPlayer()
    g = ar.play_game(p, ar.RandomPlayer(), fmt, seed="w", max_plies=20)
    asked = [d for d in g["decisions"] if d["seat"] == 0 and d["kind"] == "model"]
    with_win = [d for d in asked if d.get("win") is not None]
    assert [asked.index(d) for d in with_win] == list(range(0, len(asked), 2))
    assert len(p.win_calls) == len(with_win)
    assert p.win_calls[0]["type"] == fmt["win"]["type"]


def test_match_pair_swaps_colours(fmt):
    a, b = ar.RandomPlayer("a"), ar.RandomPlayer("b")
    g1, g2 = ar.play_pair(a, b, fmt, seed="p", max_plies=6)
    assert (g1["white"], g1["black"]) == ("a", "b") and (g2["white"], g2["black"]) == ("b", "a")


def test_win_brier():
    games = [{"white": "m", "black": "o", "result": "1-0",
              "decisions": [{"player": "m", "win": 0.9}, {"player": "m", "win": 0.7}]},
             {"white": "o", "black": "m", "result": "1/2-1/2",
              "decisions": [{"player": "m", "win": 0.2}]}]
    assert ar.win_brier(games, "m") == pytest.approx(((0.1 ** 2) + (0.3 ** 2) + (0.2 ** 2)) / 3)


# ---------------------------------------------------------------- ratings

def test_elo_expected_score_matches_the_arena_note():
    assert ar.expected_score(1600, 1500) == pytest.approx(0.640, abs=0.001)


def test_ratings_start_at_1500_and_move_with_results():
    games = [("a", "b", 1.0)] * 30 + [("a", "b", 0.5)] * 10
    r = ar.fit_ratings(games)
    assert r["a"]["rating"] > 1500 > r["b"]["rating"]
    assert (r["a"]["rating"] + r["b"]["rating"]) / 2 == pytest.approx(1500, abs=1)
    assert r["a"]["lo"] < r["a"]["rating"] < r["a"]["hi"]
    assert r["a"]["matches"] == 40 and not r["a"]["provisional"]
    assert ar.fit_ratings([("c", "d", 0.5)] * 5)["c"]["provisional"]


def test_all_wins_stays_finite():
    r = ar.fit_ratings([("sf", "rand", 1.0)] * 50)
    assert 1500 < r["sf"]["rating"] < 3500
