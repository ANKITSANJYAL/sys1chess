"""bench: decision metrics on the test split, game metrics vs opponents, the results report."""
import json
import random

import chess
import pytest

from sys1chess import bench as bn
from sys1chess import dataset as ds
from sys1chess import players as pl
from sys1chess.positions import Position
from tests.test_dataset import fake_analyse, random_positions


class OraclePlayer:
    """Puts all probability on the option with the best centipawns (as the test rows record them)."""
    asks_questions, name = True, "oracle"

    def __init__(self):
        self.cp = {}

    def answer(self, state, questions):
        out = {}
        for qid, q in questions.items():
            labels = list(q["criteria"])
            best = max(labels, key=lambda l: self.cp[l])
            out[qid] = {l: 1.0 if l == best else 0.0 for l in labels}
        return out

    def win(self, state, question):
        return 0.5

    def close(self):
        pass


@pytest.fixture()
def test_split(tmp_path, dcfg, fmt):
    rows = []
    for i, p in enumerate(random_positions(25, seed=21, per_game=2)):
        p.split = "test"
        rows += ds.make_rows(p, fake_analyse(p.board()), fmt, dcfg, random.Random(i), pos_id=f"p{i}")
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def test_load_test_positions_one_per_position(test_split):
    positions = bn.load_test_positions(test_split)
    assert len({p["pos_id"] for p in positions}) == len(positions) > 20
    p = positions[0]
    assert set(p["cp"]) == {p["board"].san(m) for m in p["board"].legal_moves}


def test_cp_loss_is_capped():
    assert bn.cp_loss({"a": 50, "b": -2000}, "b") == 1000
    assert bn.cp_loss({"a": 50, "b": 20}, "b") == 30
    assert bn.cp_loss({"a": 50, "b": 20}, "a") == 0


def test_ece():
    assert bn.ece([0.8] * 10, [1] * 8 + [0] * 2) == pytest.approx(0.0, abs=1e-9)
    assert bn.ece([0.99] * 10, [1] * 5 + [0] * 5) == pytest.approx(0.49, abs=1e-9)


def test_wilson_interval_contains_the_score():
    lo, hi = bn.wilson(7, 10)
    assert lo < 0.7 < hi and 0 <= lo and hi <= 1


def test_oracle_gets_perfect_decisions_random_does_not(test_split, fmt):
    positions = bn.load_test_positions(test_split)
    oracle = OraclePlayer()
    m = bn.decision_metrics(oracle, positions, fmt, seed="t", on_position=lambda p: oracle.cp.update(p["cp"]))
    assert m["top1_agreement"] == 1.0 and m["sampled_agreement"] == 1.0
    assert m["acpl_argmax"] == 0 and m["acpl_sampled"] == 0
    r = bn.decision_metrics(pl.RandomPlayer(), positions, fmt, seed="t")
    assert r["top1_agreement"] < 0.5 and r["acpl_sampled"] > 0
    assert r["positions"] == len(positions)
    assert {"ece", "first_option_bias_pts", "blunder_rate_sampled", "median_ms"} <= set(r)


def test_game_metrics_vs_an_opponent(fmt):
    m = bn.game_metrics(pl.RandomPlayer("me"), pl.RandomPlayer("them"), n_games=4, fmt=fmt,
                        seed="g", max_plies=12)
    assert m["games"] == 4 and m["wins"] + m["draws"] + m["losses"] == 4
    assert 0 <= m["score_lo"] <= m["score"] <= m["score_hi"] <= 1
    assert m["colours"] == {"white": 2, "black": 2}


def test_results_markdown_lists_every_run(tmp_path):
    for name, top1 in (("random", 0.03), ("laya-td-base", 0.21)):
        (tmp_path / f"{name}.json").write_text(json.dumps({
            "name": name, "model": name, "decisions": {"positions": 10, "top1_agreement": top1,
            "sampled_agreement": top1, "acpl_argmax": 300, "acpl_sampled": 400, "ece": 0.1,
            "blunder_rate_sampled": 0.3, "first_option_bias_pts": 1.0, "median_ms": 5},
            "games": {"stockfish-0": {"games": 4, "wins": 0, "draws": 1, "losses": 3, "score": 0.125,
                                      "score_lo": 0.02, "score_hi": 0.5, "win_brier": 0.2}},
            "ratings": {name: {"rating": 1400, "lo": 1300, "hi": 1500, "matches": 4, "provisional": True}}}))
    md = bn.results_markdown(tmp_path)
    assert "random" in md and "laya-td-base" in md and "0.210" in md and "stockfish-0" in md


def test_results_ignore_non_bench_json(tmp_path):
    """runs/<training run>/training.json must not be read as a bench result (it broke RESULTS.md)."""
    runs, out = tmp_path / "runs", tmp_path / "RESULTS.md"
    (runs / "v1-first").mkdir(parents=True)
    (runs / "v1-first/training.json").write_text(json.dumps({"run_id": "v1-first", "best_epoch": 2}))
    (runs / "eval").mkdir()
    (runs / "eval/sys1chess-v1.json").write_text(json.dumps({
        "name": "sys1chess-v1", "model": "laya:runs/v1-first/model",
        "games": {"random": {"games": 2, "wins": 2, "draws": 0, "losses": 0, "score": 1.0,
                             "score_lo": 0.34, "score_hi": 1.0, "win_brier": 0.1}},
        "ratings": {}}))
    bn.write_results(runs, out)
    md = out.read_text()
    assert "sys1chess-v1" in md and "`eval`" in md and "v1-first`" not in md
