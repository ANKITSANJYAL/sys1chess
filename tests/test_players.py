"""players: random mover, Stockfish at a skill level, human, and a System One checkpoint."""
from pathlib import Path

import chess
import pytest

from sys1chess import arena_sim as ar
from sys1chess import board_text as bt
from sys1chess import players as pl

BASE = Path(__file__).parents[1] / "data/models/laya-typed-decisions"


def test_random_player_is_uniform(fmt):
    q = bt.move_question([("e4", "pawn e2-e4"), ("d4", "pawn d2-d4"), ("c4", "pawn c2-c4")], fmt)
    out = pl.RandomPlayer().answer("state", {"move": q})
    assert out["move"] == pytest.approx({"e4": 1 / 3, "d4": 1 / 3, "c4": 1 / 3})
    assert pl.RandomPlayer().win("state", {}) == 0.5


def test_stockfish_player_plays_legal_moves_and_finds_mate(stockfish_path):
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    with pl.StockfishPlayer(skill=20, path=stockfish_path) as strong:
        assert board.san(strong.pick(board)) == "Qxf7#"
    with pl.StockfishPlayer(skill=0, path=stockfish_path) as weak:
        for _ in range(5):
            assert weak.pick(board) in board.legal_moves
    assert pl.StockfishPlayer.name_for(3) == "stockfish-3"


def test_human_player_reprompts_until_legal_and_accepts_san_or_uci():
    board = chess.Board()
    said = []
    inputs = iter(["zz", "e5", "e2e4"])
    h = pl.HumanPlayer(input_fn=lambda prompt: next(inputs), output_fn=said.append)
    assert h.pick(board) == chess.Move.from_uci("e2e4")
    assert sum("not a legal move" in s for s in said) == 2
    inputs = iter(["Nf3"])
    h = pl.HumanPlayer(input_fn=lambda prompt: next(inputs), output_fn=said.append)
    assert h.pick(board) == chess.Move.from_uci("g1f3")


def test_human_can_resign():
    h = pl.HumanPlayer(input_fn=lambda prompt: "resign", output_fn=lambda s: None)
    with pytest.raises(ar.Resign):
        h.pick(chess.Board())


def test_make_player_specs(stockfish_path):
    assert isinstance(pl.make_player("random"), pl.RandomPlayer)
    sf = pl.make_player("stockfish:6", stockfish_path=stockfish_path)
    assert isinstance(sf, pl.StockfishPlayer) and sf.skill == 6 and sf.name == "stockfish-6"
    sf.close()
    assert isinstance(pl.make_player("human"), pl.HumanPlayer)
    with pytest.raises(ValueError):
        pl.make_player("nonsense:1")


@pytest.mark.skipif(not BASE.exists(), reason="base checkpoint not downloaded (see docs/RESULTS.md)")
def test_laya_player_answers_every_option_and_the_win_question(fmt):
    board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5")
    opts = bt.option_labels(board)
    groups = bt.split_into_groups(opts, 20, __import__("random").Random(0))
    qs = {f"move.{i}": bt.move_question(g, fmt) for i, g in enumerate(groups)}
    with pl.LayaPlayer(BASE, name="laya-td") as p:
        out = p.answer(bt.state_text(board, fmt), qs)
        for qid, q in qs.items():
            assert set(out[qid]) == set(q["criteria"])
            assert sum(out[qid].values()) == pytest.approx(1.0, abs=1e-3)
        w = p.win(bt.state_text(board, fmt), bt.win_question(board, fmt))
        assert 0.0 <= w <= 1.0
        g = ar.play_game(p, pl.RandomPlayer(), fmt, seed="laya", max_plies=6)
        assert g["plies"] == 6


JULIA = Path(__file__).parents[1] / "data/models/julia-1"


@pytest.mark.skipif(not JULIA.exists(), reason="Julia-1 not downloaded (see docs/RESULTS.md)")
def test_julia_player_answers_every_option_and_the_win_question(fmt):
    board = chess.Board("6k1/5ppp/8/8/3N4/8/5PPP/6K1 w - - 0 30")
    qs = {"move": bt.move_question(bt.option_labels(board), fmt)}
    with pl.make_player(f"julia:{JULIA}", name="julia-1") as p:
        assert p.name == "julia-1" and p.asks_questions
        out = p.answer(bt.state_text(board, fmt), qs)
        assert set(out["move"]) == set(qs["move"]["criteria"])
        assert sum(out["move"].values()) == pytest.approx(1.0, abs=1e-6)
        assert 0.0 <= p.win(bt.state_text(board, fmt), bt.win_question(board, fmt)) <= 1.0


# --- CUDA / Linux support (Runpod) -------------------------------------------------------------

class _FakeTorch:
    def __init__(self, cuda, mps):
        self.cuda = type("C", (), {"is_available": staticmethod(lambda: cuda)})
        self.backends = type("B", (), {"mps": type("M", (), {"is_available": staticmethod(lambda: mps)})})


def test_pick_device_prefers_cuda_then_mps_then_cpu():
    assert pl.pick_device(_FakeTorch(cuda=True, mps=True)) == "cuda"
    assert pl.pick_device(_FakeTorch(cuda=False, mps=True)) == "mps"
    assert pl.pick_device(_FakeTorch(cuda=False, mps=False)) == "cpu"


def test_laya_backend_is_mlx_only_on_macos_with_laya_mlx():
    assert pl.laya_backend(platform="darwin", has_mlx=True) == "mlx"
    assert pl.laya_backend(platform="darwin", has_mlx=False) == "torch"
    assert pl.laya_backend(platform="linux", has_mlx=True) == "torch"


def test_make_player_laya_backend_specs(monkeypatch):
    seen = []

    class Rec:
        def __init__(self, path, name=None, backend="auto", device="auto"):
            seen.append((str(path), backend))

    monkeypatch.setattr(pl, "LayaPlayer", Rec)
    pl.make_player("laya:m1")
    pl.make_player("laya-torch:m2")
    pl.make_player("laya-mlx:m3")
    assert seen == [("m1", "auto"), ("m2", "torch"), ("m3", "mlx")]


def test_model_players_default_to_auto_device():
    import inspect
    for cls in (pl.LayaPlayer, pl.JuliaPlayer):
        assert inspect.signature(cls.__init__).parameters["device"].default == "auto"
    assert inspect.signature(pl.LayaPlayer.__init__).parameters["backend"].default == "auto"


@pytest.mark.skipif(not BASE.exists(), reason="base checkpoint not downloaded (see docs/RESULTS.md)")
def test_torch_backend_matches_mlx(fmt):
    """The pod runs Laya through torch on CUDA; the Mac through laya_mlx. Same answers, within noise."""
    import sys
    board = chess.Board("6k1/5ppp/8/8/3N4/8/5PPP/6K1 w - - 0 30")
    state, qs = bt.state_text(board, fmt), {"move": bt.move_question(bt.option_labels(board), fmt)}
    with pl.make_player(f"laya-torch:{BASE}") as t:
        assert t.backend == "torch"
        pt = t.answer(state, qs)["move"]
        assert sum(pt.values()) == pytest.approx(1.0, abs=1e-6)
    if sys.platform == "darwin":
        with pl.make_player(f"laya-mlx:{BASE}") as m:
            pm = m.answer(state, qs)["move"]
        assert max(abs(pt[k] - pm[k]) for k in pt) < 0.01


def test_apple_only_dependencies_are_marked_darwin():
    """`uv sync` on a Linux GPU pod must not try to install MLX."""
    import tomllib
    deps = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]["dependencies"]
    for name in ("mlx", "laya-mlx"):
        (dep,) = [d for d in deps if d.split(">")[0].split("=")[0].split(";")[0].strip() == name]
        assert "sys_platform == 'darwin'" in dep, dep


def test_default_stockfish_env_then_path_then_homebrew(monkeypatch, tmp_path):
    exe = tmp_path / "sf"
    monkeypatch.setenv("STOCKFISH", str(exe))
    assert pl.default_stockfish() == str(exe)
    monkeypatch.delenv("STOCKFISH")
    monkeypatch.setattr(pl.shutil, "which", lambda name: "/usr/local/bin/stockfish" if name == "stockfish" else None)
    assert pl.default_stockfish() == "/usr/local/bin/stockfish"
    monkeypatch.setattr(pl.shutil, "which", lambda name: None)
    assert pl.default_stockfish() == "/opt/homebrew/bin/stockfish"
