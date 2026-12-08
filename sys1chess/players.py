"""Players for arena_sim, bench and play: a System One checkpoint (Laya), Stockfish at a skill
level, the random mover and a human at the terminal."""
import importlib.util
import os
import shutil
import sys
import warnings
from pathlib import Path

import chess
import chess.engine

from .arena_sim import RandomPlayer, Resign

HOMEBREW_STOCKFISH = "/opt/homebrew/bin/stockfish"


def default_stockfish() -> str:
    """$STOCKFISH, else `stockfish` on PATH (the Runpod pod), else the Homebrew path (the Mac)."""
    return os.environ.get("STOCKFISH") or shutil.which("stockfish") or HOMEBREW_STOCKFISH

__all__ = ["RandomPlayer", "Resign", "StockfishPlayer", "HumanPlayer", "LayaPlayer", "JuliaPlayer",
           "make_player", "pick_device", "laya_backend"]


def pick_device(torch=None) -> str:
    """cuda (Runpod) > mps (Apple silicon) > cpu."""
    if torch is None:
        import torch
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def laya_backend(platform: str | None = None, has_mlx: bool | None = None) -> str:
    """laya_mlx (what the Studio runs) on macOS when installed; upstream torch `laya` elsewhere."""
    platform = sys.platform if platform is None else platform
    if has_mlx is None:
        has_mlx = importlib.util.find_spec("laya_mlx") is not None
    return "mlx" if platform == "darwin" and has_mlx else "torch"


class _Closing:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class StockfishPlayer(_Closing):
    """Stockfish at a UCI "Skill Level" (0-20), asked for a move directly (not through the arena
    protocol: the grouping rules constrain models, not the reference opponent)."""
    asks_questions = False

    def __init__(self, skill: int, path: str | None = None, nodes: int = 50_000, name: str | None = None):
        self.skill, self.nodes = skill, nodes
        self.name = name or self.name_for(skill)
        self.engine = chess.engine.SimpleEngine.popen_uci(path or default_stockfish())
        self.engine.configure({"Threads": 1, "Hash": 16, "Skill Level": skill})

    @staticmethod
    def name_for(skill: int) -> str:
        return f"stockfish-{skill}"

    def pick(self, board: chess.Board) -> chess.Move:
        return self.engine.play(board, chess.engine.Limit(nodes=self.nodes)).move

    def close(self):
        self.engine.quit()


class HumanPlayer(_Closing):
    """Reads moves (SAN like Nf3, or UCI like g1f3) from the terminal. 'resign' resigns."""
    asks_questions = False

    def __init__(self, name: str = "human", input_fn=input, output_fn=print):
        self.name, self.input_fn, self.output_fn = name, input_fn, output_fn

    def pick(self, board: chess.Board) -> chess.Move:
        while True:
            text = self.input_fn("your move> ").strip()
            if text.lower() in ("resign", "quit", "exit"):
                raise Resign()
            if text.lower() in ("help", "?", "moves"):
                self.output_fn("legal: " + " ".join(sorted(board.san(m) for m in board.legal_moves)))
                continue
            move = None
            for parse in (board.parse_san, board.parse_uci):
                try:
                    move = parse(text)
                    break
                except ValueError:
                    continue
            if move is not None and move in board.legal_moves:
                return move
            self.output_fn(f"{text!r} is not a legal move here (type 'help' for the list).")

    def close(self):
        pass


class LayaPlayer(_Closing):
    """A local System One (Laya) checkpoint. backend="auto" uses laya_mlx on Apple silicon (what the
    Studio uses) and upstream torch `laya` elsewhere (CUDA on Runpod). Both return the same answer
    shape and agree to ~0.002 on probabilities (tests/test_players.py::test_torch_backend_matches_mlx)."""
    asks_questions = True

    def __init__(self, path, name: str | None = None, backend: str = "auto", device: str = "auto"):
        self.path = Path(path)
        self.name = name or self.path.name
        self.backend = laya_backend() if backend == "auto" else backend
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.backend == "mlx":
                import laya_mlx
                self.agent = laya_mlx.load(str(self.path))
            else:
                import laya
                self.device = pick_device() if device == "auto" else device
                self.agent = laya.load(str(self.path), device=self.device)

    def answer(self, state, questions):
        out = self.agent.predict(state, questions)["answers"]
        res = {}
        for qid in questions:
            probs = out[qid]["probabilities"]
            total = sum(probs.values()) or 1.0
            res[qid] = {k: v / total for k, v in probs.items()}      # the runtime rounds to 4 places
        return res

    def win(self, state, question):
        return float(self.agent.predict(state, {"win": question})["answers"]["win"]["noul"])

    def close(self):
        self.agent = None


class JuliaPlayer(_Closing):
    """Supersonic Labs' Julia-1 (SupersonicLabs/Julia-1 on Hugging Face), through the plain-torch
    TransformerEngine in the checkpoint's own `julia` package. Its `load_model` goes through a
    router with native code, which is not used (or downloaded). The checkpoint folder is appended
    LAST to sys.path so nothing in it can shadow an installed module. Note: Julia's typed API shows
    the model only the option descriptions ("knight g1-f3"), not "key: description". On CUDA its
    engine runs under bf16 autocast; on MPS/CPU in fp32."""
    asks_questions = True

    def __init__(self, path, name: str | None = None, device: str = "auto"):
        root = Path(path).resolve()
        self.name = name or root.name
        device = pick_device() if device == "auto" else device
        if str(root) not in sys.path:
            sys.path.append(str(root))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from julia.inference import TransformerEngine
            self.engine = TransformerEngine(str(root), device=device)

    def answer(self, state, questions):
        out = self.engine.predict(state=state, questions=questions)["answers"]
        return {qid: dict(out[qid]["probabilities"]) for qid in questions}

    def win(self, state, question):
        return float(self.engine.predict(state=state, questions={"win": question})["answers"]["win"]["noul"])

    def close(self):
        self.engine = None


def make_player(spec: str, stockfish_path: str | None = None, name: str | None = None):
    """random | human | stockfish:<skill> | laya:<dir> | laya-torch:<dir> | laya-mlx:<dir> | julia:<dir>
    | <Laya checkpoint dir>. laya:<dir> picks the backend automatically (mlx on macOS, torch elsewhere)."""
    kind, _, arg = spec.partition(":")
    if spec == "random":
        return RandomPlayer(name or "random")
    if spec == "human":
        return HumanPlayer(name or "human")
    if kind == "stockfish":
        return StockfishPlayer(int(arg), path=stockfish_path, name=name)
    if kind in ("laya", "laya-torch", "laya-mlx"):
        return LayaPlayer(arg, name=name, backend={"laya": "auto"}.get(kind, kind.removeprefix("laya-")))
    if kind == "julia":
        return JuliaPlayer(arg, name=name)
    if Path(spec).is_dir():
        return LayaPlayer(spec, name=name)
    raise ValueError(f"unknown player {spec!r}: use random, human, stockfish:<0-20>, laya[-torch|-mlx]:<dir> or julia:<dir>")
