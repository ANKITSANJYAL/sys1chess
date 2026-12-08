"""Players for arena_sim, bench and play: a System One checkpoint (Laya), Stockfish at a skill
level, the random mover and a human at the terminal."""
import sys
import warnings
from pathlib import Path

import chess
import chess.engine

from .arena_sim import RandomPlayer, Resign

DEFAULT_STOCKFISH = "/opt/homebrew/bin/stockfish"

__all__ = ["RandomPlayer", "Resign", "StockfishPlayer", "HumanPlayer", "LayaPlayer", "JuliaPlayer",
           "make_player"]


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
        self.engine = chess.engine.SimpleEngine.popen_uci(path or DEFAULT_STOCKFISH)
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
    """A local System One (Laya) checkpoint. Uses laya_mlx on Apple silicon (what the Studio uses),
    or upstream torch `laya` with backend="torch"."""
    asks_questions = True

    def __init__(self, path, name: str | None = None, backend: str = "mlx", device: str = "mps"):
        self.path = Path(path)
        self.name = name or self.path.name
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if backend == "mlx":
                import laya_mlx
                self.agent = laya_mlx.load(str(self.path))
            else:
                import laya
                self.agent = laya.load(str(self.path), device=device)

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
    the model only the option descriptions ("knight g1-f3"), not "key: description"."""
    asks_questions = True

    def __init__(self, path, name: str | None = None, device: str = "mps"):
        root = Path(path).resolve()
        self.name = name or root.name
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
    """random | human | stockfish:<skill> | laya:<dir> | julia:<dir> | <Laya checkpoint dir>"""
    kind, _, arg = spec.partition(":")
    if spec == "random":
        return RandomPlayer(name or "random")
    if spec == "human":
        return HumanPlayer(name or "human")
    if kind == "stockfish":
        return StockfishPlayer(int(arg), path=stockfish_path, name=name)
    if kind == "laya":
        return LayaPlayer(arg, name=name)
    if kind == "julia":
        return JuliaPlayer(arg, name=name)
    if Path(spec).is_dir():
        return LayaPlayer(spec, name=name)
    raise ValueError(f"unknown player {spec!r}: use random, human, stockfish:<0-20> or laya:<dir>")
