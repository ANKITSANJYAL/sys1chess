"""Stockfish teacher: scores ALL legal moves (MultiPV = number of legal moves) with the game's
move history, turns them into sharp soft labels, and reads P(win) for the side to move."""
import math
from dataclasses import dataclass

import chess
import chess.engine

# Lichess's centipawn -> win-probability logistic.
_CP_SLOPE = 0.00368208


@dataclass
class Analysis:
    values: dict[str, float]      # SAN -> value for the side to move (win prob; mates outside [0, 1])
    win_prob: float               # Stockfish WDL: P(win) for the side to move


def win_prob_from_cp(cp: float) -> float:
    return 1.0 / (1.0 + math.exp(-_CP_SLOPE * cp))


def score_value(score: chess.engine.Score, mate_bonus: float) -> float:
    """Value of a move for the mover. Mates sit outside [0, 1] so that a faster mate beats a slower
    one and any mate beats a merely winning position (and the reverse for being mated)."""
    mate = score.mate()
    if mate is not None:
        if mate > 0:
            return 1.0 + mate_bonus / mate
        return -mate_bonus / max(1, -mate)
    return win_prob_from_cp(score.score())


def soft_labels(values: dict[str, float], temperature: float) -> dict[str, float]:
    """p(move) proportional to exp((v - v_best) / temperature)."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    best = max(values.values())
    w = {k: math.exp((v - best) / temperature) for k, v in values.items()}
    total = sum(w.values())
    return {k: x / total for k, x in w.items()}


def restrict(probs: dict[str, float], keys) -> dict[str, float]:
    """The distribution renormalised over `keys` (equal to a softmax inside the subset)."""
    sub = {k: probs[k] for k in keys}
    total = sum(sub.values())
    if total <= 0:
        return {k: 1.0 / len(sub) for k in sub}
    return {k: v / total for k, v in sub.items()}


class Teacher:
    """One Stockfish process, 1 thread, fixed depth: deterministic for a given position+history."""

    def __init__(self, path: str, depth: int = 10, hash_mb: int = 32, mate_bonus: float = 0.1):
        self.depth = depth
        self.mate_bonus = mate_bonus
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        self.engine.configure({"Threads": 1, "Hash": hash_mb, "UCI_ShowWDL": True})

    def analyse(self, board: chess.Board) -> Analysis:
        n = board.legal_moves.count()
        # A fresh search per position: no hash carry-over, so results don't depend on order.
        infos = self.engine.analyse(board, chess.engine.Limit(depth=self.depth), multipv=n,
                                    game=object())
        values = {}
        for info in infos:
            if "pv" not in info or "score" not in info:
                continue
            move = info["pv"][0]
            values[board.san(move)] = score_value(info["score"].pov(board.turn), self.mate_bonus)
        missing = {board.san(m) for m in board.legal_moves} - set(values)
        if missing:
            raise RuntimeError(f"Stockfish did not score {sorted(missing)} in {board.fen()}")
        wdl = infos[0]["wdl"].pov(board.turn)
        return Analysis(values=values, win_prob=wdl.wins / (wdl.wins + wdl.draws + wdl.losses))

    def close(self):
        self.engine.quit()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
