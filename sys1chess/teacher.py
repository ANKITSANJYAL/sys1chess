"""Stockfish teacher: scores ALL legal moves (MultiPV = number of legal moves) with the game's
move history, turns them into sharp soft labels, and reads P(win) for the side to move."""
import math
from dataclasses import dataclass, field

import chess
import chess.engine

# Lichess's centipawn -> win-probability logistic.
_CP_SLOPE = 0.00368208
MATE_CP = 10000                   # mate in n is reported as MATE_CP - n centipawns


@dataclass
class Analysis:
    values: dict[str, float]      # SAN -> value for the side to move (win prob + tiebreak; mates outside)
    win_prob: float               # Stockfish WDL: P(win) for the side to move
    cp: dict[str, int] = field(default_factory=dict)   # SAN -> centipawns for the mover (mates = ±MATE_CP)


def win_prob_from_cp(cp: float) -> float:
    return 1.0 / (1.0 + math.exp(-_CP_SLOPE * cp))


def score_value(score: chess.engine.Score, mate_bonus: float, tiebreak_weight: float = 0.0) -> float:
    """Value of a move for the mover, without the decided-position tiebreak. Mates sit beyond
    anything a non-mate can reach (1 + tiebreak_weight), faster mates higher, slower losses higher."""
    mate = score.mate()
    if mate is not None:
        if mate > 0:
            return 1.0 + tiebreak_weight + mate_bonus / mate
        return -tiebreak_weight - mate_bonus / max(1, -mate)
    return win_prob_from_cp(score.score())


def _plain_win_prob(score: chess.engine.Score) -> float:
    mate = score.mate()
    if mate is not None:
        return 1.0 if mate > 0 else 0.0
    return win_prob_from_cp(score.score())


def move_values(scores: dict[str, chess.engine.Score], mate_bonus: float, tiebreak_weight: float,
                tiebreak_scale: float, tiebreak_power: float) -> dict[str, float]:
    """v = winprob(cp) + w * gate * tanh(cp / scale), with gate = |2 * winprob(best) - 1| ** power.

    Win probability saturates once a game is decided, so every move that keeps a won (or lost)
    position looks equal and the labels stop teaching conversion (or resistance). The gate is
    ~0 in balanced positions, leaving their labels unchanged, and ~1 in decided ones, where the
    tanh term ranks a bigger advantage (or a stouter defence) higher. A draw stays at exactly 0.5.
    """
    best = max(_plain_win_prob(s) for s in scores.values())
    gate = abs(2 * best - 1) ** tiebreak_power
    out = {}
    for k, s in scores.items():
        if s.mate() is not None:
            out[k] = score_value(s, mate_bonus, tiebreak_weight)
        else:
            cp = s.score()
            out[k] = win_prob_from_cp(cp) + tiebreak_weight * gate * math.tanh(cp / tiebreak_scale)
    return out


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

    def __init__(self, path: str, depth: int = 10, hash_mb: int = 32, mate_bonus: float = 0.1,
                 tiebreak_weight: float = 0.2, tiebreak_scale: float = 1000, tiebreak_power: float = 4):
        self.depth = depth
        self.value_kw = dict(mate_bonus=mate_bonus, tiebreak_weight=tiebreak_weight,
                             tiebreak_scale=tiebreak_scale, tiebreak_power=tiebreak_power)
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        self.engine.configure({"Threads": 1, "Hash": hash_mb, "UCI_ShowWDL": True})

    def analyse(self, board: chess.Board) -> Analysis:
        n = board.legal_moves.count()
        # A fresh search per position: no hash carry-over, so results don't depend on order.
        infos = self.engine.analyse(board, chess.engine.Limit(depth=self.depth), multipv=n,
                                    game=object())
        scores = {}
        for info in infos:
            if "pv" not in info or "score" not in info:
                continue
            scores[board.san(info["pv"][0])] = info["score"].pov(board.turn)
        missing = {board.san(m) for m in board.legal_moves} - set(scores)
        if missing:
            raise RuntimeError(f"Stockfish did not score {sorted(missing)} in {board.fen()}")
        wdl = infos[0]["wdl"].pov(board.turn)
        return Analysis(values=move_values(scores, **self.value_kw),
                        win_prob=wdl.wins / (wdl.wins + wdl.draws + wdl.losses),
                        cp={k: s.score(mate_score=MATE_CP) for k, s in scores.items()})

    def close(self):
        self.engine.quit()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
