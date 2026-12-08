"""The systemonemodels.ai chess arena's rules, as a local simulator (docs/RECON.md §f).

- Every move is SAMPLED from the model's probabilities by inverse CDF over the options in the
  order sent, with a uniform u derived from the published match seed (verified on real exports).
- Options are shuffled for every question, from the seed.
- <= 20 legal moves: one question "move". Above 20: round 1 asks move.0..move.{k-1} over k
  balanced, shuffled groups; round 2 asks "move" over the k sampled winners.
- One legal move: forced, the model is not asked.
- "You win this game" is asked on each model's 1st, 3rd, 5th... asked move, separately.
- Draws: threefold repetition and the 50-move rule are automatic, plus stalemate, insufficient
  material and the 200-ply cap ("move_limit").
- Ratings start at 1500; a 100-point gap = 64% expected score; provisional under 20 matches.

Players that answer questions (System One models, the random mover) go through the arena
protocol. Players that just pick a move (Stockfish, a human) are asked for a move directly.
"""
import math
import random
import time

import chess

from . import board_text as bt

MAX_PLIES = 200


class Resign(Exception):
    """Raised by a player (a human) who resigns."""


class RandomPlayer:
    """A uniform "model": equal probability on every option, so it is sampled like a model."""
    asks_questions = True

    def __init__(self, name: str = "random"):
        self.name = name

    def answer(self, state, questions):
        out = {}
        for qid, q in questions.items():
            labels = _labels(q)
            out[qid] = {l: 1.0 / len(labels) for l in labels}
        return out

    def win(self, state, question):
        return 0.5

    def close(self):
        pass


def _labels(question: dict) -> list[str]:
    c = question["criteria"]
    return list(c) if isinstance(c, dict) else [str(x) for x in c]


# ---------------------------------------------------------------- sampling

def sample_index(probs, u: float) -> int:
    """The first option, in the order sent, whose running total passes u (the arena's draw).
    If rounding leaves the total short of u, the last option with mass; all-zero -> uniform."""
    if sum(probs) <= 0:
        return min(int(u * len(probs)), len(probs) - 1)
    run = 0.0
    for i, p in enumerate(probs):
        run += p
        if run > u:
            return i
    return max(i for i, p in enumerate(probs) if p > 0)


def _rng(seed, ply, key, purpose) -> random.Random:
    return random.Random(f"{seed}|{ply}|{key}|{purpose}")


# ---------------------------------------------------------------- one decision

def decide_move(player, board: chess.Board, fmt: dict, seed, ply: int, policy: str = "sample"):
    """Ask `player` for a move the way the arena does. Returns (move, record); the record holds
    every question sent: option labels in sent order, the probabilities, u and the choice.
    policy="argmax" takes each question's top option instead of sampling (for top-1 metrics)."""
    opts = bt.option_labels(board)
    label_of = lambda o: bt.option_label(o, fmt)
    move_of = {label_of(o): m for o, m in zip(opts, board.legal_moves)}
    state = bt.state_text(board, fmt)
    mv = fmt["move"]
    rounds, t0 = [], time.perf_counter()

    def ask(qopts: dict, rnd: int):
        questions = {qid: bt.move_question(os_, fmt) for qid, os_ in qopts.items()}
        answers = player.answer(state, questions)
        recs = []
        for qid, os_ in qopts.items():
            labels = [label_of(o) for o in os_]
            got = answers.get(qid, {})
            p = [max(0.0, float(got.get(l, 0.0))) for l in labels]
            u = _rng(seed, ply, f"{rnd}:{qid}", "u").random()
            i = sample_index(p, u) if policy == "sample" else max(range(len(p)), key=p.__getitem__)
            recs.append({"id": qid, "keys": labels, "p": p, "u": u, "chosen": labels[i]})
        rounds.append(recs)
        return recs

    if len(opts) <= mv["max_options"]:
        order = list(opts)
        _rng(seed, ply, "move", "shuffle").shuffle(order)
        chosen = ask({mv["question_id"]: order}, 1)[0]["chosen"]
    else:
        groups = bt.split_into_groups(opts, mv["max_options"], _rng(seed, ply, "groups", "shuffle"))
        r1 = ask({f"{mv['group_question_prefix']}{i}": g for i, g in enumerate(groups)}, 1)
        by_label = {label_of(o): o for o in opts}
        winners = [by_label[r["chosen"]] for r in r1]
        _rng(seed, ply, "final", "shuffle").shuffle(winners)
        chosen = ask({mv["question_id"]: winners}, 2)[0]["chosen"]
    return move_of[chosen], {"rounds": rounds, "ms": round((time.perf_counter() - t0) * 1000, 1)}


# ---------------------------------------------------------------- games

def arena_outcome(board: chess.Board):
    """(result, termination) if the game is over under the arena's rules, else None.
    Repetition ends the game when the position occurs the third time (python-chess's
    claim_draw=True would end it one ply earlier, when a threefold is merely reachable)."""
    o = board.outcome(claim_draw=False)       # mate, stalemate, insufficient material, 75-move, fivefold
    if o is not None:
        return o.result(), o.termination.name.lower()
    if board.is_repetition(3):
        return "1/2-1/2", "threefold_repetition"
    if board.halfmove_clock >= 100:
        return "1/2-1/2", "fifty_moves"
    return None


def play_game(white, black, fmt: dict, seed, max_plies: int = MAX_PLIES,
              start_fen: str = chess.STARTING_FEN, on_move=None) -> dict:
    board = chess.Board(start_fen)
    players = {chess.WHITE: white, chess.BLACK: black}
    seats = {chess.WHITE: 0, chess.BLACK: 1}
    asked = {0: 0, 1: 0}
    moves, decisions = [], []
    result = termination = None
    while True:
        over = arena_outcome(board)
        if over:
            result, termination = over
            break
        if len(moves) >= max_plies:
            result, termination = "1/2-1/2", "move_limit"
            break
        p, seat, ply = players[board.turn], seats[board.turn], len(moves)
        legal = list(board.legal_moves)
        d = {"ply": ply, "seat": seat, "player": p.name}
        try:
            if len(legal) == 1:
                move, d["kind"] = legal[0], "forced"
            elif p.asks_questions:
                if asked[seat] % 2 == 0:
                    d["win"] = float(p.win(bt.state_text(board, fmt), bt.win_question(board, fmt)))
                asked[seat] += 1
                move, rec = decide_move(p, board, fmt, seed, ply)
                d.update(kind="model", **rec)
            else:
                t0 = time.perf_counter()
                move, d["kind"] = p.pick(board), "pick"
                d["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        except Resign:
            result = "0-1" if board.turn == chess.WHITE else "1-0"
            termination = "resignation"
            break
        if move not in board.legal_moves:
            raise ValueError(f"{p.name} returned an illegal move {move} in {board.fen()}")
        d["san"] = board.san(move)
        moves.append(d["san"])
        board.push(move)
        decisions.append(d)
        if on_move:
            on_move(board, d)
    return {"white": white.name, "black": black.name, "seed": seed, "start_fen": start_fen,
            "result": result, "termination": termination, "plies": len(moves), "moves": moves,
            "decisions": decisions}


def play_pair(a, b, fmt: dict, seed, **kw) -> list[dict]:
    """Two back-to-back matches with sides swapped (the arena's legs 1 and 2)."""
    return [play_game(a, b, fmt, f"{seed}-1", **kw), play_game(b, a, fmt, f"{seed}-2", **kw)]


def score_for(game: dict, name: str) -> float:
    r = game["result"]
    if r == "1/2-1/2":
        return 0.5
    won_white = r == "1-0"
    return 1.0 if (game["white"] == name) == won_white else 0.0


def win_brier(games: list[dict], name: str) -> float | None:
    """Brier score of a player's "you win this game" answers against whether it actually won."""
    errs = []
    for g in games:
        outcome = 1.0 if score_for(g, name) == 1.0 else 0.0
        errs += [(d["win"] - outcome) ** 2 for d in g["decisions"]
                 if d.get("player") == name and d.get("win") is not None]
    return sum(errs) / len(errs) if errs else None


# ---------------------------------------------------------------- ratings

_C = math.log(10) / 400


def expected_score(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400))


def fit_ratings(games: list[tuple[str, str, float]], start: float = 1500.0, prior_draws: float = 2.0,
                provisional_under: int = 20, iters: int = 200) -> dict:
    """Batch Elo (Bradley-Terry with Elo's logistic) over all games, recomputed from scratch.

    Every player starts at 1500 and carries `prior_draws` virtual draws against a fixed 1500
    player, which keeps all-win records finite. The arena's exact fit is UNKNOWN (RECON §f);
    this matches its stated scale (100 points = 64%). lo/hi = +-1.96 standard errors.
    """
    names = sorted({x for a, b, _ in games for x in (a, b)})
    r = {n: start for n in names}

    def grad_hess(n):
        e0 = expected_score(r[n], start)
        g = prior_draws * (0.5 - e0) * _C
        h = prior_draws * e0 * (1 - e0) * _C * _C
        played = 0
        for a, b, s in games:
            if n in (a, b):
                opp, sc = (b, s) if n == a else (a, 1 - s)
                e = expected_score(r[n], r[opp])
                g += (sc - e) * _C
                h += e * (1 - e) * _C * _C
                played += 1
        return g, h, played

    for _ in range(iters):
        delta = 0.0
        for n in names:
            g, h, _ = grad_hess(n)
            step = max(-200.0, min(200.0, g / h))
            r[n] += step
            delta = max(delta, abs(step))
        if delta < 1e-3:
            break
    out = {}
    for n in names:
        _, h, played = grad_hess(n)
        se = 1 / math.sqrt(h)
        out[n] = {"rating": round(r[n], 1), "lo": round(r[n] - 1.96 * se, 1),
                  "hi": round(r[n] + 1.96 * se, 1), "matches": played,
                  "provisional": played < provisional_under}
    return out
