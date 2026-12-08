"""Honest benchmark of a player, through the arena protocol.

Decisions on the held-out test split (one row per position; exact position from start_fen +
history; Stockfish centipawns for every legal move, stored by the dataset build):
  top1_agreement      argmax through both arena rounds == Stockfish's best move
  sampled_agreement   the arena's SAMPLED move == Stockfish's best move
  acpl_argmax/sampled average centipawn loss of that move (capped at 1000 per move)
  blunder_rate        share of sampled moves losing >= 300 cp
  ece                 top-label calibration error over every move question asked
  first_option_bias   mean p(first option sent) - 1/k, in points (the arena reports this)
Games: W/D/L vs each opponent under the arena rules, two legs per seed, Wilson 95% CI on the
score, the win question's Brier score, and batch Elo over all games played.

    uv run python -m sys1chess.bench --player laya:data/models/laya-typed-decisions \
        --name laya-td-base --out runs/baseline
    uv run python -m sys1chess.bench --report          # rebuild docs/RESULTS.md from runs/*/
"""
import argparse
import collections
import json
import math
import random
import signal
import statistics
import sys
import time
from pathlib import Path

from . import arena_sim as ar
from . import board_text as bt
from .config import load_format
from .players import make_player
from .positions import Position

CP_CAP = 1000
BLUNDER_CP = 300


# ---------------------------------------------------------------- inputs + small stats

def load_test_positions(path, limit: int | None = None, seed: int = 0) -> list[dict]:
    seen = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            m = json.loads(line)["meta"]
            if m["pos_id"] in seen:
                continue
            board = Position("", "", m["start_fen"], m["history"]).board()
            seen[m["pos_id"]] = {"pos_id": m["pos_id"], "board": board, "cp": m["cp"],
                                 "phase": m.get("phase"), "source": m.get("source")}
    positions = [seen[k] for k in sorted(seen)]
    if limit and limit < len(positions):
        positions = random.Random(seed).sample(positions, limit)
    return positions


def cp_loss(cp: dict, san: str, cap: int = CP_CAP) -> int:
    return min(cap, max(cp.values()) - cp[san])


def ece(confidences, corrects, bins: int = 15) -> float:
    n = len(confidences)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidences) if (lo < c <= hi) or (b == 0 and c == 0)]
        if idx:
            acc = sum(corrects[i] for i in idx) / len(idx)
            conf = sum(confidences[i] for i in idx) / len(idx)
            total += len(idx) / n * abs(acc - conf)
    return total


def wilson(score: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = score / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


class _Memo:
    """Same questions within one position (argmax and sampled passes share round 1) are asked once."""

    def __init__(self, player):
        self.player, self.cache = player, {}
        self.name, self.asks_questions = player.name, player.asks_questions

    def answer(self, state, questions):
        key = json.dumps([state, questions], sort_keys=False)
        if key not in self.cache:
            self.cache[key] = self.player.answer(state, questions)
        return self.cache[key]

    def win(self, state, question):
        return self.player.win(state, question)


# ---------------------------------------------------------------- decisions

def decision_metrics(player, positions: list[dict], fmt: dict, seed, on_position=None,
                     progress: bool = False) -> dict:
    top1 = smp = 0
    loss_a, loss_s, blunders, ms = [], [], 0, []
    confs, corrects, first_bias = [], [], []
    t0 = time.time()
    for i, pos in enumerate(positions):
        if on_position:
            on_position(pos)
        board, cp = pos["board"], pos["cp"]
        san_of = {bt.option_label(o, fmt): o[0] for o in bt.option_labels(board)}
        best = max(cp.values())
        memo = _Memo(player)
        m_a, rec_a = ar.decide_move(memo, board, fmt, seed=f"{seed}-{i}", ply=board.ply(), policy="argmax")
        m_s, _ = ar.decide_move(memo, board, fmt, seed=f"{seed}-{i}", ply=board.ply(), policy="sample")
        sa, ss = board.san(m_a), board.san(m_s)
        top1 += cp[sa] == best
        smp += cp[ss] == best
        loss_a.append(cp_loss(cp, sa))
        loss_s.append(cp_loss(cp, ss))
        blunders += cp_loss(cp, ss) >= BLUNDER_CP
        ms.append(rec_a["ms"])
        for rnd in rec_a["rounds"]:
            for q in rnd:
                total = sum(q["p"]) or 1.0
                p = [x / total for x in q["p"]]
                k = max(range(len(p)), key=p.__getitem__)
                q_best = max(cp[san_of[l]] for l in q["keys"])
                confs.append(p[k])
                corrects.append(int(cp[san_of[q["keys"][k]]] == q_best))
                first_bias.append(p[0] - 1 / len(p))
        if progress and (i + 1) % 100 == 0:
            print(f"  decisions {i + 1}/{len(positions)} ({time.time() - t0:.0f}s)", file=sys.stderr)
    n = len(positions)
    return {"positions": n, "top1_agreement": top1 / n, "sampled_agreement": smp / n,
            "acpl_argmax": sum(loss_a) / n, "acpl_sampled": sum(loss_s) / n,
            "blunder_rate_sampled": blunders / n, "ece": ece(confs, corrects),
            "questions": len(confs), "first_option_bias_pts": 100 * statistics.fmean(first_bias),
            "median_ms": statistics.median(ms)}


# ---------------------------------------------------------------- games

def _compact(g: dict) -> dict:
    return {k: g[k] for k in ("white", "black", "seed", "result", "termination", "plies", "moves")}


def game_metrics(model, opponent, n_games: int, fmt: dict, seed, max_plies: int = ar.MAX_PLIES,
                 progress: bool = False) -> dict:
    games = []
    for i in range(max(1, n_games // 2)):
        games += ar.play_pair(model, opponent, fmt, seed=f"{seed}-{opponent.name}-{i}", max_plies=max_plies)
        if progress:
            print(f"  vs {opponent.name}: {len(games)}/{n_games} games", file=sys.stderr)
    scores = [ar.score_for(g, model.name) for g in games]
    n = len(games)
    lo, hi = wilson(sum(scores), n)
    return {"games": n, "wins": scores.count(1.0), "draws": scores.count(0.5), "losses": scores.count(0.0),
            "score": sum(scores) / n, "score_lo": lo, "score_hi": hi,
            "win_brier": ar.win_brier(games, model.name),
            "avg_plies": statistics.fmean(g["plies"] for g in games),
            "terminations": dict(collections.Counter(g["termination"] for g in games)),
            "colours": {"white": sum(g["white"] == model.name for g in games),
                        "black": sum(g["black"] == model.name for g in games)},
            "records": [_compact(g) for g in games]}


# ---------------------------------------------------------------- report

def _f(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def _bench_results(run_dir: Path) -> list[dict]:
    """The bench result files in a run folder (they have "games"); skips training.json and the like."""
    out = []
    for p in sorted(Path(run_dir).glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except (ValueError, OSError):
            continue
        if isinstance(r, dict) and "games" in r and "name" in r:
            out.append(r)
    return out


def results_markdown(run_dir: Path) -> str:
    runs = _bench_results(run_dir)
    lines = [f"### `{Path(run_dir).name}`", "",
             "| Player | Positions | Top-1 (argmax) | Top-1 (sampled) | ACPL argmax | ACPL sampled | "
             "Blunders (sampled) | ECE | First-option bias (pts) | Median ms |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        d = r.get("decisions")
        if d:
            lines.append(f"| {r['name']} | {d['positions']} | {_f(d['top1_agreement'])} | "
                         f"{_f(d['sampled_agreement'])} | {d['acpl_argmax']:.0f} | {d['acpl_sampled']:.0f} | "
                         f"{_f(d['blunder_rate_sampled'])} | {_f(d['ece'])} | "
                         f"{d['first_option_bias_pts']:+.1f} | {d['median_ms']:.0f} |")
    lines += ["", "| Player | Opponent | Games | W-D-L | Score [95% CI] | Win Brier |", "|---|---|---|---|---|---|"]
    records = []
    for r in runs:
        for opp, g in r.get("games", {}).items():
            lines.append(f"| {r['name']} | {opp} | {g['games']} | {g['wins']}-{g['draws']}-{g['losses']} | "
                         f"{g['score']:.3f} [{g['score_lo']:.3f}, {g['score_hi']:.3f}] | {_f(g.get('win_brier'))} |")
            records += g.get("records", [])
    if records:
        ratings = ar.fit_ratings([(g["white"], g["black"], ar.score_for(g, g["white"])) for g in records])
    else:
        ratings = {k: v for r in runs for k, v in r.get("ratings", {}).items()}
    lines += ["", "Batch Elo over every game in this folder (1500 start; not the arena's ratings):", "",
              "| Player | Rating [95% CI] | Matches | Provisional |", "|---|---|---|---|"]
    for name, v in sorted(ratings.items(), key=lambda kv: -kv[1]["rating"]):
        lines.append(f"| {name} | {v['rating']:.0f} [{v['lo']:.0f}, {v['hi']:.0f}] | {v['matches']} | "
                     f"{'yes' if v['provisional'] else 'no'} |")
    return "\n".join(lines) + "\n"


RESULTS_HEADER = """# sys1chess results

Generated by `uv run python -m sys1chess.bench --report` from `runs/*/*.json`. Do not edit by hand.

How to read it:
- **Decisions** come from the held-out test split of `data/v1`, which is split by game and
  never trained on. The arena protocol is used throughout: options are shuffled, and positions
  with more than 20 legal moves go through two rounds. "Top-1 (argmax)" takes the model's top
  option in each round. "Sampled" is what the arena would actually play.
- **ACPL** is average centipawn loss against Stockfish 19 at depth 10, capped at 1000 per move.
  **Blunders** are sampled moves losing 300 cp or more. **ECE** is the top-label calibration error
  over every move question.
- **Games** follow the arena rules: sampled moves, a 200-ply cap, automatic threefold and
  fifty-move draws, and two legs per seed with sides swapped. The Stockfish opponents use
  "Skill Level" N at 50k nodes and are asked for a move directly. Win Brier scores the
  model's own "you win this game" answers against the game results.
- Every placeholder in `sys1chess/chess_v1.toml` (state text, question wording) applies to these
  numbers.

"""


def write_results(runs_root: Path, out: Path):
    sections = [results_markdown(d) for d in sorted(Path(runs_root).iterdir())
                if d.is_dir() and _bench_results(d)]
    out.write_text(RESULTS_HEADER + "\n".join(sections))


# ---------------------------------------------------------------- CLI

def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sys1chess.bench")
    ap.add_argument("--player", help="random | stockfish:<n> | laya:<checkpoint dir>")
    ap.add_argument("--name", help="name in the report (default: from the player)")
    ap.add_argument("--test", type=Path, default=Path("data/v1/test.jsonl"))
    ap.add_argument("--positions", type=int, default=1000, help="test positions (0 = skip decisions)")
    ap.add_argument("--games", type=int, default=20, help="games per opponent (even)")
    ap.add_argument("--opponents", default="stockfish:0,stockfish:3,stockfish:6,random")
    ap.add_argument("--max-plies", type=int, default=ar.MAX_PLIES)
    ap.add_argument("--seed", default="bench-v1")
    ap.add_argument("--out", type=Path, default=Path("runs/baseline"))
    ap.add_argument("--report", action="store_true", help="only rebuild docs/RESULTS.md")
    ap.add_argument("--results", type=Path, default=Path("docs/RESULTS.md"))
    return ap.parse_args(argv)


def main(argv=None):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    args = parse_args(argv)
    if args.report:
        write_results(Path("runs"), args.results)
        print(f"wrote {args.results}")
        return
    fmt = load_format()
    player = make_player(args.player, name=args.name)
    result = {"name": player.name, "model": args.player, "seed": args.seed,
              "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "games": {}}
    t0 = time.time()
    if args.positions:
        positions = load_test_positions(args.test, args.positions)
        print(f"[decisions] {player.name} on {len(positions)} test positions", file=sys.stderr)
        result["decisions"] = decision_metrics(player, positions, fmt, args.seed, progress=True)
        result["test_file"] = str(args.test)
    all_games = []
    for spec in [s for s in args.opponents.split(",") if s]:
        opp = make_player(spec)
        try:
            print(f"[games] {player.name} vs {opp.name}: {args.games} games", file=sys.stderr)
            g = game_metrics(player, opp, args.games, fmt, args.seed, args.max_plies, progress=True)
        finally:
            opp.close()
        result["games"][opp.name] = g
        all_games += g["records"]
    result["ratings"] = ar.fit_ratings([(g["white"], g["black"], ar.score_for(g, g["white"])) for g in all_games])
    result["seconds"] = round(time.time() - t0)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{player.name}.json").write_text(json.dumps(result, indent=1))
    write_results(Path("runs"), args.results)
    summary = {k: v for k, v in result.get("decisions", {}).items()}
    summary.update({o: f"{g['wins']}-{g['draws']}-{g['losses']}" for o, g in result["games"].items()})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
