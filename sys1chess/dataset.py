"""Build the training set: positions -> Stockfish soft labels -> laya-train rows.

Rows use the upstream laya-train schema (docs/RECON.md §a): {state, questions, gold}, each row
carrying its own questions because the legal moves change every turn. Extra keys (id, game_id,
split, meta) are ignored by laya-train. One file per split: train.jsonl, val.jsonl, test.jsonl.

    uv run python -m sys1chess.dataset --positions 20000 --out data/v1
"""
import argparse
import collections
import hashlib
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path
from typing import Callable

from . import board_text as bt
from .config import FORMAT_PATH, load_dataset_config, load_format
from .positions import (Position, game_phase, lichess_candidates, selfplay_candidates,
                        stream_lichess)
from .teacher import Analysis, Teacher, restrict, soft_labels

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------- splits + dedup + selection

def assign_split(game_id: str, dcfg: dict) -> str:
    """Deterministic, per game: every position of a game lands in the same split."""
    h = hashlib.sha256(f"{dcfg['seed']}:{game_id}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2 ** 64
    sp = dcfg["splits"]
    if u < sp["train"]:
        return "train"
    if u < sp["train"] + sp["val"]:
        return "val"
    return "test"


def cap_duplicates(positions: list[Position], max_per_position: int,
                   exclusive_splits: bool = True) -> list[Position]:
    """Keep at most max_per_position copies of any position; with exclusive_splits, all kept
    copies come from one split (train first, then val, then test), so no position leaks across
    splits. Input order is preserved."""
    by_key: dict[str, list[int]] = collections.defaultdict(list)
    for i, p in enumerate(positions):
        key = p.meta.get("position_key") or bt.position_key(p.board())
        p.meta["position_key"] = key
        by_key[key].append(i)
    keep = set()
    for idxs in by_key.values():
        if exclusive_splits:
            present = {positions[i].split for i in idxs}
            split = next(s for s in SPLITS if s in present)
            idxs = [i for i in idxs if positions[i].split == split]
        keep.update(idxs[:max_per_position])
    return [p for i, p in enumerate(positions) if i in keep]


def select_by_phase(cands: list[Position], n: int, dcfg: dict, rng: random.Random) -> list[Position]:
    """n positions matching the phase targets as closely as the candidates allow; any shortfall
    in one phase is filled from the others."""
    ph = dcfg["phases"]
    buckets: dict[str, list[Position]] = collections.defaultdict(list)
    for p in cands:
        if "phase" not in p.meta:
            p.meta["phase"] = game_phase(p.board(), ph)
        buckets[p.meta["phase"]].append(p)
    for b in buckets.values():
        rng.shuffle(b)
    chosen = []
    for phase in ("opening", "middlegame", "endgame"):
        want = round(n * ph[phase])
        chosen += buckets[phase][:want]
        buckets[phase] = buckets[phase][want:]
    rest = [p for b in buckets.values() for p in b]
    rng.shuffle(rest)
    chosen += rest[:max(0, n - len(chosen))]
    chosen = chosen[:n]
    rng.shuffle(chosen)
    return chosen


# ---------------------------------------------------------------- rows

def soft_labels_for(board, analysis: Analysis, fmt: dict, dcfg: dict) -> dict[str, float]:
    """Teacher distribution over ALL legal moves, keyed by the option label the questions use."""
    by_san = soft_labels(analysis.values, dcfg["teacher"]["label_temperature"])
    return {bt.option_label(o, fmt): by_san[o[0]] for o in bt.option_labels(board)}


def _rounded(probs: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 8) for k, v in probs.items()}


def _pick(rng: random.Random, main: str, variants: list[str], rate: float) -> str:
    return rng.choice(variants) if variants and rng.random() < rate else main


def make_rows(pos: Position, analysis: Analysis, fmt: dict, dcfg: dict, rng: random.Random,
              pos_id: str) -> list[dict]:
    """Rows for one position; the main row comes first.

    <= max_options legal moves: a "full" row over every legal move, plus (at subset_rate) a
    "subset" row over a random 2..n-1 of them.
    >  max_options: the arena's two rounds -- one "group" row (a random group of the arena's
    balanced split) and a "final" row over one winner per group, each winner drawn from the
    teacher's distribution inside its group (the arena samples round-1 winners too).
    Option order is shuffled on every row; gold is the teacher restricted to the row's options.
    """
    board = pos.board()
    rows_cfg, mv, wn = dcfg["rows"], fmt["move"], fmt["win"]
    vrate = rows_cfg["instruction_variant_rate"]
    opts = bt.option_labels(board)
    full = soft_labels_for(board, analysis, fmt, dcfg)
    state = bt.state_text(board, fmt)
    label = lambda o: bt.option_label(o, fmt)
    p_win = analysis.win_prob
    win_gold = ({"false": round(1 - p_win, 6), "true": round(p_win, 6)} if rows_cfg["win_label"] == "soft"
                else {"false": float(p_win < 0.5), "true": float(p_win >= 0.5)})
    best = max(full, key=full.get)
    base_meta = {**pos.meta, "source": pos.source, "fen": board.fen(), "ply": pos.ply,
                 "n_legal": len(opts), "pos_id": pos_id, "win_prob": round(p_win, 6), "best": best,
                 "position_key": bt.position_key(board),
                 # For the bench: the exact position (history included) and every move's centipawns.
                 "start_fen": pos.start_fen, "history": list(pos.history), "cp": dict(analysis.cp)}
    rows = []

    def add(kind: str, options: list, with_win: bool, arena_qid: str):
        options = list(options)
        rng.shuffle(options)
        qs = {mv["question_id"]: bt.move_question(options, fmt, _pick(rng, mv["instructions"],
                                                                     mv["instruction_variants"], vrate))}
        gold = {mv["question_id"]: {"probabilities": _rounded(restrict(full, [label(o) for o in options]))}}
        if with_win:
            qs[wn["question_id"]] = bt.win_question(board, fmt, _pick(rng, wn["instructions"],
                                                                      wn["instruction_variants"], vrate))
            gold[wn["question_id"]] = {"probabilities": win_gold}
        rows.append({"id": f"{pos_id}:{kind}", "game_id": pos.game_id, "split": pos.split,
                     "state": state, "questions": qs, "gold": gold,
                     "meta": {**base_meta, "kind": kind, "arena_qid": arena_qid}})

    with_win = rng.random() < rows_cfg["win_rate"]
    n, cap = len(opts), mv["max_options"]
    if n <= cap:
        add("full", opts, with_win, mv["question_id"])
        if n > 2 and rng.random() < rows_cfg["subset_rate"]:
            add("subset", rng.sample(opts, rng.randint(2, n - 1)), False, mv["question_id"])
    else:
        groups = bt.split_into_groups(opts, cap, rng)
        gi = rng.randrange(len(groups))
        add("group", groups[gi], with_win, f"{mv['group_question_prefix']}{gi}")
        winners = []
        for g in groups:
            p = restrict(full, [label(o) for o in g])
            winners.append(rng.choices(g, weights=[p[label(o)] for o in g])[0])
        add("final", winners, False, mv["question_id"])
    return rows


# ---------------------------------------------------------------- labelling (parallel)

_TEACHER = None


def _init_teacher(tcfg: dict):
    global _TEACHER
    _TEACHER = Teacher(tcfg["stockfish"], tcfg["depth"], tcfg["hash_mb"], tcfg["mate_bonus"],
                       tcfg["tiebreak_weight"], tcfg["tiebreak_scale"], tcfg["tiebreak_power"])


def _analyse_job(args) -> Analysis:
    start_fen, history = args
    return _TEACHER.analyse(Position("", "", start_fen, history).board())


def label_positions(positions: list[Position], dcfg: dict, workers: int,
                    analyse: Callable | None = None) -> list[Analysis]:
    t0, n = time.time(), len(positions)
    if analyse is not None:
        return [analyse(p.board()) for p in positions]
    tcfg = dcfg["teacher"]
    jobs = [(p.start_fen, p.history) for p in positions]
    out = []
    if workers <= 1:
        _init_teacher(tcfg)
        try:
            it = map(_analyse_job, jobs)
            for i, a in enumerate(it, 1):
                out.append(a)
        finally:
            _TEACHER.close()
        return out
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers, initializer=_init_teacher, initargs=(tcfg,)) as pool:
        for i, a in enumerate(pool.imap(_analyse_job, jobs, chunksize=4), 1):
            out.append(a)
            if i % 500 == 0 or i == n:
                print(f"  labelled {i}/{n} ({time.time() - t0:.0f}s)", file=sys.stderr)
    return out


# ---------------------------------------------------------------- build

def _entropy(p: dict[str, float]) -> float:
    return -sum(v * math.log(v) for v in p.values() if v > 0)


def build_dataset(candidates: list[Position], n_positions: int, dcfg: dict, fmt: dict, out_dir: Path,
                  analyse: Callable | None = None, workers: int = 1,
                  source_shares: dict[str, float] | None = None, extra_meta: dict | None = None) -> dict:
    """Split by game -> cap duplicates -> select by source share and phase -> label -> rows -> JSONL."""
    t0 = time.time()
    rng = random.Random(dcfg["seed"])
    for p in candidates:
        p.split = assign_split(p.game_id, dcfg)
    dd = dcfg["dedup"]
    capped = cap_duplicates(candidates, dd["max_per_position"], dd["exclusive_splits"])

    by_source: dict[str, list[Position]] = collections.defaultdict(list)
    for p in capped:
        by_source[p.source].append(p)
    shares = source_shares or {s: len(v) / len(capped) for s, v in by_source.items()}
    selected = []
    for i, (src, share) in enumerate(sorted(shares.items())):
        want = n_positions - len(selected) if i == len(shares) - 1 else round(n_positions * share)
        selected += select_by_phase(by_source.get(src, []), want, dcfg, rng)
    if len(selected) < n_positions:
        print(f"warning: only {len(selected)} positions available for {n_positions} requested",
              file=sys.stderr)

    analyses = label_positions(selected, dcfg, workers, analyse)

    rows_by_split: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for i, (p, a) in enumerate(zip(selected, analyses)):
        prng = random.Random(f"{dcfg['seed']}:{i}")
        rows_by_split[p.split] += make_rows(p, a, fmt, dcfg, prng, pos_id=f"p{i:06d}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in rows_by_split.items():
        rng.shuffle(rows)
        with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")

    all_rows = [r for rows in rows_by_split.values() for r in rows]
    move_q = fmt["move"]["question_id"]
    main_rows = [r for r in all_rows if r["meta"]["kind"] in ("full", "group")]
    meta = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
        "schema": "laya-train {state, questions, gold} (docs/RECON.md §a)",
        "format_file": FORMAT_PATH.name,
        "format_sha256": hashlib.sha256(FORMAT_PATH.read_bytes()).hexdigest(),
        "counts": {
            "candidates": len(candidates), "after_dedup": len(capped),
            "positions": dict(collections.Counter(p.split for p in selected)),
            "rows": {s: len(r) for s, r in rows_by_split.items()},
            "row_kinds": dict(collections.Counter(r["meta"]["kind"] for r in all_rows)),
            "win_questions": sum(fmt["win"]["question_id"] in r["questions"] for r in all_rows),
            "sources": dict(collections.Counter(p.source for p in selected)),
        },
        "phases": dict(collections.Counter(p.meta["phase"] for p in selected)),
        "option_counts": dict(sorted(collections.Counter(
            len(r["questions"][move_q]["criteria"]) for r in all_rows).items())),
        "label_stats": {
            "mean_best_prob_main_rows": round(sum(max(r["gold"][move_q]["probabilities"].values())
                                                  for r in main_rows) / max(1, len(main_rows)), 4),
            "mean_entropy_main_rows": round(sum(_entropy(r["gold"][move_q]["probabilities"])
                                                for r in main_rows) / max(1, len(main_rows)), 4),
            "mean_win_prob": round(sum(a.win_prob for a in analyses) / max(1, len(analyses)), 4),
        },
        "config": dcfg,
        **(extra_meta or {}),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


# ---------------------------------------------------------------- CLI

def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sys1chess.dataset", description=__doc__.split("\n")[0])
    ap.add_argument("--positions", type=int, default=None, help="positions to keep (default: dataset.toml)")
    ap.add_argument("--out", type=Path, default=Path("data/v1"))
    ap.add_argument("--workers", type=int, default=None, help="Stockfish processes (default: cpu-2)")
    ap.add_argument("--temperature", type=float, default=None, help="override teacher.label_temperature")
    ap.add_argument("--lichess-month", default=None)
    ap.add_argument("--cache", type=Path, default=Path("data/lichess"))
    ap.add_argument("--config", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv=None):
    # SIGTERM -> SystemExit, so `with Pool(...)` terminates its workers (and their Stockfish
    # processes) instead of leaving them orphaned.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    args = parse_args(argv)
    dcfg = load_dataset_config(args.config)
    fmt = load_format()
    if args.positions:
        dcfg["positions"] = args.positions
    if args.temperature:
        dcfg["teacher"]["label_temperature"] = args.temperature
    if args.lichess_month:
        dcfg["sources"]["lichess_month"] = args.lichess_month
    workers = args.workers or dcfg["teacher"]["workers"] or max(1, (os.cpu_count() or 4) - 2)
    src, n = dcfg["sources"], dcfg["positions"]
    rng = random.Random(dcfg["seed"])
    t0 = time.time()

    n_lich = round(n * src["lichess_fraction"])
    lich_games = math.ceil(n_lich * src["oversample"] / src["positions_per_game"])
    read_games = math.ceil(lich_games * src["band_slack"])
    print(f"[1/4] streaming {read_games} Lichess games ({src['lichess_month']})...", file=sys.stderr)
    pgn = stream_lichess(src["lichess_month"], read_games, args.cache, src["lichess_url"])
    lich = lichess_candidates(pgn, lich_games, dcfg, rng)
    print(f"      {pgn.name}: {len(lich)} candidate positions ({time.time() - t0:.0f}s)", file=sys.stderr)

    n_self = n - n_lich
    self_games = math.ceil(n_self * src["oversample"] / src["selfplay_positions_per_game"])
    print(f"[2/4] self-play: {self_games} games on {workers} workers...", file=sys.stderr)
    selfc = selfplay_candidates(self_games, dcfg, dcfg["seed"], workers)
    print(f"      {len(selfc)} candidate positions ({time.time() - t0:.0f}s)", file=sys.stderr)

    print(f"[3/4] dedup, select {n}, label with Stockfish depth {dcfg['teacher']['depth']}...",
          file=sys.stderr)
    shares = {"lichess": src["lichess_fraction"], "selfplay": 1 - src["lichess_fraction"]}
    meta = build_dataset(lich + selfc, n, dcfg, fmt, args.out, workers=workers, source_shares=shares,
                         extra_meta={"lichess_file": pgn.name, "workers": workers})
    print(f"[4/4] wrote {args.out}/{{train,val,test}}.jsonl + meta.json in {time.time() - t0:.0f}s",
          file=sys.stderr)
    print(json.dumps({k: meta[k] for k in ("counts", "phases", "label_stats")}, indent=2))


if __name__ == "__main__":
    main()
