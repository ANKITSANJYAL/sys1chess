"""Where positions come from: Lichess human games (streamed, never fully downloaded) and
Stockfish self-play at mixed skill with random moves mixed in (messy boards).

A Position is a game prefix (start FEN + UCI history), so the board it rebuilds carries the
move stack: repetition labels and the teacher both need it.
"""
import io
import os
import random
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import chess
import chess.engine
import chess.pgn
import zstandard

USER_AGENT = "sys1chess-dataset/0.1"
PHASES = ("opening", "middlegame", "endgame")
_NPM = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


@dataclass
class Position:
    game_id: str
    source: str
    start_fen: str
    history: list[str]                      # UCI moves from start_fen to this position
    meta: dict = field(default_factory=dict)
    split: str | None = None

    @property
    def ply(self) -> int:
        return len(self.history)

    def board(self) -> chess.Board:
        b = chess.Board(self.start_fen)
        for uci in self.history:
            b.push_uci(uci)
        return b


# ---------------------------------------------------------------- phases + sampling

def non_pawn_material(board: chess.Board) -> int:
    return sum(v * len(board.pieces(pt, c)) for pt, v in _NPM.items() for c in chess.COLORS)


def game_phase(board: chess.Board, ph: dict) -> str:
    npm = non_pawn_material(board)
    if npm <= ph["endgame_max_material"]:
        return "endgame"
    if board.ply() < ph["opening_max_ply"] and npm >= ph["opening_min_material"]:
        return "opening"
    return "middlegame"


def askable(board: chess.Board) -> bool:
    """The arena asks the model only in live positions with a real choice (1 legal move = forced)."""
    return not board.is_game_over(claim_draw=True) and board.legal_moves.count() >= 2


def sample_game_positions(game_id: str, source: str, start_fen: str, moves: list[str], k: int,
                          ph: dict, rng: random.Random, meta: dict | None = None) -> list[Position]:
    """Up to k distinct positions from one game, spread over phases by the target weights."""
    board = chess.Board(start_fen)
    by_phase: dict[str, list[int]] = {p: [] for p in PHASES}
    for ply in range(len(moves) + 1):
        if askable(board):
            by_phase[game_phase(board, ph)].append(ply)
        if ply < len(moves):
            board.push_uci(moves[ply])
    out = []
    for _ in range(k):
        live = [p for p in PHASES if by_phase[p]]
        if not live:
            break
        phase = rng.choices(live, weights=[ph[p] for p in live])[0]
        ply = by_phase[phase].pop(rng.randrange(len(by_phase[phase])))
        out.append(Position(game_id, source, start_fen, moves[:ply],
                            meta={**(meta or {}), "phase": phase}))
    return out


# ---------------------------------------------------------------- lichess

def _previous_month(month: str) -> str:
    y, m = map(int, month.split("-"))
    y, m = (y - 1, 12) if m == 1 else (y, m - 1)
    return f"{y:04d}-{m:02d}"


def stream_lichess(month: str, max_games: int, cache_dir: Path, url_template: str,
                   opener: Callable | None = None, fallback_months: int = 3) -> Path:
    """The first `max_games` games of a monthly Lichess dump, streamed and decompressed on the
    fly; the download stops as soon as enough games are read. Cached under cache_dir."""
    opener = opener or urllib.request.urlopen
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(fallback_months + 1):
        cache = cache_dir / f"lichess_{month}_first{max_games}.pgn"
        if cache.exists():
            return cache
        url = url_template.format(month=month)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            resp = opener(req, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                month = _previous_month(month)
                continue
            raise
        tmp = cache.with_suffix(".part")
        games = 0
        with resp, open(tmp, "w", encoding="utf-8") as out:
            reader = zstandard.ZstdDecompressor().stream_reader(resp)
            for line in io.TextIOWrapper(reader, encoding="utf-8", errors="replace"):
                if line.startswith("[Event "):
                    games += 1
                    if games > max_games:
                        break
                out.write(line)
        os.replace(tmp, cache)
        return cache
    raise RuntimeError(f"no Lichess dump found for {fallback_months + 1} months up to {month}")


def parse_lichess_pgn(path: Path, min_plies: int = 10) -> Iterator[dict]:
    """Standard games from the start position with known ratings and at least min_plies."""
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                return
            h = game.headers
            if game.errors or "FEN" in h or h.get("SetUp") == "1" or h.get("Variant", "Standard") != "Standard":
                continue
            try:
                elo = (int(h["WhiteElo"]) + int(h["BlackElo"])) // 2
            except (KeyError, ValueError):
                continue
            moves = [m.uci() for m in game.mainline_moves()]
            if len(moves) < min_plies:
                continue
            gid = h.get("Site", "").rstrip("/").rsplit("/", 1)[-1] or f"noid{hash(tuple(moves))}"
            yield {"game_id": f"lichess:{gid}", "moves": moves, "elo": elo,
                   "start_fen": chess.STARTING_FEN}


def lichess_candidates(path: Path, n_games: int, dcfg: dict, rng: random.Random) -> list[Position]:
    """Pick n_games balanced across rating bands (round-robin), then sample positions from each."""
    src = dcfg["sources"]
    edges = src["lichess_rating_bands"]
    bands: list[list[dict]] = [[] for _ in range(len(edges) - 1)]
    for g in parse_lichess_pgn(path, src["lichess_min_plies"]):
        for i in range(len(edges) - 1):
            if edges[i] <= g["elo"] < edges[i + 1]:
                g["band"] = f"{edges[i]}-{edges[i + 1]}"
                bands[i].append(g)
                break
    for b in bands:
        rng.shuffle(b)
    chosen = []
    while len(chosen) < n_games and any(bands):
        for b in rng.sample(bands, len(bands)):
            if b and len(chosen) < n_games:
                chosen.append(b.pop())
    out = []
    for g in chosen:
        out += sample_game_positions(g["game_id"], "lichess", g["start_fen"], g["moves"],
                                     src["positions_per_game"], dcfg["phases"], rng,
                                     meta={"elo": g["elo"], "band": g["band"]})
    return out


# ---------------------------------------------------------------- self-play

_ENGINE = None


def _init_engine(path: str):
    global _ENGINE
    _ENGINE = chess.engine.SimpleEngine.popen_uci(path)
    _ENGINE.configure({"Threads": 1, "Hash": 16})


def _play_game(args) -> list[Position]:
    game_id, seed, src, ph = args
    rng = random.Random(seed)
    skills = {chess.WHITE: rng.choice(src["selfplay_skills"]),
              chess.BLACK: rng.choice(src["selfplay_skills"])}
    board = chess.Board()
    moves = []
    while len(moves) < src["max_plies"] and not board.is_game_over(claim_draw=True):
        if rng.random() < src["selfplay_random_move_rate"]:
            move = rng.choice(list(board.legal_moves))
        else:
            _ENGINE.configure({"Skill Level": skills[board.turn]})
            move = _ENGINE.play(board, chess.engine.Limit(nodes=src["selfplay_nodes"])).move
        moves.append(move.uci())
        board.push(move)
    return sample_game_positions(game_id, "selfplay", chess.STARTING_FEN, moves,
                                 src["selfplay_positions_per_game"], ph, rng,
                                 meta={"white_skill": skills[chess.WHITE],
                                       "black_skill": skills[chess.BLACK], "game_plies": len(moves)})


def selfplay_candidates(n_games: int, dcfg: dict, seed: int, workers: int = 1) -> list[Position]:
    """Stockfish vs Stockfish, each side at a random Skill Level, with random moves mixed in.
    Not bit-reproducible (Stockfish's skill handicap uses its own randomness); labels are."""
    jobs = [(f"selfplay:{seed}-{i}", seed * 1_000_003 + i, dcfg["sources"], dcfg["phases"])
            for i in range(n_games)]
    path = dcfg["teacher"]["stockfish"]
    if workers <= 1:
        _init_engine(path)
        try:
            return [p for job in jobs for p in _play_game(job)]
        finally:
            _ENGINE.quit()
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers, initializer=_init_engine, initargs=(path,)) as pool:
        return [p for ps in pool.imap(_play_game, jobs, chunksize=4) for p in ps]
