"""positions: Lichess streaming + parsing + phase-aware sampling, and Stockfish self-play."""
import io
import random
import urllib.error

import chess
import zstandard

from sys1chess import positions as ps

PGN = """[Event "Rated Blitz game"]
[Site "https://lichess.org/aaaa0001"]
[Result "1-0"]
[WhiteElo "1000"]
[BlackElo "1100"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. Ng5 d5 5. exd5 Na5 6. Bb5+ c6 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/aaaa0002"]
[Result "0-1"]
[WhiteElo "2100"]
[BlackElo "2200"]

1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 5. e3 O-O 6. Nf3 h6 0-1

[Event "Rated Blitz game"]
[Site "https://lichess.org/aaaa0003"]
[Result "1-0"]
[WhiteElo "1500"]
[BlackElo "1500"]
[SetUp "1"]
[FEN "4k3/8/8/8/8/8/8/4K2R w K - 0 1"]

1. Rh8+ Kd7 2. Rh7+ Ke6 3. Rh6+ Kf5 4. Rh5+ Kg4 5. Rh4+ Kxh4 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/aaaa0004"]
[Result "1-0"]
[WhiteElo "1700"]
[BlackElo "1650"]

1. e4 e5 2. Qh5 Nc6 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/aaaa0005"]
[Result "1/2-1/2"]
[WhiteElo "1300"]
[BlackElo "1350"]

1. c4 c5 2. Nc3 Nc6 3. g3 g6 4. Bg2 Bg7 5. Nf3 Nf6 6. O-O O-O 1/2-1/2

"""


# ---------------------------------------------------------------- phases

def test_game_phase(dcfg):
    ph = dcfg["phases"]
    assert ps.game_phase(chess.Board(), ph) == "opening"
    mid = chess.Board("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 25")
    assert ps.game_phase(mid, ph) == "middlegame"
    assert ps.game_phase(chess.Board("8/5pk1/6p1/3R4/8/6P1/r4PK1/8 w - - 0 40"), ph) == "endgame"


# ---------------------------------------------------------------- per-game sampling

def test_sample_game_positions_skips_forced_and_finished(dcfg):
    # 1.f3 e5 2.g4 Qh4# : the final position is mate (finished) and must never be sampled.
    moves = ["f2f3", "e7e5", "g2g4", "d8h4"]
    for seed in range(30):
        got = ps.sample_game_positions("g1", "test", chess.STARTING_FEN, moves, 3,
                                       dcfg["phases"], random.Random(seed))
        assert len(got) <= 3
        assert len({p.ply for p in got}) == len(got)
        for p in got:
            b = p.board()
            assert not b.is_game_over(claim_draw=True)
            assert b.legal_moves.count() >= 2
            assert p.history == moves[:p.ply]


def test_position_board_replays_history():
    p = ps.Position("g", "test", chess.STARTING_FEN, ["e2e4", "e7e5"])
    assert p.board().fen() == "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"
    assert p.ply == 2 and len(p.board().move_stack) == 2


# ---------------------------------------------------------------- lichess

def test_parse_lichess_pgn_filters_games(tmp_path):
    path = tmp_path / "g.pgn"
    path.write_text(PGN)
    games = list(ps.parse_lichess_pgn(path, min_plies=10))
    # aaaa0003 has a custom FEN, aaaa0004 is too short.
    assert [g["game_id"] for g in games] == ["lichess:aaaa0001", "lichess:aaaa0002", "lichess:aaaa0005"]
    assert games[0]["elo"] == 1050 and games[0]["moves"][:2] == ["e2e4", "e7e5"]


def test_lichess_candidates_balance_rating_bands(tmp_path, dcfg):
    path = tmp_path / "g.pgn"
    path.write_text(PGN)
    cands = ps.lichess_candidates(path, n_games=2, dcfg=dcfg, rng=random.Random(0))
    games = {p.game_id for p in cands}
    # The 2 chosen games come from different bands (1050 -> <1200, 1325 -> 1200-1600, 2150 -> 2000+).
    elos = {p.meta["elo"] for p in cands}
    assert len(games) == 2 and len(elos) == 2
    assert all(p.source == "lichess" for p in cands)
    assert all(len([q for q in cands if q.game_id == g]) <= dcfg["sources"]["positions_per_game"] for g in games)


def _zst(text):
    return zstandard.ZstdCompressor().compress(text.encode())


def test_stream_lichess_stops_after_max_games_and_caches(tmp_path, dcfg):
    calls = []

    def opener(req, timeout=None):
        calls.append(req.full_url)
        return io.BytesIO(_zst(PGN))

    path = ps.stream_lichess("2026-11", 2, tmp_path, dcfg["sources"]["lichess_url"], opener=opener)
    text = path.read_text()
    assert text.count("[Event ") == 2 and "aaaa0003" not in text
    assert "2026-11" in calls[0]
    # Cached: a second call does not download again.
    ps.stream_lichess("2026-11", 2, tmp_path, dcfg["sources"]["lichess_url"], opener=opener)
    assert len(calls) == 1


def test_stream_lichess_falls_back_to_previous_month(tmp_path, dcfg):
    def opener(req, timeout=None):
        if "2026-11" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 404, "not found", None, None)
        return io.BytesIO(_zst(PGN))

    path = ps.stream_lichess("2026-11", 3, tmp_path, dcfg["sources"]["lichess_url"], opener=opener)
    assert "2026-10" in path.name


# ---------------------------------------------------------------- self-play

def test_selfplay_candidates_are_legal_messy_games(dcfg, stockfish_path):
    dcfg["sources"].update(selfplay_nodes=300, max_plies=60)
    dcfg["teacher"]["stockfish"] = stockfish_path
    cands = ps.selfplay_candidates(n_games=4, dcfg=dcfg, seed=3, workers=1)
    assert cands and all(p.source == "selfplay" for p in cands)
    per_game = {}
    for p in cands:
        per_game[p.game_id] = per_game.get(p.game_id, 0) + 1
        b = p.board()                                   # history replays legally
        assert not b.is_game_over(claim_draw=True) and b.legal_moves.count() >= 2
        assert {"white_skill", "black_skill"} <= set(p.meta)
    assert len(per_game) == 4
    assert max(per_game.values()) <= dcfg["sources"]["selfplay_positions_per_game"]
