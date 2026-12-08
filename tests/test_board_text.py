"""board_text: the arena's chess/v1 rendering. Labels and grouping are checked against real
arena exports; state text and question wording against chess_v1.toml (placeholders)."""
import random

import chess
import pytest

from sys1chess import board_text as bt


# ---------------------------------------------------------------- option labels (CONFIRMED)

def test_labels_match_every_checked_arena_option(arena_exports):
    checked = 0
    for match in arena_exports:
        board = chess.Board(match["start_fen"])
        for ply, san in enumerate(match["sans"]):
            expected = match["options"].get(str(ply))
            if expected is not None:
                got = sorted(bt.option_labels(board))
                assert got == sorted(tuple(o) for o in expected), (match["n"], ply)
                checked += 1
            board.push_san(san)
    assert checked == 1900


@pytest.mark.parametrize("fen,san,text", [
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "Nf3", "knight g1-f3"),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "O-O", "king e1-g1, castles kingside"),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "O-O-O", "king e8-c8, castles queenside"),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", "exd6", "pawn e5-d6, captures pawn en passant"),
    ("3qk3/2P5/8/8/8/8/8/4K3 w - - 0 1", "cxd8=Q+", "pawn c7-d8, captures queen, check, promotes to queen"),
    ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a8=N", "pawn a7-a8, promotes to knight"),
    ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "Ra8#", "rook a1-a8, mate"),
])
def test_label_for_each_effect(fen, san, text):
    board = chess.Board(fen)
    move = board.parse_san(san)
    assert bt.move_key(board, move) == san
    assert bt.move_text(board, move) == text


def test_repeats_position_uses_game_history():
    board = chess.Board()
    for san in ["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6"]:
        board.push_san(san)
    assert bt.move_text(board, board.parse_san("Ng1")) == "knight f3-g1, repeats position"
    # The same position without that history does not repeat.
    fresh = chess.Board(board.fen())
    assert bt.move_text(fresh, fresh.parse_san("Ng1")) == "knight f3-g1"


def test_option_labels_cover_all_legal_moves_once():
    board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    labels = bt.option_labels(board)
    assert [k for k, _ in labels] == [board.san(m) for m in board.legal_moves]
    assert len({k for k, _ in labels}) == board.legal_moves.count()


# ---------------------------------------------------------------- grouping (CONFIRMED)

def test_group_sizes_match_every_grouped_arena_ply(arena_exports):
    n = 0
    for match in arena_exports:
        for sizes in match["groups"].values():
            assert bt.group_sizes(sum(sizes)) == sizes
            n += 1
    assert n == 6021


@pytest.mark.parametrize("n,sizes", [
    (2, [2]), (20, [20]), (21, [11, 10]), (39, [20, 19]), (40, [20, 20]),
    (41, [14, 14, 13]), (52, [18, 17, 17]), (218, [20] * 9 + [19, 19]),
])
def test_group_sizes_cases(n, sizes):
    assert bt.group_sizes(n) == sizes
    assert sum(sizes) == n and max(sizes) <= 20


def test_split_into_groups_is_a_shuffled_partition():
    items = list(range(45))
    groups = bt.split_into_groups(items, 20, random.Random(1))
    assert [len(g) for g in groups] == [15, 15, 15]
    assert sorted(x for g in groups for x in g) == items
    assert [x for g in groups for x in g] != items


# ---------------------------------------------------------------- state + questions (config)

def test_state_text_is_the_config_template(fmt):
    board = chess.Board()
    for san in ["e4", "e5", "Nf3"]:
        board.push_san(san)
    s = fmt["state"]
    expected = s["template"].format(
        side="Black", fullmove=2, fen=board.fen(), board=str(board),
        last_move="Nf3 (knight g1-f3)", castling="KQkq", check=s["no_check_text"])
    assert bt.state_text(board, fmt) == expected
    assert "{" not in bt.state_text(board, fmt)


def test_state_text_check_and_empty_fields(fmt):
    board = chess.Board("4k3/8/8/8/8/8/8/R3K3 b - - 0 1")
    text = bt.state_text(board, fmt)
    assert f"Last move: {fmt['state']['no_last_move_text']}" in text
    assert f"Castling rights: {fmt['state']['no_castling_text']}" in text
    board = chess.Board("4k3/8/8/8/8/8/8/4R1K1 b - - 0 1")
    assert bt.state_text(board, fmt).endswith(fmt["state"]["check_text"])


def test_move_question_follows_config(fmt):
    opts = [("Nf3", "knight g1-f3"), ("e4", "pawn e2-e4")]
    q = bt.move_question(opts, fmt)
    assert q == {"type": "choice", "instructions": fmt["move"]["instructions"],
                 "criteria": {"Nf3": "knight g1-f3", "e4": "pawn e2-e4"}}
    assert list(q["criteria"]) == ["Nf3", "e4"]          # order preserved (it is the shuffle)


def test_move_question_text_only_mode(fmt):
    alt = {**fmt, "move": {**fmt["move"], "render": "text_only"}}
    opts = [("Nf3", "knight g1-f3"), ("e4", "pawn e2-e4")]
    assert bt.move_question(opts, alt)["criteria"] == ["knight g1-f3", "pawn e2-e4"]
    assert bt.option_label(opts[0], alt) == "knight g1-f3"
    assert bt.option_label(opts[0], fmt) == "Nf3"


def test_win_question_follows_config(fmt):
    board = chess.Board()
    q = bt.win_question(board, fmt)
    assert q == {"type": fmt["win"]["type"], "instructions": fmt["win"]["instructions"]}
    q = bt.win_question(board, fmt, instructions="{side} wins this game.")
    assert q["instructions"] == "White wins this game."


def test_position_key_ignores_move_counters():
    a = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    b = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 37 90")
    assert bt.position_key(a) == bt.position_key(b)
    assert bt.position_key(a) != bt.position_key(chess.Board("4k3/8/8/8/8/8/8/4K3 b - - 0 1"))
