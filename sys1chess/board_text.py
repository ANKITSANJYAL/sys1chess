"""The arena's chess/v1 rendering: position -> state text, legal moves -> option labels.

Option keys and texts and the grouping rule are CONFIRMED against real arena exports
(tests/fixtures/arena_exports.json.gz). The state text and question wording come from
chess_v1.toml, where they are flagged placeholders.
"""
import random
from typing import Sequence

import chess

PIECE_NAMES = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
               chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}

Option = tuple[str, str]          # (key = SAN, text = "<piece> <from>-<to>[, effects]")


def move_key(board: chess.Board, move: chess.Move) -> str:
    return board.san(move)


def move_text(board: chess.Board, move: chess.Move) -> str:
    """`<piece> <from>-<to>` then effects, in the arena's order: captures X [en passant],
    castles kingside|queenside, check|mate, repeats position, promotes to X.

    `board` must carry the game's move stack: "repeats position" depends on it.
    """
    piece = board.piece_at(move.from_square)
    parts = [f"{PIECE_NAMES[piece.piece_type]} {chess.square_name(move.from_square)}-"
             f"{chess.square_name(move.to_square)}"]
    if board.is_en_passant(move):
        parts.append("captures pawn en passant")
    elif board.is_capture(move):
        parts.append(f"captures {PIECE_NAMES[board.piece_at(move.to_square).piece_type]}")
    if board.is_castling(move):
        # No arena example combines castling with check; castling comes first, like a capture.
        parts.append("castles kingside" if board.is_kingside_castling(move) else "castles queenside")
    board.push(move)
    try:
        if board.is_checkmate():
            parts.append("mate")
        elif board.is_check():
            parts.append("check")
        if board.is_repetition(2):          # this position has occurred before in the game
            parts.append("repeats position")
    finally:
        board.pop()
    if move.promotion:
        parts.append(f"promotes to {PIECE_NAMES[move.promotion]}")
    return ", ".join(parts)


def option_labels(board: chess.Board, moves: Sequence[chess.Move] | None = None) -> list[Option]:
    """(key, text) for each move, in legal-move generation order (callers shuffle)."""
    moves = list(board.legal_moves) if moves is None else moves
    return [(move_key(board, m), move_text(board, m)) for m in moves]


def group_sizes(n: int, max_options: int = 20) -> list[int]:
    """Balanced round-1 group sizes: k = ceil(n / max_options) groups, the first take the extra."""
    if n <= max_options:
        return [n]
    k = -(-n // max_options)
    base, extra = divmod(n, k)
    return [base + 1] * extra + [base] * (k - extra)


def split_into_groups(items: Sequence, max_options: int, rng: random.Random) -> list[list]:
    """Shuffle, then cut into the arena's balanced groups."""
    items = list(items)
    rng.shuffle(items)
    out, i = [], 0
    for size in group_sizes(len(items), max_options):
        out.append(items[i:i + size])
        i += size
    return out


def option_label(option: Option, fmt: dict) -> str:
    """The label a question and its gold use for an option, per the configured render mode."""
    return option[0] if fmt["move"]["render"] == "key_and_text" else option[1]


def move_question(options: Sequence[Option], fmt: dict, instructions: str | None = None) -> dict:
    """A choice question over `options`, in the given (already shuffled) order."""
    mv = fmt["move"]
    if mv["render"] == "key_and_text":
        criteria = {k: t for k, t in options}
    elif mv["render"] == "text_only":
        criteria = [t for _, t in options]
    else:
        raise ValueError(f"unknown move.render {mv['render']!r}")
    return {"type": "choice", "instructions": instructions or mv["instructions"], "criteria": criteria}


def side_name(color: chess.Color) -> str:
    return "White" if color == chess.WHITE else "Black"


def win_question(board: chess.Board, fmt: dict, instructions: str | None = None) -> dict:
    """The "you win this game" question for the side to move."""
    wn = fmt["win"]
    text = (instructions or wn["instructions"]).format(side=side_name(board.turn))
    return {"type": wn["type"], "instructions": text}


def _last_move_text(board: chess.Board, fmt: dict) -> str:
    if not board.move_stack:
        return fmt["state"]["no_last_move_text"]
    move = board.pop()
    try:
        return f"{move_key(board, move)} ({move_text(board, move)})"
    finally:
        board.push(move)


def state_text(board: chess.Board, fmt: dict) -> str:
    """The position as the arena would show it, from the (placeholder) template."""
    st = fmt["state"]
    castling = board.castling_xfen()
    return st["template"].format(
        side=side_name(board.turn),
        fullmove=board.fullmove_number,
        fen=board.fen(),
        board=str(board),
        last_move=_last_move_text(board, fmt),
        castling=st["no_castling_text"] if castling == "-" else castling,
        check=st["check_text"] if board.is_check() else st["no_check_text"],
    )


def position_key(board: chess.Board) -> str:
    """Identity of a position for de-duplication: board, side to move, castling, en passant."""
    return " ".join(board.fen().split()[:4])
