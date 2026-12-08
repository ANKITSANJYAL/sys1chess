"""Play against a model or Stockfish in the terminal, or expose a model as a UCI engine.

    uv run python -m sys1chess.play --vs laya:data/models/laya-typed-decisions --color white
    uv run python -m sys1chess.play --vs stockfish:3 --color black
    uv run python -m sys1chess.play --uci --vs laya:runs/<id>/model     # for a chess GUI

Models move exactly as in the arena: shuffled options, two rounds above 20 legal moves, a
sampled choice. After each model move you see its top options and its "you win" answer.
"""
import argparse
import secrets
import sys

import chess

from . import arena_sim as ar
from .config import load_format
from .players import HumanPlayer, make_player


def _describe(board: chess.Board, d: dict) -> str:
    line = f"{d['player']} plays {d['san']}"
    if d.get("kind") == "model":
        final = d["rounds"][-1][0]
        top = sorted(zip(final["keys"], final["p"]), key=lambda kv: -kv[1])[:3]
        line += "   (final question: " + ", ".join(f"{k} {p:.2f}" for k, p in top) + ")"
    if d.get("win") is not None:
        line += f"   its 'you win' answer: {d['win']:.2f}"
    return line


def play_terminal(human, opponent, fmt: dict, human_white: bool = True, seed=None,
                  output_fn=print, max_plies: int = ar.MAX_PLIES) -> dict:
    seed = seed or secrets.token_hex(8)
    white, black = (human, opponent) if human_white else (opponent, human)
    output_fn(f"{white.name} (White) vs {black.name} (Black), seed {seed}. "
              "Type moves as SAN (Nf3) or UCI (g1f3); 'help' lists legal moves; 'resign' resigns.")
    output_fn(str(chess.Board()))

    def on_move(board, d):
        output_fn(_describe(board, d))
        if d["player"] != human.name:
            output_fn(str(board))

    game = ar.play_game(white, black, fmt, seed, max_plies=max_plies, on_move=on_move)
    output_fn(f"Result: {game['result']} ({game['termination']}) after {game['plies']} plies")
    return game


def uci_loop(player, fmt: dict, inp=None, out=None, seed=None):
    """A minimal UCI engine: position/go/isready/ucinewgame/quit. Moves follow the arena protocol."""
    inp = inp if inp is not None else sys.stdin
    out = out if out is not None else sys.stdout
    seed = seed or secrets.token_hex(8)
    board, game_no = chess.Board(), 0

    def say(s):
        out.write(s + "\n")
        out.flush()

    for raw in inp:
        tokens = raw.strip().split()
        if not tokens:
            continue
        cmd = tokens[0]
        if cmd == "uci":
            say(f"id name sys1chess ({player.name})")
            say("id author sys1chess")
            say("uciok")
        elif cmd == "isready":
            say("readyok")
        elif cmd == "ucinewgame":
            board, game_no = chess.Board(), game_no + 1
        elif cmd == "position":
            if "moves" in tokens:
                mi = tokens.index("moves")
                head, moves = tokens[1:mi], tokens[mi + 1:]
            else:
                head, moves = tokens[1:], []
            board = chess.Board() if head[0] == "startpos" else chess.Board(" ".join(head[1:7]))
            for m in moves:
                board.push_uci(m)
        elif cmd == "go":
            legal = list(board.legal_moves)
            if not legal:
                say("bestmove 0000")
            elif len(legal) == 1:
                say(f"bestmove {legal[0].uci()}")
            elif player.asks_questions:
                move, _ = ar.decide_move(player, board, fmt, seed=f"{seed}-{game_no}", ply=board.ply())
                say(f"bestmove {move.uci()}")
            else:
                say(f"bestmove {player.pick(board).uci()}")
        elif cmd == "quit":
            break


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sys1chess.play")
    ap.add_argument("--vs", default="laya:data/models/laya-typed-decisions",
                    help="opponent: laya:<checkpoint dir> | stockfish:<0-20> | random")
    ap.add_argument("--color", choices=["white", "black", "random"], default="white")
    ap.add_argument("--uci", action="store_true", help="speak UCI on stdin/stdout as --vs instead")
    ap.add_argument("--seed", default=None)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    fmt = load_format()
    opponent = make_player(args.vs)
    try:
        if args.uci:
            uci_loop(opponent, fmt, seed=args.seed)
            return
        white = args.color == "white" or (args.color == "random" and secrets.randbelow(2) == 0)
        play_terminal(HumanPlayer(), opponent, fmt, human_white=white, seed=args.seed)
    finally:
        opponent.close()


if __name__ == "__main__":
    main()
