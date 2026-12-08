"""play: terminal game against a chosen opponent, and the model as a UCI engine."""
import io

import chess

from sys1chess import play
from sys1chess import players as pl


def test_uci_engine_speaks_the_protocol(fmt):
    lines = ["uci", "isready", "ucinewgame", "position startpos moves e2e4", "go movetime 100",
             "position fen 6k1/5ppp/8/8/3N4/8/5PPP/6K1 w - - 0 30", "go", "quit"]
    out = io.StringIO()
    play.uci_loop(pl.RandomPlayer("rnd"), fmt, inp=iter(lines), out=out, seed="u")
    text = out.getvalue().splitlines()
    assert text[0].startswith("id name sys1chess") and "uciok" in text and "readyok" in text
    best = [l.split()[1] for l in text if l.startswith("bestmove")]
    b1 = chess.Board()
    b1.push_uci("e2e4")
    assert chess.Move.from_uci(best[0]) in b1.legal_moves
    assert chess.Move.from_uci(best[1]) in chess.Board("6k1/5ppp/8/8/3N4/8/5PPP/6K1 w - - 0 30").legal_moves


def test_terminal_game_runs_to_a_result(fmt):
    said = []
    moves = iter(["f3", "g4"])
    human = pl.HumanPlayer(input_fn=lambda prompt: next(moves), output_fn=said.append)

    class Mate:
        asks_questions, name = False, "mate"
        seq = iter(["e5", "Qh4#"])

        def pick(self, board):
            return board.parse_san(next(self.seq))

        def close(self):
            pass

    game = play.play_terminal(human, Mate(), fmt, human_white=True, seed="t", output_fn=said.append)
    assert game["result"] == "0-1"
    assert any("0-1" in s for s in said)


def test_cli_parses_opponent_and_colour():
    a = play.parse_args(["--vs", "stockfish:3", "--color", "black"])
    assert a.vs == "stockfish:3" and a.color == "black" and not a.uci
