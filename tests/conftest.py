import gzip
import json
import shutil
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
STOCKFISH = shutil.which("stockfish") or "/opt/homebrew/bin/stockfish"


@pytest.fixture(scope="session")
def arena_exports():
    """42 real arena match exports, trimmed: full move list per game, the exact
    (key, text) options the arena sent at 1,900 plies (every ply with a castling,
    en passant, promotion, mate or repetition label, plus a 15% random sample), and
    the round-1 group sizes of every grouped ply."""
    with gzip.open(FIXTURES / "arena_exports.json.gz", "rt") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def fmt():
    from sys1chess.config import load_format
    return load_format()


@pytest.fixture()
def dcfg():
    from sys1chess.config import load_dataset_config
    return load_dataset_config()


@pytest.fixture(scope="session")
def stockfish_path():
    if not Path(STOCKFISH).exists():
        pytest.fail("Stockfish is required for the engine tests: brew install stockfish")
    return STOCKFISH
