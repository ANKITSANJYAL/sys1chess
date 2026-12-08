"""Load the arena format (chess_v1.toml) and the dataset settings (dataset.toml)."""
import copy
import tomllib
from pathlib import Path

PACKAGE_DIR = Path(__file__).parent
FORMAT_PATH = PACKAGE_DIR / "chess_v1.toml"
DATASET_PATH = PACKAGE_DIR / "dataset.toml"


def _load(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_format(path: Path | None = None) -> dict:
    """The arena's chess/v1 format. Placeholders for UNKNOWN values are flagged in the file."""
    return _load(path or FORMAT_PATH)


def load_dataset_config(path: Path | None = None) -> dict:
    """Dataset generation settings; callers may mutate the returned dict freely."""
    return copy.deepcopy(_load(path or DATASET_PATH))
