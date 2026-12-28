"""pytest configuration: make ``tests/`` importable as top-level modules."""

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)


@pytest.fixture(scope="session")
def tie_game():
    """A real 60-60 game (seed, actions) found under random legal play."""
    from helpers import find_tie_game

    return find_tie_game()
