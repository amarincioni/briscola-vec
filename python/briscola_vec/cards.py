"""Rich card helpers for non-RL use of the simulator.

The core engine represents cards as integers ``id = suit * 10 + s`` (see
``docs/rules.md``). This module offers a small immutable :class:`Card` wrapper
with names and helpers for apps, bots, replays and tests.
"""

from __future__ import annotations

import numbers
import re
from dataclasses import dataclass
from typing import Tuple, Union

SUITS: Tuple[str, ...] = ("Denari", "Coppe", "Spade", "Bastoni")
RANK_NAMES: Tuple[str, ...] = ("A", "3", "K", "Q", "J", "7", "6", "5", "4", "2")
POINTS_BY_S: Tuple[int, ...] = (11, 10, 4, 3, 2, 0, 0, 0, 0, 0)

NUM_CARDS = 40
NUM_SUITS = 4
NUM_RANKS = 10
TOTAL_POINTS = 120


def validate_card_id(card: int) -> int:
    """Return ``card`` as an int in 0..39 or raise ValueError."""
    if isinstance(card, bool) or not isinstance(card, numbers.Integral):
        raise ValueError(f"invalid card id {card!r}: expected an integer in 0..39")
    c = int(card)
    if not (0 <= c < NUM_CARDS):
        raise ValueError(f"invalid card id {card!r}: expected an integer in 0..39")
    return c


def card_suit(card: int) -> int:
    """Suit index 0..3 of a card id."""
    return validate_card_id(card) // NUM_RANKS


def card_strength(card: int) -> int:
    """Strength index 0..9 of a card id (0 = strongest: A, 3, K, Q, J, 7, 6, 5, 4, 2)."""
    return validate_card_id(card) % NUM_RANKS


def card_points(card: int) -> int:
    """Point value (0..11) of a card id."""
    return POINTS_BY_S[validate_card_id(card) % NUM_RANKS]


def card_name(card: int) -> str:
    """Human-readable name such as ``"A of Spade"``."""
    c = validate_card_id(card)
    return f"{RANK_NAMES[c % NUM_RANKS]} of {SUITS[c // NUM_RANKS]}"


_SUIT_ALIASES = {
    "denari": 0, "denaro": 0, "coins": 0, "coin": 0, "gold": 0, "danari": 0, "denary": 0,
    "coppe": 1, "coppa": 1, "cups": 1, "cup": 1,
    "spade": 2, "spada": 2, "swords": 2, "sword": 2,
    "bastoni": 3, "bastone": 3, "batons": 3, "baton": 3, "clubs": 3, "club": 3,
}
_RANK_ALIASES = {
    "a": 0, "asso": 0, "ace": 0, "1": 0,
    "3": 1, "tre": 1, "three": 1,
    "k": 2, "re": 2, "king": 2,
    "q": 3, "cavallo": 3, "horse": 3, "knight": 3,
    "j": 4, "fante": 4, "jack": 4,
    "7": 5, "sette": 5,
    "6": 6, "sei": 6,
    "5": 7, "cinque": 7,
    "4": 8, "quattro": 8,
    "2": 9, "due": 9,
}


def parse_card(text: str) -> int:
    """Parse a card description into a card id.

    Accepts forms like ``"A of Spade"``, ``"A Spade"``, ``"a di spade"``,
    ``"asso di spade"``, ``"3 coppe"``, ``"Re Denari"``, ``"K of Bastoni"``.
    Case-insensitive. Raises ValueError on anything else.
    """
    if not isinstance(text, str):
        raise ValueError(f"cannot parse card from {text!r}")
    tokens = [t for t in re.split(r"[\s,;]+", text.strip().lower()) if t and t not in ("of", "di", "d", "de")]
    if len(tokens) != 2:
        raise ValueError(f"cannot parse card from {text!r}: expected '<rank> <suit>'")
    rank_tok, suit_tok = tokens
    if rank_tok not in _RANK_ALIASES:
        raise ValueError(f"unknown rank {rank_tok!r} in card description {text!r}")
    if suit_tok not in _SUIT_ALIASES:
        raise ValueError(f"unknown suit {suit_tok!r} in card description {text!r}")
    return _SUIT_ALIASES[suit_tok] * NUM_RANKS + _RANK_ALIASES[rank_tok]


@dataclass(frozen=True)
class Card:
    """Immutable rich card. ``id = suit * 10 + strength`` (0..39)."""

    id: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", validate_card_id(self.id))

    @classmethod
    def from_id(cls, card: int) -> "Card":
        return cls(validate_card_id(card))

    @classmethod
    def parse(cls, text: str) -> "Card":
        """Parse e.g. ``"A of Spade"``, ``"asso di spade"``, ``"3 coppe"``."""
        return cls(parse_card(text))

    @property
    def suit_index(self) -> int:
        return self.id // NUM_RANKS

    @property
    def suit(self) -> str:
        return SUITS[self.suit_index]

    @property
    def strength(self) -> int:
        """0 = strongest (A), 9 = weakest (2); within a suit, lower is stronger."""
        return self.id % NUM_RANKS

    @property
    def rank(self) -> str:
        """Short rank name: A, 3, K, Q, J, 7, 6, 5, 4 or 2."""
        return RANK_NAMES[self.strength]

    @property
    def points(self) -> int:
        return POINTS_BY_S[self.strength]

    @property
    def name(self) -> str:
        return f"{self.rank} of {self.suit}"

    def is_trump(self, briscola_suit: int) -> bool:
        return self.suit_index == briscola_suit

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"Card({self.name!r}, id={self.id})"

    def __int__(self) -> int:
        return self.id


CardLike = Union[Card, int, str]


def coerce_card(card: CardLike) -> Card:
    """Accept a :class:`Card`, a card id, or a card description string."""
    if isinstance(card, Card):
        return card
    if isinstance(card, str):
        return Card.parse(card)
    return Card.from_id(card)


def cards_from_mask(mask: int) -> Tuple[Card, ...]:
    """Convert a 40-bit card bitmask to a tuple of Card objects (ascending id)."""
    if isinstance(mask, bool) or not isinstance(mask, int) or mask < 0 or mask >> NUM_CARDS:
        raise ValueError(f"invalid card bitmask {mask!r}")
    out = []
    m = mask
    while m:
        low = m & -m
        out.append(Card(low.bit_length() - 1))
        m ^= low
    return tuple(out)


def mask_from_cards(cards) -> int:
    """Convert an iterable of CardLike objects to a 40-bit card bitmask."""
    mask = 0
    for c in cards:
        mask |= 1 << coerce_card(c).id
    return mask
