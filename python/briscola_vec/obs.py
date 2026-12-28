"""Observation layout for policy observations (encoding version 1).

Keep these offsets in sync with ``crates/briscola-core/src/vec.rs`` and
``docs/obs.md``. ``VecBriscola`` checks at import time that the compiled
extension reports the same ``OBS_DIM`` / ``OBS_VERSION``.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from . import _briscolavec as _ext

OBS_VERSION: int = 1
OBS_DIM: int = 171
NUM_CARDS: int = 40
NUM_SUITS: int = 4

# Every feature is computed from the acting seat's perspective only.
OFF_HAND = 0            # 40: own hand one-hot
OFF_TABLE = 40          # 40: leader's card on the table one-hot (zeros if leading)
OFF_SEEN = 80           # 40: publicly seen cards one-hot (briscola + all played cards)
OFF_BRISCOLA_SUIT = 120  # 4: briscola (trump) suit one-hot
OFF_BRISCOLA_CARD = 124  # 40: exposed briscola one-hot while still in stock, else zeros
OFF_OWN_POINTS = 164    # 1: own points / 120
OFF_OPP_POINTS = 165    # 1: opponent points / 120
OFF_STOCK_FRAC = 166    # 1: stock cards remaining / 34
OFF_TRICK_FRAC = 167    # 1: current trick number (1..20) / 20
OFF_IS_LEADER = 168     # 1: acting seat leads this trick (table is empty)
OFF_OWN_HAND_SIZE = 169  # 1: own hand size / 3
OFF_OPP_HAND_SIZE = 170  # 1: opponent hand size / 3

#: (name, offset, size, description) for every block of the policy observation.
LAYOUT: Tuple[Tuple[str, int, int, str], ...] = (
    ("own_hand", OFF_HAND, 40, "one-hot of the acting seat's own hand"),
    ("table_card", OFF_TABLE, 40, "one-hot of the leader's card on the table; zeros when leading"),
    (
        "seen",
        OFF_SEEN,
        40,
        "one-hot of publicly seen cards: exposed briscola + every card played so far",
    ),
    ("briscola_suit", OFF_BRISCOLA_SUIT, 4, "one-hot of the trump suit"),
    (
        "exposed_briscola",
        OFF_BRISCOLA_CARD,
        40,
        "one-hot of the face-up briscola while it is still in the stock; zeros after it is drawn",
    ),
    ("own_points", OFF_OWN_POINTS, 1, "acting seat's collected points / 120"),
    ("opp_points", OFF_OPP_POINTS, 1, "opponent's collected points / 120"),
    ("stock_frac", OFF_STOCK_FRAC, 1, "cards left in stock / 34"),
    ("trick_frac", OFF_TRICK_FRAC, 1, "current trick number (1..20) / 20"),
    ("is_leader", OFF_IS_LEADER, 1, "1.0 if the acting seat is leading this trick, else 0.0"),
    ("own_hand_size", OFF_OWN_HAND_SIZE, 1, "acting seat's hand size / 3"),
    ("opp_hand_size", OFF_OPP_HAND_SIZE, 1, "opponent's hand size / 3"),
)

# -- sanity: this module and the compiled extension must agree -----------------
if _ext.OBS_DIM != OBS_DIM or _ext.OBS_VERSION != OBS_VERSION:  # pragma: no cover
    raise ImportError(
        "briscola_vec extension was built with obs layout "
        f"v{_ext.OBS_VERSION}/{_ext.OBS_DIM}, expected v{OBS_VERSION}/{OBS_DIM}; rebuild with maturin develop --release"
    )

assert LAYOUT[-1][1] + LAYOUT[-1][2] == OBS_DIM
assert all(LAYOUT[i][1] + LAYOUT[i][2] == LAYOUT[i + 1][1] for i in range(len(LAYOUT) - 1))


def describe_layout() -> str:
    """Human-readable table of the observation layout."""
    lines = [f"Policy observation layout v{OBS_VERSION} (dim={OBS_DIM})"]
    for name, start, size, desc in LAYOUT:
        end = start + size
        lines.append(f"  [{start:3d}:{end:3d}] {name:<17} ({size:2d}) {desc}")
    return "\n".join(lines)


def layout_dict() -> List[Dict[str, object]]:
    """Machine-readable version of :data:`LAYOUT`."""
    return [
        {"name": name, "start": start, "size": size, "description": desc}
        for name, start, size, desc in LAYOUT
    ]
