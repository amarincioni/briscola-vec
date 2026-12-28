"""Policy callables and card tables for the wrappers and benchmarks.

The greedy implementation here is vectorized over the batch and mirrors the
Rust ``greedy_card`` function bit-for-bit (see docs/rules.md). A pytest checks
that both agree on random states.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .obs import (
    NUM_CARDS,
    NUM_SUITS,
    OFF_BRISCOLA_SUIT,
    OFF_IS_LEADER,
    OFF_TABLE,
)

POINTS = np.array([11, 10, 4, 3, 2, 0, 0, 0, 0, 0] * 4, dtype=np.int64)
STRENGTH = np.arange(NUM_CARDS, dtype=np.int64) % 10
SUIT = np.arange(NUM_CARDS, dtype=np.int64) // 10


def _build_trick_table() -> np.ndarray:
    """TRICK_TABLE[trump_suit, led_card, follow_card] -> follower wins?"""
    trump = np.arange(NUM_SUITS)[:, None, None]
    led = np.arange(NUM_CARDS)[None, :, None]
    follow = np.arange(NUM_CARDS)[None, None, :]
    led_trump = (led // 10) == trump
    follow_trump = (follow // 10) == trump
    both_trump = led_trump & follow_trump
    same_suit = (follow // 10) == (led // 10)
    stronger = (follow % 10) < (led % 10)
    return np.where(
        led_trump | follow_trump,
        np.where(both_trump, stronger, follow_trump),
        same_suit & stronger,
    )


#: Zero-leakage trick lookup table matching the Rust engine.
TRICK_TABLE = _build_trick_table()

# Keys must be separated by more than the range of the next term (ids 0..39):
# 10000 per point, 100 per strength step, 1 per id.
_CHEAP_KEY = (POINTS * 10_000 + (9 - STRENGTH) * 100 + np.arange(NUM_CARDS))[None, :]
_RICH_KEY = (POINTS * 10_000 + (9 - STRENGTH) * 100 + (39 - np.arange(NUM_CARDS)))[None, :]
_CARDS = np.arange(NUM_CARDS, dtype=np.int64)[None, :]
_INVALID = np.iinfo(np.int64).max // 4


def greedy_from_obs(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Greedy actions computed from policy observations only.

    Accepts a single observation ``[obs_dim]`` + mask ``[40]`` (returns int)
    or a batch ``[n, obs_dim]`` + ``[n, 40]`` (returns int64[n]).
    The heuristic is documented in ``docs/rules.md``.
    """
    obs = np.asarray(obs, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    single = obs.ndim == 1
    if single:
        obs = obs[None, :]
        mask = mask[None, :]
    if obs.ndim != 2 or mask.ndim != 2 or obs.shape[0] != mask.shape[0] or mask.shape[1] != NUM_CARDS:
        raise ValueError(
            f"expected obs [n, obs_dim] and mask [n, {NUM_CARDS}], got {obs.shape} and {mask.shape}"
        )
    n = mask.shape[0]
    out = np.empty(n, dtype=np.int64)
    if n == 0:
        return out[0] if single else out

    is_leader = obs[:, OFF_IS_LEADER] > 0.5
    table = np.argmax(obs[:, OFF_TABLE:OFF_TABLE + NUM_CARDS], axis=1).astype(np.int64)
    trump = np.argmax(obs[:, OFF_BRISCOLA_SUIT:OFF_BRISCOLA_SUIT + NUM_SUITS], axis=1).astype(np.int64)

    lead_rows = np.flatnonzero(is_leader)
    if lead_rows.size:
        m = mask[lead_rows]
        non_trump = m & (SUIT[None, :] != trump[lead_rows][:, None])
        has_nt = non_trump.any(axis=1)
        pick_nt = np.argmax(np.where(non_trump, _RICH_KEY, -1), axis=1)
        pick_tr = np.argmin(np.where(m, _CHEAP_KEY, _INVALID), axis=1)
        out[lead_rows] = np.where(has_nt, pick_nt, pick_tr)

    follow_rows = np.flatnonzero(~is_leader)
    if follow_rows.size:
        m = mask[follow_rows]
        t = table[follow_rows]
        tr = trump[follow_rows]
        wins = TRICK_TABLE[tr[:, None], t[:, None], _CARDS] & m
        has_win = wins.any(axis=1)
        pick_w = np.argmin(np.where(wins, _CHEAP_KEY, _INVALID), axis=1)
        pick_l = np.argmin(np.where(m, _CHEAP_KEY, _INVALID), axis=1)
        out[follow_rows] = np.where(has_win, pick_w, pick_l)

    return int(out[0]) if single else out


class RandomPolicy:
    """Batched uniform-random legal policy.

    Call signature: ``policy(obs, mask, next_seat=None) -> int64[k]``.
    The optional third argument (the acting seat per row) is accepted so the
    same callable works with ``SelfPlayEnv`` and ``BriscolaGymEnv``.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray, mask: np.ndarray, next_seat=None) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        scores = self._rng.random(mask.shape)
        scores[~mask] = -1.0
        return scores.argmax(axis=1).astype(np.int64)

    def action(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """Single-observation convenience wrapper."""
        mask = np.asarray(mask, dtype=bool)
        scores = self._rng.random(mask.shape[-1])
        scores[~mask] = -1.0
        return int(scores.argmax())


class GreedyPolicy:
    """Batched greedy policy computed from policy observations."""

    def __call__(self, obs: np.ndarray, mask: np.ndarray, next_seat=None) -> np.ndarray:
        return greedy_from_obs(obs, mask)

    def action(self, obs: np.ndarray, mask: np.ndarray) -> int:
        return int(greedy_from_obs(obs, mask))
