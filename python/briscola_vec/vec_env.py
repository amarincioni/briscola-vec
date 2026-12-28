"""Python wrapper for the batched Rust engine.

The wrapper is intentionally thin: one Python call into the extension per
``step`` / ``reset`` call, no Python loop over environments.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from . import _briscolavec as _ext
from .obs import NUM_CARDS, OBS_DIM, OBS_VERSION

_U64_LIMIT = 1 << 64
_INT64_MAX = (1 << 63) - 1

#: Supported reward modes (see docs/rules.md and the ``VecBriscola`` docstring).
REWARD_MODES = ("win", "margin", "trick_points", "trick_margin")
#: Terminal-only modes: rewards are zero except on the step that ends a game.
TERMINAL_REWARD_MODES = ("win", "margin")
#: Dense per-trick modes: a reward is emitted on every step that completes a trick.
DENSE_REWARD_MODES = ("trick_points", "trick_margin")


@dataclass
class Step:
    """Result of one batched ``step`` or ``reset`` call (all NumPy arrays).

    Attributes
    ----------
    obs : float32 [n, 171]
        Policy observation *after* the call, from the perspective of
        ``next_seat``. (For auto-reset slots that finished on this step this
        already describes the fresh game.)
    mask : bool [n, 40]
        Legal cards for the seat in ``next_seat`` (``True`` = card is in the
        acting seat's hand). ``action = card id``; illegal ids are masked out.
    next_seat : uint8 [n]
        Seat that must act next: 0 or 1; 2 means "no seat" (only possible
        on a terminal step with ``auto_reset=False``).
    done : bool [n]
        True iff the action just taken ended a game in that slot.
    rewards : float32 [n, 2]
        Per-seat reward of the decision just taken. For the terminal modes
        ``"win"`` and ``"margin"`` it is the terminal reward on ``done`` slots
        and zeros elsewhere (always zero-sum). For the dense modes
        ``"trick_points"`` and ``"trick_margin"`` a trick that completes on
        this step pays the winner (and, in ``"trick_margin"``, charges the
        loser) ``trick_points / 120``; steps where only the leader plays
        return zeros. ``"trick_points"`` is not zero-sum (the two seats'
        rewards sum to the trick's points / 120); the other three modes are
        zero-sum on every step.
    points : uint16 [n, 2]
        Current collected points when not done; final points of the finished
        game when ``done``.
    trick_winner : uint8 [n]
        Winner (0 or 1) of the trick completed by this step, or 2 if the trick
        is still open (the leader just played).

    ``seat`` is accepted as an alias for ``next_seat``.
    """

    obs: np.ndarray
    mask: np.ndarray
    next_seat: np.ndarray
    done: np.ndarray
    rewards: np.ndarray
    points: np.ndarray
    trick_winner: np.ndarray

    @property
    def seat(self) -> np.ndarray:
        """Alias for :attr:`next_seat` (the seat that acts next)."""
        return self.next_seat


class EngineStep(NamedTuple):
    """Result of ``VecBriscola.step_engine`` (no observation / mask arrays)."""

    next_seat: np.ndarray
    done: np.ndarray
    rewards: np.ndarray
    points: np.ndarray
    trick_winner: np.ndarray


def _as_u64(value: Any, what: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{what} must be an integer, not bool")
    try:
        v = operator.index(value)
    except TypeError:
        raise ValueError(f"{what} must be an integer, got {type(value).__name__}") from None
    if v < 0 or v >= _U64_LIMIT:
        raise ValueError(f"{what} must be in [0, 2**64), got {v}")
    return v


class VecBriscola:
    """Vectorized 2-player Briscola environment.

    Parameters
    ----------
    num_envs : int
        Number of independent games (batch slots), ``>= 1``.
    seed : int
        Base seed. With ``seed=0`` (default) slot ``i`` of game ``k`` uses
        ``game_seed(seed, i, k)`` from docs/rules.md; any slot's trajectory is
        independent of the other slots and of the batch size.
    reward : {"win", "margin", "trick_points", "trick_margin"}
        ``"win"`` (default): terminal reward +1 / 0 / -1 per seat on the step
        that ends the game, zeros before. ``"margin"``: terminal
        ``(own_points - opp_points) / 120`` per seat. ``"trick_points"``
        (dense): on every step that completes a trick, the winner gets
        ``trick_points / 120`` and the loser 0 (a seat's game return equals its
        final points / 120). ``"trick_margin"`` (dense, zero-sum): the winner
        gets ``+trick_points / 120``, the loser ``-trick_points / 120`` (game
        return equals ``"margin"``). The dense modes are per-trick
        redistributions of the point-based objective, not the win objective.
    auto_reset : bool
        If True (default), a slot whose game ends on a step reports terminal
        ``done`` / ``rewards`` / ``points`` / ``trick_winner`` for the
        finished game and is immediately dealt a fresh game; its ``obs``,
        ``mask`` and ``next_seat`` describe that fresh game. If False, a
        finished slot stays done (``next_seat == 2``, zero obs and mask) and
        stepping it again raises ``ValueError`` until ``reset()``.
    """

    def __init__(
        self,
        num_envs: int,
        seed: int = 0,
        reward: str = "win",
        auto_reset: bool = True,
    ) -> None:
        if isinstance(num_envs, bool) or not isinstance(num_envs, (int, np.integer)):
            raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}")
        num_envs = int(num_envs)
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if reward not in REWARD_MODES:
            raise ValueError(
                f"reward must be one of {', '.join(map(repr, REWARD_MODES))}, got {reward!r}"
            )
        seed = _as_u64(seed, "seed")
        self._vec = _ext.VecBriscola(num_envs, seed, reward, bool(auto_reset))
        self._num_envs = num_envs
        self._obs_dim = int(_ext.OBS_DIM)
        if self._obs_dim != OBS_DIM:  # pragma: no cover - checked in obs.py
            raise ImportError("observation dimension mismatch between extension and package")

    # -- read-only properties -------------------------------------------------
    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def obs_version(self) -> int:
        return OBS_VERSION

    @property
    def seed(self) -> int:
        return int(self._vec.seed)

    @property
    def reward(self) -> str:
        return self._vec.reward

    @property
    def auto_reset(self) -> bool:
        return self._vec.auto_reset

    def __repr__(self) -> str:
        return (
            f"VecBriscola(num_envs={self._num_envs}, seed={self.seed}, "
            f"reward={self.reward!r}, auto_reset={self.auto_reset})"
        )

    # -- helpers ---------------------------------------------------------------
    def _coerce_actions(self, actions: Any) -> np.ndarray:
        arr = np.asarray(actions)
        if arr.ndim != 1 or arr.shape[0] != self._num_envs:
            raise ValueError(
                f"actions must have shape ({self._num_envs},), got {arr.shape}"
            )
        if arr.dtype == np.int64 or arr.dtype == np.int32:
            return arr
        if arr.dtype.kind not in "iu":
            raise ValueError(
                f"actions must be an integer array, got dtype {arr.dtype}"
            )
        if arr.dtype.kind == "u" and arr.dtype.itemsize >= 8:
            if arr.size and int(arr.max()) > _INT64_MAX:
                raise ValueError("actions contain a value larger than int64 max")
        return arr.astype(np.int64)

    @staticmethod
    def _wrap(out: Tuple[Any, ...]) -> Step:
        return Step(out[0], out[1], out[2], out[3], out[4], out[5], out[6])

    # -- core API --------------------------------------------------------------
    def reset(self, seeds: Optional[Sequence[int]] = None) -> Step:
        """Re-deal every slot at game counter 0 and return the initial Step.

        ``seeds=None`` uses the constructor seed for every slot. Otherwise
        ``seeds`` must have length ``num_envs``; slot ``i`` uses ``seeds[i]``
        as its base seed (also for its subsequent auto-reset games).
        """
        seed_list: Optional[List[int]] = None
        if seeds is not None:
            if isinstance(seeds, (str, bytes)):
                raise ValueError("seeds must be a sequence of integers or None")
            try:
                items = list(seeds)
            except TypeError:
                raise ValueError("seeds must be a sequence of integers or None") from None
            if len(items) != self._num_envs:
                raise ValueError(
                    f"seeds must have length {self._num_envs} (got {len(items)})"
                )
            seed_list = [_as_u64(s, f"seeds[{i}]") for i, s in enumerate(items)]
        return self._wrap(self._vec.reset(seed_list))

    def step(self, actions: np.ndarray) -> Step:
        """Advance every slot by one decision (one card played per slot).

        ``actions[i]`` is the card id (0..39) played by slot ``i``'s acting
        seat (``next_seat`` from the previous Step / reset). Raises
        ``ValueError`` naming the first offending env index if a card id is
        outside 0..39, is not in that seat's hand, or is sent to a finished
        slot with ``auto_reset=False``. Validation happens before any slot is
        mutated, so on error the batch is unchanged.
        """
        return self._wrap(self._vec.step(self._coerce_actions(actions)))

    def step_engine(self, actions: np.ndarray) -> EngineStep:
        """Like :meth:`step` but without observation / mask encoding.

        Returns ``EngineStep(next_seat, done, rewards, points, trick_winner)``.
        Used for benchmarking the engine without the observation cost.
        """
        return EngineStep(*self._vec.step_engine(self._coerce_actions(actions)))

    def observe(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Current ``(obs, mask, next_seat)`` of every slot without stepping.

        Handy after :meth:`set_state`, for leak tests, or for inspecting a
        loaded position. For finished slots without auto-reset, ``obs`` and
        ``mask`` are zeros and ``next_seat`` is 2.
        """
        return self._vec.observe()

    def greedy_actions(self) -> np.ndarray:
        """int64 [n] greedy card id for every slot (255 if no seat acts)."""
        return np.asarray(self._vec.greedy_actions()).astype(np.int64)

    # -- privileged / debug access --------------------------------------------
    def privileged(self) -> Dict[str, np.ndarray]:
        """Privileged training-critic / debugging view (NOT for policy input).

        From the perspective of the seat in ``next_seat``:

        * ``opp_hand``: bool [n, 40] opponent hand one-hot
        * ``stock_order``: uint8 [n, 34] stock draw order (index 0 drawn first,
          the briscola is last), zero-padded past ``stock_len``
        * ``stock_len``: uint8 [n]
        * ``next_seat``: uint8 [n] (2 = no seat to act)
        """
        return self._vec.privileged()

    def full_state(self) -> Dict[str, np.ndarray]:
        """Complete internal state of every slot (debugging / analysis).

        Keys: ``hands`` bool[n,2,40], ``stock_order`` uint8[n,34] (draw order,
        index 0 drawn first; the last entry is the exposed briscola),
        ``stock_len`` uint8[n], ``briscola_card`` uint8[n], ``briscola_suit``
        uint8[n], ``table_card`` uint8[n] (40 = empty), ``leader`` uint8[n],
        ``next_seat`` uint8[n] (2 = none), ``points`` uint16[n,2],
        ``tricks_done`` uint8[n], ``last_trick_winner`` uint8[n] (2 = none
        yet), ``done`` bool[n], ``result`` uint8[n] (0/1/2, 255 unfinished),
        ``seen_mask`` uint64[n], ``stock_mask`` uint64[n], ``game_counter``
        uint64[n], ``rng_state`` uint64[n].
        """
        return self._vec.full_state()

    def render(self, env_index: int = 0) -> str:
        """Plain-text dump of one slot's full state (debugging aid)."""
        return self._vec.render(int(env_index))

    def set_state(
        self,
        env_index: int,
        hand0: int,
        hand1: int,
        stock: Sequence[int],
        briscola_card: int,
        table_card: int,
        leader: int,
        points0: int = 0,
        points1: int = 0,
        tricks_done: int = 0,
        seen: Optional[int] = None,
        last_trick_winner: int = 2,
        game_counter: int = 0,
    ) -> None:
        """Overwrite one slot with an explicit position (tests, replay import).

        ``hand0`` / ``hand1`` are 40-bit card bitmasks. ``stock`` is in stack
        layout: ``stock[0]`` is the briscola at the bottom (drawn last) and
        ``stock[-1]`` is drawn next. ``table_card=40`` means the table is
        empty. ``seen=None`` defaults to just the exposed briscola. The slot's
        RNG stream and base seed are not changed.
        """
        self._vec.set_state(
            int(env_index),
            int(hand0),
            int(hand1),
            [int(c) for c in stock],
            int(briscola_card),
            int(table_card),
            int(leader),
            int(points0),
            int(points1),
            int(tricks_done),
            None if seen is None else int(seen),
            int(last_trick_winner),
            int(game_counter),
        )


def sample_games(
    n: int, seed: int = 0, policy: str = "random"
) -> Tuple[np.ndarray, np.ndarray]:
    """Play ``n`` full games in Rust with a built-in policy.

    Returns ``(points uint16[n, 2], results uint8[n])`` where results are
    0 (seat 0 won), 1 (seat 1 won) or 2 (60-60 tie). ``policy`` is ``"random"``
    or ``"greedy"``.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    if policy not in ("random", "greedy"):
        raise ValueError(f"policy must be 'random' or 'greedy', got {policy!r}")
    seed = _as_u64(seed, "seed")
    return _ext.sample_games(int(n), seed, policy)
