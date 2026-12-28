"""Batched self-play driver over ``VecBriscola``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .obs import NUM_CARDS, OBS_DIM
from .vec_env import Step, VecBriscola

#: A batched policy: called as ``policy(obs[k, obs_dim], mask[k, 40], next_seat[k])``
#: for the subset of envs where its seat is to act, and must return ``k`` card ids.
BatchedPolicy = Callable[[np.ndarray, np.ndarray, np.ndarray], Any]


@dataclass
class Trajectory:
    """Per-decision rollout of ``n`` envs over ``T`` decisions.

    All arrays have leading dimension ``T`` (decision index) and second
    dimension ``n`` (env slot). ``obs[t]`` / ``mask[t]`` / ``next_seat[t]``
    describe the state *before* decision ``t``; ``action[t]`` is the card
    played in that state; ``rewards[t]`` / ``done[t]`` / ``points[t]`` /
    ``trick_winner[t]`` are the outputs of the step caused by that action.
    ``final_obs`` / ``final_mask`` / ``final_next_seat`` describe the state
    after the last step (the next decision, for bootstrapping).
    """

    obs: np.ndarray            # float32 [T, n, obs_dim]
    mask: np.ndarray           # bool [T, n, 40]
    next_seat: np.ndarray      # uint8 [T, n]  seat that acted at decision t
    action: np.ndarray         # int64 [T, n]
    rewards: np.ndarray        # float32 [T, n, 2]  per-seat rewards from each step (mode-dependent)
    done: np.ndarray           # bool [T, n]
    points: np.ndarray         # uint16 [T, n, 2]
    trick_winner: np.ndarray   # uint8 [T, n]  0/1 or 2 if the trick is still open
    final_obs: np.ndarray      # float32 [n, obs_dim]
    final_mask: np.ndarray     # bool [n, 40]
    final_next_seat: np.ndarray  # uint8 [n]

    def for_seat(self, seat: int) -> Dict[str, np.ndarray]:
        """Decisions made by ``seat`` as flat arrays (row-major in t, env).

        Returns a dict with ``t`` (decision index), ``env`` (slot index),
        ``obs``, ``mask``, ``action``, ``rewards`` (per-seat [2] rewards of
        that step), ``done`` and ``points``. Note that the terminal reward of a
        game is attached to the step that ended it, which may be a decision of
        the *other* seat; use ``rewards``/``done`` on the full trajectory if you
        need exactly one reward per game.
        """
        if seat not in (0, 1):
            raise ValueError(f"seat must be 0 or 1, got {seat!r}")
        t_idx, e_idx = np.nonzero(self.next_seat == seat)
        return {
            "t": t_idx,
            "env": e_idx,
            "obs": self.obs[t_idx, e_idx],
            "mask": self.mask[t_idx, e_idx],
            "action": self.action[t_idx, e_idx],
            "rewards": self.rewards[t_idx, e_idx],
            "done": self.done[t_idx, e_idx],
            "points": self.points[t_idx, e_idx],
        }


class SelfPlayEnv:
    """Drive a ``VecBriscola`` with one batched policy callable per seat.

    ``policy0`` and ``policy1`` are called on the subset of env slots where
    seat 0 / seat 1 is to act, with ``(obs, mask, next_seat)`` sliced to that
    subset, and must return one card id per row.
    """

    def __init__(
        self,
        num_envs: int,
        seed: int = 0,
        reward: str = "win",
        auto_reset: bool = True,
    ) -> None:
        if not auto_reset:
            # Trajectory collection relies on finished slots being re-dealt
            # automatically so that every step has a seat to act in every slot.
            raise ValueError("SelfPlayEnv requires auto_reset=True")
        self.vec = VecBriscola(num_envs, seed=seed, reward=reward, auto_reset=True)
        self._last: Optional[Step] = None

    @property
    def num_envs(self) -> int:
        return self.vec.num_envs

    def collect(
        self,
        policy0: BatchedPolicy,
        policy1: BatchedPolicy,
        steps: int = 40,
        reset: bool = True,
        seeds: Optional[Sequence[int]] = None,
    ) -> Trajectory:
        """Run ``steps`` batched decisions and return the full trajectory.

        ``steps=40`` covers exactly one game per slot (a game has 40 decisions).
        With ``reset=True`` (default) the batch is re-dealt first. With
        ``reset=False`` collection continues from the previous ``collect`` call.
        """
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or int(steps) < 0:
            raise ValueError(f"steps must be a non-negative integer, got {steps!r}")
        T = int(steps)
        if reset:
            step = self.vec.reset(seeds)
        else:
            if self._last is None:
                raise ValueError("reset=False requires a previous collect(reset=True) call")
            step = self._last
        n = self.num_envs
        obs_dim = self.vec.obs_dim

        obs = np.empty((T, n, obs_dim), dtype=np.float32)
        mask = np.empty((T, n, NUM_CARDS), dtype=bool)
        next_seat = np.empty((T, n), dtype=np.uint8)
        action = np.empty((T, n), dtype=np.int64)
        rewards = np.empty((T, n, 2), dtype=np.float32)
        done = np.empty((T, n), dtype=bool)
        points = np.empty((T, n, 2), dtype=np.uint16)
        trick_winner = np.empty((T, n), dtype=np.uint8)
        actions_buf = np.empty(n, dtype=np.int64)
        policies = (policy0, policy1)

        for t in range(T):
            seat_t = step.next_seat
            if (seat_t > 1).any():
                bad = int(np.flatnonzero(seat_t > 1)[0])
                raise ValueError(
                    f"env {bad} has no seat to act (game finished); collect fewer steps "
                    "or use reset=True"
                )
            obs_t = step.obs
            mask_t = step.mask
            obs[t] = obs_t
            mask[t] = mask_t
            next_seat[t] = seat_t
            for s in (0, 1):
                idx = np.flatnonzero(seat_t == s)
                if idx.size == 0:
                    continue
                out = policies[s](obs_t[idx], mask_t[idx], seat_t[idx])
                a = np.asarray(out, dtype=np.int64).reshape(-1)
                if a.shape[0] != idx.size:
                    raise ValueError(
                        f"policy{s} returned {a.shape[0]} actions for {idx.size} envs"
                    )
                actions_buf[idx] = a
            action[t] = actions_buf
            step = self.vec.step(actions_buf)
            rewards[t] = step.rewards
            done[t] = step.done
            points[t] = step.points
            trick_winner[t] = step.trick_winner

        self._last = step
        return Trajectory(
            obs=obs,
            mask=mask,
            next_seat=next_seat,
            action=action,
            rewards=rewards,
            done=done,
            points=points,
            trick_winner=trick_winner,
            final_obs=step.obs.copy(),
            final_mask=step.mask.copy(),
            final_next_seat=step.next_seat.copy(),
        )
