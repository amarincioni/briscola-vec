#!/usr/bin/env python3
"""Tiny random/greedy self-play example for briscola_vec.

Run from the repository root after installing the package
(``pip install -e .`` or ``maturin develop --release``)::

    python examples/random_selfplay.py
"""

from __future__ import annotations

import numpy as np

from briscola_vec import GreedyPolicy, RandomPolicy, SelfPlayEnv, sample_games


def main() -> None:
    num_envs = 64
    steps = 80  # 2 full games per slot (a game is 40 decisions)

    env = SelfPlayEnv(num_envs=num_envs, seed=0, reward="win")
    traj = env.collect(
        policy0=GreedyPolicy(),
        policy1=RandomPolicy(seed=0),
        steps=steps,
    )

    print(f"collected {steps} decisions x {num_envs} envs = {steps * num_envs:,} decisions")
    print(f"  obs   : {traj.obs.shape} {traj.obs.dtype}")
    print(f"  mask  : {traj.mask.shape} {traj.mask.dtype}")
    print(f"  action: {traj.action.shape} {traj.action.dtype}")

    done_t, done_env = np.nonzero(traj.done)
    final_points = traj.points[done_t, done_env]
    final_rewards = traj.rewards[done_t, done_env]
    n_games = len(done_t)
    print(f"finished games: {n_games} ({n_games / num_envs:.1f} per slot)")
    seat0_wins = int((final_rewards[:, 0] > 0).sum())
    seat1_wins = int((final_rewards[:, 0] < 0).sum())
    ties = n_games - seat0_wins - seat1_wins
    print(f"seat 0 (greedy) wins: {seat0_wins}, seat 1 (random) wins: {seat1_wins}, ties: {ties}")
    print(f"mean points per finished game: {final_points.mean(axis=0).round(1).tolist()}")

    # Direct Rust fast path: complete games without any Python loop.
    points, results = sample_games(20_000, seed=1, policy="greedy")
    print(
        "sample_games(20000, seed=1, policy='greedy'): "
        f"mean points {points.mean(axis=0).round(1).tolist()}, "
        f"seat 0 win rate {(results == 0).mean():.3f}, ties {(results == 2).mean():.3f}"
    )


if __name__ == "__main__":
    main()
