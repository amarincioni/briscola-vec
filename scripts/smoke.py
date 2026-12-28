#!/usr/bin/env python3
"""Small end-to-end smoke script (no pytest needed).

Checks that the compiled extension imports, that batch stepping is
deterministic, that a few games agree with the pure-Python reference, that the
Game facade round-trips through JSON, and that the sample_games fast path
conserves points. Exits non-zero on failure.

    python scripts/smoke.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import reference  # noqa: E402
from briscola_vec import Game, SelfPlayEnv, VecBriscola, sample_games  # noqa: E402
from briscola_vec.policies import GreedyPolicy, greedy_from_obs  # noqa: E402


def main() -> int:
    # 1) Batched engine: determinism + auto-reset sanity.
    a = VecBriscola(8, seed=123)
    b = VecBriscola(8, seed=123)
    sa, sb = a.reset(), b.reset()
    dones = 0
    for _ in range(80):
        actions = sa.mask.argmax(axis=1)  # arbitrary legal card per slot
        sa = a.step(actions)
        sb = b.step(actions)
        assert np.array_equal(sa.obs, sb.obs) and np.array_equal(sa.points, sb.points)
        assert np.allclose(sa.rewards.sum(axis=1), 0.0)
        dones += int(sa.done.sum())
    assert dones == 16, dones  # 8 envs x 2 games in 80 decisions
    print("[ok] VecBriscola deterministic over 80 batched steps, 16 games finished")

    # 2) Reference agreement for 25 full random-legal games.
    for seed in range(25):
        ref = reference.new_game(seed)
        vec = VecBriscola(1, seed=0, auto_reset=False)
        vec.reset(seeds=[seed])
        rng = random.Random(seed)
        while not ref.done:
            card = rng.choice(sorted(ref.hands[ref.to_act]))
            res = reference.step(ref, card)
            out = vec.step(np.array([card], dtype=np.int64))
            assert tuple(int(x) for x in out.points[0]) == tuple(res.points)
            assert bool(out.done[0]) == res.done
            assert int(out.trick_winner[0]) == (2 if res.trick_winner is None else res.trick_winner)
        assert tuple(int(x) for x in out.points[0]) == tuple(ref.points)
    print("[ok] 25 full games match the pure-Python reference")

    # 3) SelfPlayEnv + greedy policy consistency.
    env = SelfPlayEnv(32, seed=7)
    traj = env.collect(GreedyPolicy(), GreedyPolicy(), steps=40)
    assert traj.done[-1].all() and not traj.done[:-1].any()
    step = env.vec.reset()
    assert np.array_equal(env.vec.greedy_actions(), greedy_from_obs(step.obs, step.mask))
    print("[ok] SelfPlayEnv trajectory of 32 x 40 decisions; greedy policy matches Rust")

    # 4) Non-RL Game facade: JSON round-trip mid-game, identical continuation.
    game = Game(seed=0)
    rng = random.Random(1)
    for _ in range(21):
        game.play(rng.choice(game.legal_moves))
    restored = Game.from_dict(json.loads(json.dumps(game.to_dict())))
    assert restored.position == game.position and restored.history == game.history
    rng2 = random.Random(99)
    while not game.is_over:
        move = rng2.choice(game.legal_moves)
        assert game.play(move) == restored.play(move)
    assert game.scores == restored.scores and sum(game.scores) == 120
    print(f"[ok] Game JSON round-trip; final score {game.scores}, winner {game.winner}")

    # 5) sample_games fast path.
    pts, res = sample_games(2000, seed=5, policy="random")
    assert np.all(pts.sum(axis=1) == 120)
    assert np.all(res[pts[:, 0] > pts[:, 1]] == 0)
    assert np.all(res[pts[:, 1] > pts[:, 0]] == 1)
    print(f"[ok] sample_games(2000): ties={int((res == 2).sum())}, points conserved")

    print("smoke OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
