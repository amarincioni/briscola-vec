"""Cross-check the Rust engine against the pure-Python oracle.

Drives 50,000 full games (2,000,000 decisions) through both implementations
with identical seeds and identical action sequences chosen by the reference,
and compares after every single decision:

* the full 171-float policy observation (every offset, byte-exact float32)
* the legal mask
* points, trick winner, done, next seat, terminal rewards
* final result

It also checks that the Rust ``sample_games`` fast path matches the reference
for both built-in policies ("random" using the game RNG stream, and "greedy").
"""

from __future__ import annotations

import random

import numpy as np
import pytest

import reference
from briscola_vec import VecBriscola, sample_games
from briscola_vec.obs import (
    OBS_DIM,
    OFF_BRISCOLA_CARD,
    OFF_BRISCOLA_SUIT,
    OFF_HAND,
    OFF_IS_LEADER,
    OFF_OPP_HAND_SIZE,
    OFF_OPP_POINTS,
    OFF_OWN_HAND_SIZE,
    OFF_OWN_POINTS,
    OFF_SEEN,
    OFF_STOCK_FRAC,
    OFF_TABLE,
    OFF_TRICK_FRAC,
)
from helpers import (
    NO_SEAT,
    mask,
    onehot_to_bits,
    popcount_u64,
    reference_play_policy,
)

TOTAL_GAMES = 50_000
CHUNK = 1000
T = 40  # decisions per game
_CARDS = np.arange(40)
_NONE_CARD = 40


def _simulate_reference_chunk(seeds):
    """Play a chunk of full games with the reference; return per-step expectations."""
    n = len(seeds)
    exp = {
        "actions": np.zeros((T, n), dtype=np.int64),
        "seat": np.zeros((T, n), dtype=np.uint8),
        "hand": np.zeros((T, n), dtype=np.uint64),
        "opp_hand": np.zeros((T, n), dtype=np.uint64),
        "table": np.zeros((T, n), dtype=np.uint8),
        "seen": np.zeros((T, n), dtype=np.uint64),
        "points": np.zeros((T, n, 2), dtype=np.uint16),
        "tricks": np.zeros((T, n), dtype=np.uint8),
        "stock": np.zeros((T, n), dtype=np.uint8),
        "tw": np.zeros((T, n), dtype=np.uint8),
        "done": np.zeros((T, n), dtype=bool),
        "rewards": np.zeros((T, n, 2), dtype=np.float32),
        "seat_init": np.zeros(n, dtype=np.uint8),
        "hand_init": np.zeros(n, dtype=np.uint64),
        "seen_init": np.zeros(n, dtype=np.uint64),
        "briscola_card": np.zeros(n, dtype=np.uint8),
        "briscola_suit": np.zeros(n, dtype=np.uint8),
        "result": np.zeros(n, dtype=np.uint8),
    }
    for j, seed in enumerate(seeds):
        action_rng = random.Random(0xBEEF + j)
        st = reference.new_game(int(seed), env_index=j, game_counter=0)
        exp["seat_init"][j] = st.to_act
        exp["hand_init"][j] = mask(st.hands[st.to_act])
        exp["seen_init"][j] = mask(st.touched)
        exp["briscola_card"][j] = st.briscola_card
        exp["briscola_suit"][j] = st.briscola_suit
        for t in range(T):
            seat = st.to_act
            a = action_rng.choice(sorted(st.hands[seat]))
            exp["actions"][t, j] = a
            res = reference.step(st, a)  # reward_mode="win"
            assert res.done == (t == T - 1)
            exp["done"][t, j] = res.done
            exp["tw"][t, j] = NO_SEAT if res.trick_winner is None else res.trick_winner
            exp["points"][t, j] = res.points
            exp["rewards"][t, j] = res.rewards
            exp["tricks"][t, j] = st.tricks_done
            exp["stock"][t, j] = len(st.stock)
            exp["seen"][t, j] = mask(st.touched)
            if st.done:
                exp["seat"][t, j] = NO_SEAT
                exp["table"][t, j] = _NONE_CARD
            else:
                exp["seat"][t, j] = st.to_act
                exp["hand"][t, j] = mask(st.hands[st.to_act])
                exp["opp_hand"][t, j] = mask(st.hands[1 - st.to_act])
                exp["table"][t, j] = _NONE_CARD if st.table_card is None else st.table_card
        assert st.done and st.tricks_done == 20
        assert len(st.touched) == 40
        exp["result"][j] = reference.result_seat(tuple(st.points))
    return exp


def _expected_obs(exp, t):
    """Build the expected float32 [n, 171] observation from reference expectations."""
    n = exp["done"].shape[1]
    obs = np.zeros((n, OBS_DIM), dtype=np.float32)
    active = np.flatnonzero(~exp["done"][t])
    if active.size == 0:
        return obs
    me = exp["seat"][t, active].astype(np.int64)
    k = active.size
    rows = active

    def bits_to_onehot(bits):
        return ((bits[:, None] >> _CARDS[None, :].astype(np.uint64)) & 1).astype(np.float32)

    obs[rows[:, None], OFF_HAND + _CARDS[None, :]] = bits_to_onehot(exp["hand"][t, active])
    table_vals = exp["table"][t, active].astype(np.int64)
    has_table = table_vals != _NONE_CARD
    obs[rows[has_table], OFF_TABLE + table_vals[has_table]] = 1.0
    obs[rows[:, None], OFF_SEEN + _CARDS[None, :]] = bits_to_onehot(exp["seen"][t, active])
    obs[rows, OFF_BRISCOLA_SUIT + exp["briscola_suit"][active].astype(np.int64)] = 1.0
    exposed = np.where(
        exp["stock"][t, active] > 0,
        np.left_shift(np.uint64(1), exp["briscola_card"][active].astype(np.uint64)),
        np.uint64(0),
    )
    obs[rows[:, None], OFF_BRISCOLA_CARD + _CARDS[None, :]] = bits_to_onehot(exposed)

    p = exp["points"][t, active].astype(np.float32)
    ar = np.arange(k)
    obs[rows, OFF_OWN_POINTS] = p[ar, me] / np.float32(120.0)
    obs[rows, OFF_OPP_POINTS] = p[ar, 1 - me] / np.float32(120.0)
    obs[rows, OFF_STOCK_FRAC] = exp["stock"][t, active].astype(np.float32) / np.float32(34.0)
    obs[rows, OFF_TRICK_FRAC] = (
        exp["tricks"][t, active].astype(np.float32) + np.float32(1.0)
    ) / np.float32(20.0)
    obs[rows, OFF_IS_LEADER] = (exp["table"][t, active] == _NONE_CARD).astype(np.float32)
    obs[rows, OFF_OWN_HAND_SIZE] = (
        popcount_u64(exp["hand"][t, active]).astype(np.float32) / np.float32(3.0)
    )
    obs[rows, OFF_OPP_HAND_SIZE] = (
        popcount_u64(exp["opp_hand"][t, active]).astype(np.float32) / np.float32(3.0)
    )
    return obs


def _check_chunk(seeds, exp):
    n = len(seeds)
    vec = VecBriscola(n, seed=0, reward="win", auto_reset=False)
    out = vec.reset(seeds=[int(s) for s in seeds])
    # Initial deal: acting seat, hand mask, seen = {briscola}, points 0, trick open.
    assert np.array_equal(out.next_seat, exp["seat_init"])
    assert np.array_equal(onehot_to_bits(out.mask), exp["hand_init"])
    assert np.array_equal(onehot_to_bits(out.obs[:, OFF_HAND:OFF_HAND + 40]), exp["hand_init"])
    assert np.array_equal(onehot_to_bits(out.obs[:, OFF_SEEN:OFF_SEEN + 40]), exp["seen_init"])
    assert not out.done.any()
    assert np.all(out.points == 0) and np.all(out.trick_winner == NO_SEAT)
    assert np.all(out.rewards == 0.0)
    assert np.all(out.obs[:, OFF_TABLE:OFF_TABLE + 40] == 0.0)
    assert np.all(out.obs[:, OFF_IS_LEADER] == 1.0)

    for t in range(T):
        out = vec.step(exp["actions"][t])
        assert np.array_equal(out.done, exp["done"][t]), f"done mismatch at step {t}"
        assert np.array_equal(out.next_seat, exp["seat"][t]), f"seat mismatch at step {t}"
        assert np.array_equal(out.points, exp["points"][t]), f"points mismatch at step {t}"
        assert np.array_equal(out.trick_winner, exp["tw"][t]), f"trick winner mismatch at step {t}"
        assert np.array_equal(onehot_to_bits(out.mask), exp["hand"][t]), f"mask mismatch at step {t}"
        assert np.array_equal(out.rewards, exp["rewards"][t]), f"rewards mismatch at step {t}"
        # Full observation, byte-exact against the reference-derived expectation.
        expected = _expected_obs(exp, t)
        assert np.array_equal(out.obs, expected), f"obs mismatch at step {t}"
        assert np.array_equal(out.obs[:, OFF_HAND:OFF_HAND + 40] > 0.5, out.mask)

    fs = vec.full_state()
    assert np.all(fs["done"])
    assert np.array_equal(fs["result"], exp["result"])
    assert np.all(fs["points"].sum(axis=1) == 120)
    assert np.all(out.points.sum(axis=1) == 120)
    assert np.all(out.obs == 0.0) and np.all(out.mask == 0)


def _chunks(start, total, chunk):
    g = start
    while g < start + total:
        size = min(chunk, start + total - g)
        yield g, list(range(g, g + size))
        g += size


def test_rust_matches_reference_over_50k_full_games():
    total = TOTAL_GAMES
    assert total >= 50_000
    games = 0
    decisions = 0
    for start, seeds in _chunks(0, total, CHUNK):
        exp = _simulate_reference_chunk(seeds)
        _check_chunk(seeds, exp)
        games += len(seeds)
        decisions += len(seeds) * T
    assert games == total == 50_000
    assert decisions == 2_000_000


@pytest.mark.parametrize("policy", ["greedy", "random"])
def test_sample_games_matches_reference_policy(policy):
    n = 400
    seed = 987_654_321
    points, results = sample_games(n, seed, policy)
    for g in range(n):
        # sample_games deals game g to game_seed(seed, 0, g).
        st, actions = reference_play_policy(seed, policy, env_index=0, game_counter=g)
        assert len(actions) == 40
        assert tuple(int(x) for x in points[g]) == tuple(st.points), f"game {g}"
        expected_result = reference.result_seat(tuple(st.points))
        assert int(results[g]) == expected_result, f"game {g}"


def test_sample_games_rejects_bad_arguments():
    with pytest.raises(ValueError):
        sample_games(10, 0, "nope")
    with pytest.raises(ValueError):
        sample_games(-1, 0, "random")
