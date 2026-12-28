"""Fuzz / property tests: long random-legal runs never produce invalid state."""

from __future__ import annotations

import numpy as np
import pytest

from briscola_vec import VecBriscola, sample_games
from briscola_vec.obs import (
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
from helpers import popcount_u64


def _random_actions(mask, rng):
    scores = rng.random(mask.shape)
    scores[~mask] = -1.0
    return scores.argmax(axis=1).astype(np.int64)


def _check_full_state(fs, n):
    """Bit-level invariants of the internal state (auto_reset=True batch)."""
    hands = fs["hands"]
    cards = np.arange(40)
    hand_bits = (
        hands.astype(np.uint64) * (np.uint64(1) << cards.astype(np.uint64))[None, None, :]
    ).sum(axis=2)
    assert np.all((hand_bits[:, 0] & hand_bits[:, 1]) == 0), "hands overlap"
    assert not np.any(hands[:, 0] & hands[:, 1])

    stock_len = fs["stock_len"].astype(np.int64)
    td = fs["tricks_done"].astype(np.int64)
    assert np.all(stock_len == 34 - 2 * np.minimum(td, 17)), "stock length rule violated"
    assert np.all((td >= 0) & (td <= 20))

    briscola = fs["briscola_card"].astype(np.int64)
    table = fs["table_card"].astype(np.int64)
    next_seat = fs["next_seat"].astype(np.int64)
    assert np.all(next_seat <= 1)
    assert np.all(table <= 40)

    seen = fs["seen_mask"]
    stock_mask = fs["stock_mask"]
    # briscola is always public
    assert np.all(((seen >> briscola.astype(np.uint64)) & np.uint64(1)) == 1)

    for i in range(n):
        so = fs["stock_order"][i, : stock_len[i]].astype(np.int64)
        assert len(set(so.tolist())) == stock_len[i], "duplicate card in stock"
        if stock_len[i] > 0:
            # briscola sits at the bottom of the stack = last card drawn
            assert so[-1] == briscola[i]
            assert int(stock_mask[i]) == sum(1 << int(c) for c in so)
        else:
            assert int(stock_mask[i]) == 0
        seen_i = int(seen[i])
        # briscola lives either in the stock or in a hand (never in the played pile twice)
        h0 = int(hand_bits[i, 0])
        h1 = int(hand_bits[i, 1])
        s_mask = int(stock_mask[i])
        overlap = ((seen_i >> briscola[i]) & 1) * (
            ((s_mask | h0 | h1) >> briscola[i]) & 1
        )
        total = bin(seen_i).count("1") + bin(h0).count("1") + bin(h1).count("1") + bin(s_mask).count("1") - overlap
        assert total == 40, f"card conservation failed for env {i}: {total}"
        # seen (minus briscola) is disjoint from hands and stock
        assert (seen_i & ~(1 << briscola[i])) & (h0 | h1 | s_mask) == 0
        # hand sizes follow the trick schedule: 3,3 until trick 17 done, then 2,2 @18, 1,1 @19
        base = 3 - max(0, td[i] - 17) if td[i] < 20 else 0
        if next_seat[i] < 2 and table[i] == 40:
            # leading a new trick: both have `base` cards
            assert bin(h0).count("1") == base and bin(h1).count("1") == base, (i, td[i], base)
        elif next_seat[i] < 2:
            # follower to play: leader (table owner) has base - 1 cards
            assert bin(h0).count("1") + bin(h1).count("1") == 2 * base - 1
        # points stay in range
        assert int(fs["points"][i].sum()) <= 120


def test_long_random_legal_play_keeps_all_invariants():
    n = 64
    steps = 1500
    vec = VecBriscola(n, seed=2026, reward="margin", auto_reset=True)
    step = vec.reset()
    rng = np.random.default_rng(123)
    total_done = 0
    idx = np.arange(n)
    for t in range(steps):
        actions = _random_actions(step.mask, rng)
        step = vec.step(actions)
        fs = vec.full_state()

        # ---- Step-level observation / mask invariants (vectorized) ----
        obs = step.obs
        assert np.all(np.isfinite(obs)) and np.all((obs >= 0.0) & (obs <= 1.0))
        hand_b = obs[:, OFF_HAND:OFF_HAND + 40]
        table_b = obs[:, OFF_TABLE:OFF_TABLE + 40]
        seen_b = obs[:, OFF_SEEN:OFF_SEEN + 40]
        suit_b = obs[:, OFF_BRISCOLA_SUIT:OFF_BRISCOLA_SUIT + 4]
        exposed_b = obs[:, OFF_BRISCOLA_CARD:OFF_BRISCOLA_CARD + 40]
        assert np.all(np.isin(hand_b, [0.0, 1.0]))
        assert np.all(hand_b.sum(axis=1) == step.mask.sum(axis=1))
        assert np.array_equal(hand_b > 0.5, step.mask)
        assert np.all((step.mask.sum(axis=1) >= 1) & (step.mask.sum(axis=1) <= 3))
        assert np.all(table_b.sum(axis=1) == 1.0 - obs[:, OFF_IS_LEADER])
        assert np.all(np.isin(table_b, [0.0, 1.0]))
        assert np.all(seen_b.sum(axis=1) >= 1)
        assert np.all(suit_b.sum(axis=1) == 1.0)
        assert np.all(exposed_b.sum(axis=1) == (obs[:, OFF_STOCK_FRAC] > 0).astype(np.float32))
        assert np.all(exposed_b.sum(axis=1) <= 1.0)
        # briscola card one-hot lives within the seen block too
        briscola = fs["briscola_card"].astype(np.int64)
        assert np.all(seen_b[idx, briscola] == 1.0)
        assert np.all(np.argmax(suit_b, axis=1) == fs["briscola_suit"].astype(np.int64))
        exposed_cards = np.argmax(exposed_b, axis=1)
        has_exposed = exposed_b.sum(axis=1) > 0
        assert np.all(exposed_cards[has_exposed] == briscola[has_exposed])
        assert np.all((exposed_b == 0).all(axis=1) == (fs["stock_len"] == 0))

        # ---- State consistency between obs, step and full_state ----
        seat = step.next_seat.astype(np.int64)
        assert np.all((seat == 0) | (seat == 1))
        assert np.all(np.isin(step.trick_winner, [0, 1, 2]))
        assert np.all(step.rewards.sum(axis=1) == 0.0)
        assert np.all(step.rewards[~step.done] == 0.0)
        assert np.all((step.rewards >= -1.0) & (step.rewards <= 1.0))
        # obs scalars match the (possibly freshly dealt) full_state
        own_pts = fs["points"][idx, seat].astype(np.float32) / np.float32(120.0)
        opp_pts = fs["points"][idx, 1 - seat].astype(np.float32) / np.float32(120.0)
        assert np.array_equal(obs[:, OFF_OWN_POINTS], own_pts)
        assert np.array_equal(obs[:, OFF_OPP_POINTS], opp_pts)
        assert np.array_equal(
            obs[:, OFF_STOCK_FRAC], fs["stock_len"].astype(np.float32) / np.float32(34.0)
        )
        assert np.array_equal(
            obs[:, OFF_TRICK_FRAC],
            (fs["tricks_done"].astype(np.float32) + np.float32(1.0)) / np.float32(20.0),
        )
        assert np.array_equal(obs[:, OFF_IS_LEADER], (fs["table_card"] == 40).astype(np.float32))
        own_cards = fs["hands"][idx, seat].sum(axis=1).astype(np.float32) / np.float32(3.0)
        opp_cards = fs["hands"][idx, 1 - seat].sum(axis=1).astype(np.float32) / np.float32(3.0)
        assert np.array_equal(obs[:, OFF_OWN_HAND_SIZE], own_cards)
        assert np.array_equal(obs[:, OFF_OPP_HAND_SIZE], opp_cards)
        assert np.array_equal(hand_b > 0.5, fs["hands"][idx, seat])
        assert np.array_equal(step.mask, fs["hands"][idx, seat])
        assert np.array_equal(step.next_seat, fs["next_seat"])
        assert np.array_equal(step.points[~step.done], fs["points"][~step.done])
        total_done += int(step.done.sum())
        assert np.all(step.points[step.done].sum(axis=1) == 120)
        assert np.all(fs["points"][step.done].sum(axis=1) == 0)
        assert np.all(fs["tricks_done"][step.done] == 0)

        # ---- Heavy bit-level invariants every few steps ----
        if t % 10 == 0:
            _check_full_state(fs, n)

    assert total_done == n * (steps // 40)


@pytest.mark.parametrize("policy", ["random", "greedy"])
def test_sample_games_bulk_is_valid(policy):
    n = 20_000
    points, results = sample_games(n, seed=424242, policy=policy)
    assert points.shape == (n, 2) and results.shape == (n,)
    assert np.all(points.sum(axis=1) == 120)
    assert set(np.unique(results).tolist()) <= {0, 1, 2}
    assert np.all(results[points[:, 0] > points[:, 1]] == 0)
    assert np.all(results[points[:, 1] > points[:, 0]] == 1)
    assert np.all(points[results == 2] == 60)
    assert np.all(results >= 0) and np.all(results <= 2)


def test_auto_reset_many_games_per_slot():
    n = 16
    games = 30
    vec = VecBriscola(n, seed=7, reward="win", auto_reset=True)
    step = vec.reset()
    rng = np.random.default_rng(11)
    done_counts = np.zeros(n, dtype=int)
    for _ in range(40 * games):
        step = vec.step(_random_actions(step.mask, rng))
        done_counts += step.done.astype(int)
        assert np.all(step.rewards.sum(axis=1) == 0.0)
    assert np.all(done_counts == games)
    fs = vec.full_state()
    assert np.all(fs["game_counter"] == games)
    assert np.all(fs["tricks_done"] == 0)
    assert np.all(fs["points"].sum(axis=1) == 0)
