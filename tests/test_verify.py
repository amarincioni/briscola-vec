"""Statistical and randomized checks behind the rule audit (scripts/verify_rules.py).

These complement the deterministic rule tests with:

* a chi-square shuffle-uniformity test (briscola position, first drawn card,
  opening-hand membership, starting leader) over 10,240 deals,
* a randomized hidden-information leakage fuzz over consistent public states,
* random single-trick positions driven through the real engine and compared
  with an independent implementation of the trick rule.
"""

from __future__ import annotations

import numpy as np

import reference
from briscola_vec import VecBriscola
from briscola_vec.obs import OFF_BRISCOLA_CARD, OFF_HAND, OFF_SEEN
from helpers import (
    NONE_CARD,
    NO_SEAT,
    expected_obs_from_reference,
    mask,
    onehot_to_bits,
    random_consistent_state,
)

_RANK_POINTS = [11, 10, 4, 3, 2, 0, 0, 0, 0, 0]


def _chi2(observed: np.ndarray, expected: float) -> float:
    obs = observed.astype(np.float64)
    return float((((obs - expected) ** 2) / expected).sum())


def test_shuffle_uniformity_chi_square_over_10240_deals():
    rounds, bn = 10, 1024
    bris = np.zeros(40, dtype=np.int64)
    first_draw = np.zeros(40, dtype=np.int64)
    leaders = np.zeros(2, dtype=np.int64)
    hand0_counts = np.zeros(40, dtype=np.int64)
    hand1_counts = np.zeros(40, dtype=np.int64)
    deals = 0
    for r in range(rounds):
        v = VecBriscola(bn, seed=5000 + r, auto_reset=False)
        v.reset(seeds=list(range(r * bn, (r + 1) * bn)))
        f = v.full_state()
        sl = f["stock_len"].astype(np.int64)
        so = f["stock_order"].astype(np.int64)
        idx = np.arange(bn)
        bris_col = f["briscola_card"].astype(np.int64)

        # Structural rules of the deal: 34-card stock, briscola at the bottom
        # (last card drawn) and never the first card drawn.
        assert np.all(sl == 34)
        assert np.all(so[idx, sl - 1] == bris_col)
        assert np.all(so[idx, 0] != bris_col)

        # Every deal is a permutation of the 40 cards (3 + 3 dealt, 34 stock).
        hand_bits = onehot_to_bits(f["hands"])
        for i in range(0, bn, 64):
            held = int(hand_bits[i, 0]) | int(hand_bits[i, 1])
            stock_cards = [int(c) for c in so[i, :34]]
            all_cards = [c for c in range(40) if (held >> c) & 1] + stock_cards
            assert sorted(all_cards) == list(range(40))
            assert sum(_RANK_POINTS[c % 10] for c in all_cards) == 120
            assert (int(hand_bits[i, 0]) & int(hand_bits[i, 1])) == 0

        bris += np.bincount(bris_col, minlength=40)
        first_draw += np.bincount(so[idx, 0], minlength=40)
        leaders += np.bincount(f["next_seat"].astype(np.int64), minlength=2)
        hand0_counts += f["hands"][:, 0, :].sum(axis=0).astype(np.int64)
        hand1_counts += f["hands"][:, 1, :].sum(axis=0).astype(np.int64)
        deals += bn
    assert deals == 10240
    # chi-square with df=39 has mean 39 and sd 8.8; threshold 100 is ~7 sigma.
    assert _chi2(bris, deals / 40.0) < 100.0
    assert _chi2(first_draw, deals / 40.0) < 100.0
    assert _chi2(hand0_counts, deals * 3 / 40.0) < 100.0
    assert _chi2(hand1_counts, deals * 3 / 40.0) < 100.0
    # Starting leader ~ 50/50 (chi-square df=1, threshold 25).
    assert _chi2(leaders, deals / 2.0) < 25.0


def test_random_public_state_leakage_fuzz_80_trials():
    rng = np.random.default_rng(777)
    for _ in range(80):
        st = random_consistent_state(rng)
        seat = st["seat"]
        h0_a = st["own"] if seat == 0 else st["opp_a"]
        h1_a = st["opp_a"] if seat == 0 else st["own"]
        h0_b = st["own"] if seat == 0 else st["opp_b"]
        h1_b = st["opp_b"] if seat == 0 else st["own"]
        table_raw = NONE_CARD if st["table"] is None else st["table"]

        vec = VecBriscola(2, seed=0, auto_reset=False)
        vec.set_state(
            0, mask(h0_a), mask(h1_a), st["stock_a"], st["briscola"], table_raw,
            st["leader"], st["points"][0], st["points"][1], st["tricks_done"], seen=st["seen"],
        )
        vec.set_state(
            1, mask(h0_b), mask(h1_b), st["stock_b"], st["briscola"], table_raw,
            st["leader"], st["points"][0], st["points"][1], st["tricks_done"], seen=st["seen"],
        )
        obs, mrow, sea = vec.observe()
        fs = vec.full_state()
        hidden_seat = 1 - seat
        # Hidden information genuinely differs between the two completions...
        assert not np.array_equal(fs["hands"][0, hidden_seat], fs["hands"][1, hidden_seat])
        assert not np.array_equal(fs["stock_order"][0], fs["stock_order"][1])
        # ...yet the policy observation and mask are byte-identical.
        assert obs[0].tobytes() == obs[1].tobytes()
        assert np.array_equal(mrow[0], mrow[1])
        assert sea[0] == sea[1] == seat
        # And the observation is exactly the reference's public-fields encoding.
        ref = reference.make_custom_state(
            h0_a, h1_a, st["stock_a"], briscola_card=st["briscola"], leader=st["leader"],
            table_card=st["table"], points=list(st["points"]), tricks_done=st["tricks_done"],
        )
        ref.touched = st["seen_cards"]
        assert np.array_equal(obs[0], expected_obs_from_reference(ref))
        # Structural checks on the observation blocks.
        assert np.array_equal(obs[0, OFF_HAND:OFF_HAND + 40] > 0.5, mrow[0])
        seen_bits = onehot_to_bits(obs[0, OFF_SEEN:OFF_SEEN + 40])
        assert int(seen_bits) == st["seen"]
        assert obs[0, OFF_BRISCOLA_CARD + st["briscola"]] == 1.0  # briscola still in stock (tricks_done <= 16)


def _independent_follower_wins(led: int, follow: int, trump: int) -> bool:
    led_trump = led // 10 == trump
    follow_trump = follow // 10 == trump
    if led_trump or follow_trump:
        if led_trump and follow_trump:
            return follow % 10 < led % 10
        return follow_trump
    if follow // 10 == led // 10:
        return follow % 10 < led % 10
    return False


def test_random_single_trick_positions_through_the_engine():
    rng = np.random.default_rng(2024)
    for _ in range(120):
        cards = [int(c) for c in rng.choice(40, size=6, replace=False)]
        led, follow, filler = cards[0], cards[1], cards[2:6]
        trump = int(rng.integers(4))
        briscola_card = trump * 10 + int(rng.integers(10))
        leader = int(rng.integers(2))
        if leader == 0:
            hand0, hand1 = [led] + filler[:2], [follow] + filler[2:4]
        else:
            hand0, hand1 = [follow] + filler[:2], [led] + filler[2:4]
        follower_wins = _independent_follower_wins(led, follow, trump)
        expected_winner = (1 - leader) if follower_wins else leader
        pts = _RANK_POINTS[led % 10] + _RANK_POINTS[follow % 10]
        expected_points = (pts, 0) if expected_winner == 0 else (0, pts)

        vec = VecBriscola(1, seed=0, reward="win", auto_reset=False)
        vec.set_state(0, mask(hand0), mask(hand1), [], briscola_card, NONE_CARD, leader, 0, 0, 19)
        # Leader's play leaves the trick open and passes the turn to the follower.
        o1 = vec.step(np.array([led], dtype=np.int64))
        assert int(o1.next_seat[0]) == 1 - leader
        assert int(o1.trick_winner[0]) == NO_SEAT and not bool(o1.done[0])
        assert tuple(int(x) for x in o1.points[0]) == (0, 0)
        # Follower's play resolves the trick and ends the game (trick 20).
        o2 = vec.step(np.array([follow], dtype=np.int64))
        assert int(o2.trick_winner[0]) == expected_winner
        assert tuple(int(x) for x in o2.points[0]) == expected_points
        assert bool(o2.done[0]) and int(o2.next_seat[0]) == NO_SEAT
        fs = vec.full_state()
        expected_result = 2 if pts == 0 else expected_winner
        assert int(fs["result"][0]) == expected_result
        expected_reward = [1.0, -1.0] if expected_result == 0 else ([-1.0, 1.0] if expected_result == 1 else [0.0, 0.0])
        assert o2.rewards[0].tolist() == expected_reward
