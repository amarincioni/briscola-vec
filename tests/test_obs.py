"""Observation encoding tests: exact layout, values, and zero leakage."""

from __future__ import annotations

import random

import numpy as np
import pytest

import reference
from briscola_vec import OBS_DIM, OBS_VERSION, LAYOUT, VecBriscola, describe_layout, layout_dict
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
from helpers import NONE_CARD, expected_obs_from_reference, mask


def test_layout_constants_are_contiguous_and_documented():
    assert OBS_VERSION == 1
    assert OBS_DIM == 171
    pos = 0
    for name, start, size, desc in LAYOUT:
        assert start == pos, f"{name} starts at {start}, expected {pos}"
        assert size > 0 and desc
        pos += size
    assert pos == OBS_DIM
    # Spot-check the offsets used throughout the docs and tests.
    assert (OFF_HAND, OFF_TABLE, OFF_SEEN, OFF_BRISCOLA_SUIT, OFF_BRISCOLA_CARD) == (0, 40, 80, 120, 124)
    assert (OFF_OWN_POINTS, OFF_OPP_POINTS, OFF_STOCK_FRAC, OFF_TRICK_FRAC, OFF_IS_LEADER) == (164, 165, 166, 167, 168)
    assert (OFF_OWN_HAND_SIZE, OFF_OPP_HAND_SIZE) == (169, 170)
    text = describe_layout()
    assert "own_hand" in text and "v1" in text and "171" in text
    d = layout_dict()
    assert isinstance(d, list) and len(d) == len(LAYOUT) and d[0]["name"] == "own_hand"


@pytest.mark.parametrize("seed", [0, 1, 7, 123, 999_999])
def test_obs_matches_reference_at_every_offset_and_step(seed):
    ref = reference.new_game(seed, env_index=0, game_counter=0)
    vec = VecBriscola(1, seed=0, auto_reset=False)
    vec.reset(seeds=[seed])
    obs, mask_out, seat = vec.observe()
    rng = random.Random(seed + 1)
    for _ in range(40):
        # State before the decision (obtained through observe()).
        assert int(seat[0]) == ref.to_act
        expected = expected_obs_from_reference(ref)
        assert np.array_equal(obs[0], expected)
        hand_mask = np.zeros(40, dtype=bool)
        hand_mask[ref.hands[ref.to_act]] = True
        assert np.array_equal(mask_out[0], hand_mask)
        # State after the decision (from step()).
        a = reference.random_action(ref, rng)
        reference.step(ref, a)
        out = vec.step(np.array([a], dtype=np.int64))
        assert np.array_equal(out.obs[0], expected_obs_from_reference(ref))
        obs, mask_out, seat = (out.obs, out.mask, out.next_seat)
    assert ref.done
    # Terminal state without auto-reset: zero obs and mask, no acting seat.
    assert np.array_equal(out.obs[0], np.zeros(OBS_DIM, dtype=np.float32))
    assert not out.mask[0].any() and int(out.next_seat[0]) == 2
    assert int(vec.observe()[2][0]) == 2


def _leak_states():
    """Two positions with identical public information and differing hidden info.

    Public: acting seat (leader) hand, empty table, briscola 20 (A Spade),
    seen = {briscola} + cards 0..9, points (30, 40), 5 completed tricks,
    stock_len 24, leader 0. Hidden: opponent hand and the stock order differ.
    """
    briscola = 20
    own = [29, 34, 35]
    seen_extra = list(range(10))
    taken = set(own) | set(seen_extra) | {briscola}
    pool = [c for c in range(40) if c not in taken]
    assert len(pool) == 26
    opp_a, opp_b = pool[:3], pool[-3:]
    stock_a = [briscola] + pool[3:]  # 24 cards, briscola at the bottom
    stock_b = [briscola] + list(reversed(pool[:-3]))  # 24 cards, different order
    assert opp_a != opp_b and stock_a != stock_b
    seen = mask(seen_extra) | (1 << briscola)
    return {
        "briscola": briscola,
        "own": own,
        "seen": seen,
        "states": [
            (opp_a, stock_a),
            (opp_b, stock_b),
            (opp_b, stock_a),  # different opponent hand, identical stock order
            (opp_a, stock_b),  # identical opponent hand, different stock order
        ],
    }


def test_identical_public_info_gives_byte_identical_policy_observations():
    info = _leak_states()
    n = len(info["states"])
    vec = VecBriscola(n, seed=0, auto_reset=False)
    for i, (opp, stock) in enumerate(info["states"]):
        vec.set_state(
            i,
            mask(info["own"]),
            mask(opp),
            stock,
            info["briscola"],
            NONE_CARD,
            0,
            30,
            40,
            5,
            seen=info["seen"],
        )
    obs, mask_out, seat = vec.observe()
    # Hidden information really differs between the slots...
    fs = vec.full_state()
    assert not np.array_equal(fs["hands"][0, 1], fs["hands"][1, 1])
    assert not np.array_equal(fs["stock_order"][0], fs["stock_order"][1])
    # ...but every policy observation and mask is byte-identical.
    for i in range(1, n):
        assert obs[i].tobytes() == obs[0].tobytes()
        assert np.array_equal(mask_out[i], mask_out[0])
        assert seat[i] == seat[0]
    # And it equals the observation computed from the reference's public fields.
    ref = reference.make_custom_state(
        info["own"], info["states"][0][0], info["states"][0][1],
        briscola_card=info["briscola"], leader=0, points=[30, 40], tricks_done=5,
    )
    ref.touched = [c for c in range(40) if (info["seen"] >> c) & 1]
    assert np.array_equal(obs[0], expected_obs_from_reference(ref))


def test_obs_does_not_change_when_only_hidden_fields_change_after_a_step():
    # Craft two identical public states whose followers hold different hands
    # (same public info). Both play the same card id, so the public state after
    # the first play is identical; the follower's observation must match too.
    info = _leak_states()
    # Build "leader to play" positions from the leak states: acting seat's own
    # hand is in slot 0 for both, so swap the seats' roles.
    own = info["own"]
    states = info["states"]
    vec = VecBriscola(len(states), seed=0, auto_reset=False)
    for i, (opp, stock) in enumerate(states):
        vec.set_state(
            i, mask(own), mask(opp), stock, info["briscola"], NONE_CARD, 0,
            30, 40, 5, seen=info["seen"],
        )
    obs, _, _ = vec.observe()
    assert obs[0].tobytes() == obs[1].tobytes()
    # All four slots play the same lead card (id 29, in the leader's hand).
    out = vec.step(np.array([29, 29, 29, 29], dtype=np.int64))
    # After the lead, the public state is identical across slots (same table
    # card, same seen, points, stock_len...), while the follower's hand and the
    # remaining stock differ. The follower's policy observation only shows its
    # own hand (different), so compare obs of slots that share the opponent
    # hand: slot 0 vs slot 2? No: after the lead the follower IS the old
    # opponent. Slot 0 vs 2 share opp_b? states[0]=(opp_a, stock_a),
    # states[2]=(opp_b, stock_a): followers differ (opp_a vs opp_b) -> their
    # own-hand blocks must differ by exactly those bits, everything else equal.
    hands = vec.full_state()["hands"]
    public0 = None
    for i in range(4):
        assert int(out.next_seat[i]) == 1
        row = out.obs[i]
        # own_hand now shows the follower's hand (which differs across slots)...
        assert np.array_equal(row[OFF_HAND:OFF_HAND + 40] > 0.5, hands[i, 1])
        # ...while every public block is identical across all four slots,
        # including slots with different stock order and different opponent hand.
        public = np.concatenate([
            row[OFF_TABLE:OFF_TABLE + 40],
            row[OFF_SEEN:OFF_SEEN + 40],
            row[OFF_BRISCOLA_SUIT:OFF_BRISCOLA_CARD],
            row[OFF_BRISCOLA_CARD:OFF_OWN_POINTS],
            row[OFF_OWN_POINTS:],
        ])
        if public0 is None:
            public0 = public
        else:
            assert np.array_equal(public, public0), f"slot {i} public blocks differ"


def test_exposed_briscola_block_and_seen_after_briscola_is_drawn():
    briscola = 20  # A Spade
    hand0 = [29, 34, 35]
    hand1 = [11, 33, 36]
    stock = [briscola, 39]  # briscola at the bottom, 39 drawn first
    vec = VecBriscola(1, seed=0, auto_reset=False)
    vec.set_state(0, mask(hand0), mask(hand1), stock, briscola, NONE_CARD, 0, 0, 0, 16)
    obs, _, _ = vec.observe()
    assert obs[0, OFF_BRISCOLA_CARD + briscola] == 1.0
    assert obs[0, OFF_BRISCOLA_CARD:OFF_BRISCOLA_CARD + 40].sum() == 1.0
    assert obs[0, OFF_SEEN + briscola] == 1.0
    # Trick 17: seat 0 leads trump 29, seat 1 follows 11; seat 0 wins, draws 39
    # (exposed block still set right after the lead), then seat 1 draws the
    # briscola 20 last.
    out = vec.step(np.array([29], dtype=np.int64))
    assert out.obs[0, OFF_BRISCOLA_CARD + briscola] == 1.0
    out = vec.step(np.array([11], dtype=np.int64))
    assert not out.obs[0, OFF_BRISCOLA_CARD:OFF_BRISCOLA_CARD + 40].any()
    # seen keeps the briscola forever, plus both played cards.
    assert out.obs[0, OFF_SEEN + briscola] == 1.0
    assert out.obs[0, OFF_SEEN + 29] == 1.0 and out.obs[0, OFF_SEEN + 11] == 1.0
    assert out.obs[0, OFF_STOCK_FRAC] == 0.0
    # The briscola is now in seat 1's (the follower's) hand, and the observation
    # is from seat 0's perspective (seat 0 won, so seat 0 leads trick 18).
    fs = vec.full_state()
    assert fs["hands"][0, 1, briscola] and int(out.next_seat[0]) == 0
    assert out.obs[0, OFF_IS_LEADER] == 1.0
    assert out.obs[0, OFF_SEEN + briscola] == 1.0
    assert out.obs[0, OFF_HAND + 39] == 1.0  # seat 0 holds the 39 it drew
    assert out.obs[0, OFF_HAND + briscola] == 0.0  # ... and does not see the opponent's briscola in own hand
    assert out.obs[0, OFF_TRICK_FRAC] == np.float32(18.0) / np.float32(20.0)
