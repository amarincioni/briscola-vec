"""Rule unit tests against the pure-Python reference and the Rust engine.

The reference implementation is tested for every rule branch, and the same
crafted positions are driven through the real Rust engine via ``set_state``.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

import reference
from briscola_vec import Game, VecBriscola, sample_games
from briscola_vec import _briscolavec as ext
from helpers import NONE_CARD, NO_SEAT, engine_snapshot, mask, reference_snapshot


def _spares(used, k):
    return [c for c in range(40) if c not in used][:k]


def run_scenario(
    *,
    hand0,
    hand1,
    stock,
    briscola_card,
    leader,
    actions,
    table_card=None,
    points=(0, 0),
    tricks_done=0,
    reward="win",
):
    """Run ``actions`` on the reference and the Rust engine from one position.

    Returns ``(ref_state, vec, trace)`` where trace holds ``(ref_step_result,
    engine_step_output)`` per action. Every intermediate state is compared.
    """
    ref = reference.make_custom_state(
        hand0,
        hand1,
        stock,
        briscola_card=briscola_card,
        leader=leader,
        table_card=table_card,
        points=list(points),
        tricks_done=tricks_done,
    )
    vec = VecBriscola(1, seed=0, reward=reward, auto_reset=False)
    vec.set_state(
        0,
        mask(hand0),
        mask(hand1),
        list(stock),
        briscola_card,
        NONE_CARD if table_card is None else table_card,
        leader,
        points[0],
        points[1],
        tricks_done,
    )
    assert engine_snapshot(vec) == reference_snapshot(ref)
    trace = []
    for a in actions:
        res = reference.step(ref, a, reward_mode=reward)
        out = vec.step(np.array([a], dtype=np.int64))
        assert engine_snapshot(vec) == reference_snapshot(ref)
        assert int(out.trick_winner[0]) == (NO_SEAT if res.trick_winner is None else res.trick_winner)
        assert tuple(int(x) for x in out.points[0]) == tuple(res.points)
        assert bool(out.done[0]) == res.done
        assert np.allclose(
            np.asarray(out.rewards[0], dtype=np.float32),
            np.asarray(res.rewards, dtype=np.float32),
            atol=1e-6,
            rtol=0,
        )
        trace.append((res, out))
    return ref, vec, trace


# ---------------------------------------------------------------------------
# Trick resolution: every branch of the rules
# ---------------------------------------------------------------------------

BRANCHES = [
    # (id, led, follow, briscola_card, leader, expected_winner, expected_points)
    ("both_trump_follower_higher", 2, 0, 5, 0, 1, (0, 15)),
    ("both_trump_leader_higher", 0, 1, 5, 0, 0, (21, 0)),
    ("leader_trump_beats_non_trump", 1, 10, 5, 0, 0, (21, 0)),
    ("follower_trump_beats_non_trump", 10, 9, 5, 0, 1, (0, 11)),
    ("follower_same_suit_stronger", 12, 10, 30, 0, 1, (0, 15)),
    ("leader_same_suit_higher", 10, 12, 30, 0, 0, (15, 0)),
    ("follower_off_suit_ace_loses", 12, 20, 30, 0, 0, (15, 0)),
    ("follower_off_suit_equal_strength_loses", 25, 15, 30, 0, 0, (0, 0)),
    ("follower_weak_trump_beats_led_ace", 10, 29, 25, 0, 1, (0, 11)),
    ("seat1_leads_and_wins_off_suit", 12, 20, 30, 1, 1, (0, 15)),
]


@pytest.mark.parametrize("case", BRANCHES, ids=[c[0] for c in BRANCHES])
def test_each_trick_resolution_branch(case):
    name, led, follow, briscola, leader, expected_winner, expected_points = case
    spares = _spares({led, follow, briscola}, 4)
    if leader == 0:
        hand0 = [led] + spares[:2]
        hand1 = [follow] + spares[2:4]
    else:
        hand0 = [follow] + spares[:2]
        hand1 = [led] + spares[2:4]
    ref, vec, trace = run_scenario(
        hand0=hand0,
        hand1=hand1,
        stock=[],
        briscola_card=briscola,
        leader=leader,
        actions=[led, follow],
        tricks_done=19,
    )
    res, out = trace[-1]
    assert res.trick_winner == expected_winner, name
    assert int(out.trick_winner[0]) == expected_winner, name
    assert tuple(ref.points) == expected_points, name
    assert tuple(int(x) for x in out.points[0]) == expected_points, name
    # Trick 20 completed -> game over.
    assert ref.done and bool(out.done[0])
    fs = vec.full_state()
    assert bool(fs["done"][0])
    expected_result = 2 if expected_points[0] == expected_points[1] else (
        0 if expected_points[0] > expected_points[1] else 1
    )
    assert int(fs["result"][0]) == expected_result


def test_trick_table_matches_reference_for_every_card_combination():
    # Exhaustive check: 4 trumps x 40 led x 40 follow x 2 leaders.
    for briscola in range(4):
        for led in range(40):
            for follow in range(40):
                for leader in (0, 1):
                    expected = reference.trick_winner_seat(led, follow, briscola, leader)
                    assert ext.trick_winner(led, follow, briscola, leader) == expected
    with pytest.raises(ValueError):
        ext.trick_winner(40, 0, 0, 0)
    with pytest.raises(ValueError):
        ext.trick_winner(0, 0, 4, 0)
    with pytest.raises(ValueError):
        ext.trick_winner(0, 0, 0, 2)


def test_no_obligation_to_follow_suit_or_trump():
    # Follower holds 3 Coppe (led suit, would win!) and the trump A Denari
    # (briscola card 0), but discards the off-suit 4 Bastoni (32) and loses.
    hand0 = [10, 33, 31]  # leads A Coppe
    hand1 = [11, 0, 32]   # 3 Coppe, A Denari (trump), 4 Bastoni
    ref, vec, trace = run_scenario(
        hand0=hand0,
        hand1=hand1,
        stock=[],
        briscola_card=0,
        leader=0,
        actions=[10, 32],
        tricks_done=19,
    )
    assert ref.last_trick_winner == 0
    assert int(trace[-1][1].trick_winner[0]) == 0
    assert mask(ref.hands[1]) == mask([11, 0])
    assert int(engine_snapshot(vec)["hands"][1]) == mask([11, 0])
    # The follower also may ruff with a trump even when holding the led suit.
    run_scenario(
        hand0=hand0, hand1=hand1, stock=[], briscola_card=0, leader=0,
        actions=[10, 0], tricks_done=19,
    )


# ---------------------------------------------------------------------------
# Draw phase, briscola, leader rotation
# ---------------------------------------------------------------------------


def test_draw_order_winner_first_then_loser_with_follower_winning():
    # briscola = 20 (A Spade, trumps Spade). Seat 0 leads 11 (3 Coppe),
    # seat 1 ruffs with 29 (2 Spade) and wins. Stack: [20, 1, 2] -> the
    # winner (seat 1) draws 2, the loser (seat 0) draws 1. briscola 20 stays.
    hand0 = [11, 33, 36]
    hand1 = [29, 34, 35]
    stock = [20, 1, 2]
    ref, vec, trace = run_scenario(
        hand0=hand0, hand1=hand1, stock=stock, briscola_card=20, leader=0,
        actions=[11, 29], tricks_done=3,
    )
    res, out = trace[-1]
    assert res.trick_winner == 1
    assert ref.points == [0, 10]
    assert sorted(ref.hands[1]) == [2, 34, 35]  # winner drew top (2)
    assert sorted(ref.hands[0]) == [1, 33, 36]  # loser drew 1
    assert ref.stock == [20]
    assert ref.leader == 1 and ref.to_act == 1
    assert int(out.next_seat[0]) == 1
    assert engine_snapshot(vec)["stock"] == [20]


def test_draw_order_winner_first_then_loser_with_leader_winning():
    # Seat 1 (leader) plays trump 29, seat 0 follows 11; leader wins and
    # draws first (2), loser draws 1.
    hand0 = [11, 33, 36]
    hand1 = [29, 34, 35]
    stock = [20, 1, 2]
    ref, vec, trace = run_scenario(
        hand0=hand0, hand1=hand1, stock=stock, briscola_card=20, leader=1,
        actions=[29, 11], tricks_done=3,
    )
    assert ref.last_trick_winner == 1
    assert sorted(ref.hands[1]) == [2, 34, 35]
    assert sorted(ref.hands[0]) == [1, 33, 36]
    assert ref.leader == 1
    assert int(trace[-1][1].trick_winner[0]) == 1


def test_exposed_briscola_is_drawn_last_after_trick_17():
    # Trick 17 (16 completed), stock exactly [briscola=20, 39]. Seat 0 ruffs
    # and wins: winner takes 39, loser takes the briscola 20 last.
    hand0 = [29, 34, 35]
    hand1 = [11, 33, 36]
    stock = [20, 39]
    vec = VecBriscola(1, seed=0, auto_reset=False)
    vec.set_state(
        0, mask(hand0), mask(hand1), stock, 20, 40, 0, 0, 0, 16,
    )
    # Before the trick 17 resolution, the exposed briscola is visible...
    # (it is still in stock: stock_len == 2)
    ref = reference.make_custom_state(hand0, hand1, stock, briscola_card=20, leader=0, tricks_done=16)
    assert ext.OBS_DIM == 171
    pre = vec.full_state()
    assert list(int(c) for c in pre["stock_order"][0, :2]) == [39, 20]
    lead_out = vec.step(np.array([29], dtype=np.int64))
    reference.step(ref, 29)
    # ... also right after the leader's play.
    assert lead_out.obs[0, 124 + 20] == 1.0
    finish_out = vec.step(np.array([11], dtype=np.int64))
    reference.step(ref, 11)
    assert engine_snapshot(vec) == reference_snapshot(ref)
    fs = vec.full_state()
    assert int(fs["stock_len"][0]) == 0
    assert int(fs["tricks_done"][0]) == 17
    assert not bool(fs["done"][0])
    assert sorted(ref.hands[0]) == [34, 35, 39]       # winner drew 39 first
    assert sorted(ref.hands[1]) == [20, 33, 36]       # loser drew the briscola 20 last
    assert ref.last_trick_winner == 0 and ref.leader == 0
    # Exposed-briscola block is now all zeros; seen still contains the briscola.
    assert not finish_out.obs[0, 124:164].any()
    assert finish_out.obs[0, 80 + 20] == 1.0
    # The briscola is now a normal trump in seat 1's hand: trick 18, seat 0
    # leads 39 (2 Bastoni) and seat 1 beats it with the briscola 20 (A Spade).
    out18 = vec.step(np.array([39], dtype=np.int64))
    reference.step(ref, 39)
    out18 = vec.step(np.array([20], dtype=np.int64))
    reference.step(ref, 20)
    assert engine_snapshot(vec) == reference_snapshot(ref)
    assert ref.last_trick_winner == 1
    assert ref.points == [10, 11]
    assert int(out18.trick_winner[0]) == 1
    # With an empty stock the reported draw order is zero-padded.
    assert int(fs["stock_order"][0, 0]) == 0


def test_no_draws_in_tricks_18_19_and_20():
    hand0 = [0, 1, 2]
    hand1 = [10, 11, 12]
    ref = reference.make_custom_state(
        hand0, hand1, [], briscola_card=30, leader=0, tricks_done=17
    )
    vec = VecBriscola(1, seed=0, auto_reset=False)
    vec.set_state(0, mask(hand0), mask(hand1), [], 30, NONE_CARD, 0, 0, 0, 17)
    actions = [0, 10, 1, 11, 2, 12]
    expected_done = [False, False, False, False, False, True]
    expected_hand_sizes = [(2, 3), (2, 2), (1, 2), (1, 1), (0, 1), (0, 0)]
    for i, a in enumerate(actions):
        res = reference.step(ref, a)
        out = vec.step(np.array([a], dtype=np.int64))
        assert engine_snapshot(vec) == reference_snapshot(ref)
        assert res.done == expected_done[i] and bool(out.done[0]) == expected_done[i]
        assert (len(ref.hands[0]), len(ref.hands[1])) == expected_hand_sizes[i]
        assert int(out.next_seat[0]) == (NO_SEAT if ref.done else ref.to_act)
        if not ref.done:
            assert int(out.mask[0].sum()) == len(ref.hands[ref.to_act])
        assert int(out.trick_winner[0]) == (NO_SEAT if res.trick_winner is None else res.trick_winner)
    assert ref.tricks_done == 20 and ref.done
    assert ref.points == [22 + 20 + 8, 0]
    assert int(out.trick_winner[0]) == 0
    fs = vec.full_state()
    assert bool(fs["done"][0]) and int(fs["result"][0]) == 0
    assert int(fs["stock_len"][0]) == 0
    assert int(out.obs[0].sum()) == 0.0 and int(out.mask[0].sum()) == 0


def test_trick_18_start_has_three_cards_and_stock_empty():
    # Sanity check of the deal/draw arithmetic on a real game: stock reaches 0
    # exactly after trick 17 with 3 cards in each hand.
    vec = VecBriscola(1, seed=5, auto_reset=False)
    vec.reset(seeds=[5])
    fs = vec.full_state()
    assert int(fs["stock_len"][0]) == 34
    rng = random.Random(3)
    actions_done = 0
    while int(fs["tricks_done"][0]) < 17:
        mask_row = np.flatnonzero(vec.observe()[1][0])
        a = int(rng.choice(mask_row.tolist()))
        vec.step(np.array([a], dtype=np.int64))
        fs = vec.full_state()
        actions_done += 1
        if int(fs["table_card"][0]) == 40:  # trick just completed
            td = int(fs["tricks_done"][0])
            assert int(fs["stock_len"][0]) == 34 - 2 * td
            assert list(fs["hands"][0].sum(axis=1)) == [3, 3]
    assert actions_done == 34
    assert int(fs["stock_len"][0]) == 0
    assert list(fs["hands"][0].sum(axis=1)) == [3, 3]


# ---------------------------------------------------------------------------
# 60-60 ties
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reward", ["win", "margin"])
def test_sixty_sixty_tie_is_reported_as_draw(reward):
    # Trick 20, 60-50: leader plays 2 of Spade (0 pts, off-suit); follower
    # plays 3 of Coppe (10 pts, trump because the briscola is 3 Coppe) -> 60-60.
    ref, vec, trace = run_scenario(
        hand0=[29], hand1=[11], stock=[], briscola_card=11, leader=0,
        actions=[29, 11], points=(60, 50), tricks_done=19, reward=reward,
    )
    res, out = trace[-1]
    assert ref.done and ref.points == [60, 60]
    assert ref.last_trick_winner == 1
    assert res.rewards == [0.0, 0.0]
    assert out.done[0] == 1
    assert out.rewards[0].tolist() == [0.0, 0.0]
    assert tuple(int(x) for x in out.points[0]) == (60, 60)
    fs = vec.full_state()
    assert int(fs["result"][0]) == 2
    assert bool(fs["done"][0])


def test_real_random_game_ends_60_60_and_is_reported_as_draw(tie_game):
    seed, actions = tie_game
    assert len(actions) == 40
    # auto_reset=False: final state carries result == 2.
    vec = VecBriscola(1, seed=0, reward="margin", auto_reset=False)
    vec.reset(seeds=[seed])
    for i, a in enumerate(actions):
        out = vec.step(np.array([a], dtype=np.int64))
        assert bool(out.done[0]) == (i == 39)
        if i < 39:
            assert out.rewards[0].tolist() == [0.0, 0.0]
    assert tuple(int(x) for x in out.points[0]) == (60, 60)
    assert out.rewards[0].tolist() == [0.0, 0.0]
    assert int(out.trick_winner[0]) in (0, 1)
    assert int(out.next_seat[0]) == 2
    assert out.mask[0].sum() == 0
    assert out.obs[0].sum() == 0.0
    fs = vec.full_state()
    assert bool(fs["done"][0]) and int(fs["result"][0]) == 2

    # auto_reset=True: terminal info for the tie, fresh game in obs/mask/seat.
    vec2 = VecBriscola(1, seed=0, reward="win", auto_reset=True)
    vec2.reset(seeds=[seed])
    for i, a in enumerate(actions):
        out2 = vec2.step(np.array([a], dtype=np.int64))
    assert bool(out2.done[0]) and out2.rewards[0].tolist() == [0.0, 0.0]
    assert tuple(int(x) for x in out2.points[0]) == (60, 60)
    assert out2.mask[0].sum() == 3
    fs2 = vec2.full_state()
    assert bool(fs2["done"][0]) is False
    assert int(fs2["game_counter"][0]) == 1
    assert int(fs2["points"][0].sum()) == 0
    assert int(fs2["tricks_done"][0]) == 0
    assert int(out2.next_seat[0]) == int(fs2["next_seat"][0])


def test_sample_games_finds_ties_and_conserves_points():
    n = 3000
    points, results = sample_games(n, seed=123_456, policy="random")
    assert points.shape == (n, 2) and points.dtype == np.uint16
    assert results.shape == (n,) and results.dtype == np.uint8
    assert np.all(points.sum(axis=1) == 120)
    ties = results == 2
    assert int(ties.sum()) > 0
    assert np.all(points[ties] == 60)
    assert np.all(points[results == 0][:, 0] > points[results == 0][:, 1]) if (results == 0).any() else True
    assert np.all(points[results == 1][:, 1] > points[results == 1][:, 0]) if (results == 1).any() else True


# ---------------------------------------------------------------------------
# Full-game invariants on the reference
# ---------------------------------------------------------------------------


def test_reference_full_games_conserve_points_and_cards():
    for seed in range(300):
        state = reference.new_game(seed)
        seen_cards = list(state.hands[0]) + list(state.hands[1]) + list(state.stock)
        assert sorted(seen_cards) == list(range(40))
        assert len(state.stock) == 34
        assert state.stock[0] == state.briscola_card
        assert 0 <= state.leader <= 1
        rng = random.Random(seed + 999)
        plays = 0
        tricks = 0
        played = set()
        while not state.done:
            hand_before = {0: list(state.hands[0]), 1: list(state.hands[1])}
            seat = state.to_act
            card = reference.random_action(state, rng)
            assert card not in played  # every card is played at most once
            played.add(card)
            res = reference.step(state, card)
            plays += 1
            # Cards cannot be duplicated between hands, stock and played pile.
            all_cards = state.hands[0] + state.hands[1] + state.stock
            assert len(all_cards) == len(set(all_cards))
            assert set(all_cards).isdisjoint(played)
            assert len(all_cards) + len(played) == 40
            if res.trick_winner is not None:
                tricks += 1
                assert tricks == state.tricks_done
                assert len(state.stock) == max(0, 34 - 2 * tricks)
                expected_hand = 3 - max(0, tricks - 17)
                assert len(state.hands[0]) == expected_hand and len(state.hands[1]) == expected_hand
            else:
                # Leader just played: its hand has one fewer card.
                assert len(state.hands[seat]) == len(hand_before[seat]) - 1
                assert len(state.hands[1 - seat]) == len(hand_before[1 - seat])
        assert plays == 40 and tricks == 20
        assert state.points[0] + state.points[1] == 120
        assert state.tricks_done == 20
        assert state.table_card is None
        # Every card was played exactly once in the game.
        assert played == set(range(40))
        # touched = briscola + every played card = the whole deck at game end.
        assert set(state.touched) == set(range(40))
