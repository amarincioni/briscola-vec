"""Batch semantics: contract, reproducibility, slot independence, auto-reset."""

from __future__ import annotations

import numpy as np
import pytest

import reference
from briscola_vec import EngineStep, Step, VecBriscola, sample_games
from briscola_vec.obs import (
    OFF_HAND,
    OFF_IS_LEADER,
    OFF_OWN_POINTS,
    OFF_STOCK_FRAC,
    OFF_TRICK_FRAC,
)
from briscola_vec.policies import greedy_from_obs
from helpers import expected_obs_from_reference, onehot_to_bits


def _copy_state(fs):
    return {k: v.copy() for k, v in fs.items()}


def _assert_state_equal(a, b):
    assert set(a.keys()) == set(b.keys())
    for k in a:
        assert np.array_equal(a[k], b[k]), f"full_state[{k!r}] differs"


def _random_actions(step_or_mask, rng):
    mask = step_or_mask.mask if isinstance(step_or_mask, Step) else step_or_mask
    scores = rng.random(mask.shape)
    scores[~mask] = -1.0
    return scores.argmax(axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------


def test_step_and_reset_contract_shapes_dtypes_values():
    n = 6
    vec = VecBriscola(n, seed=3)
    assert vec.num_envs == n and vec.obs_dim == 171 and vec.obs_version == 1
    assert vec.seed == 3 and vec.reward == "win" and vec.auto_reset is True
    step = vec.reset()
    assert isinstance(step, Step)
    assert step.obs.shape == (n, 171) and step.obs.dtype == np.float32
    assert step.mask.shape == (n, 40) and step.mask.dtype == np.bool_
    assert step.next_seat.shape == (n,) and step.next_seat.dtype == np.uint8
    assert step.done.shape == (n,) and step.done.dtype == np.bool_
    assert step.rewards.shape == (n, 2) and step.rewards.dtype == np.float32
    assert step.points.shape == (n, 2) and step.points.dtype == np.uint16
    assert step.trick_winner.shape == (n,) and step.trick_winner.dtype == np.uint8
    assert step.seat is step.next_seat
    assert not step.done.any()
    assert np.all(step.rewards == 0.0)
    assert np.all(step.points == 0)
    assert np.all(step.trick_winner == 2)
    assert set(np.unique(step.next_seat).tolist()) <= {0, 1}
    assert np.all(step.mask.sum(axis=1) == 3)
    assert np.all(np.isfinite(step.obs))
    assert np.all((step.obs >= 0.0) & (step.obs <= 1.0))
    assert np.all(step.obs[:, OFF_IS_LEADER] == 1.0)
    assert np.all(step.obs[:, OFF_STOCK_FRAC] == 1.0)
    assert np.all(step.obs[:, OFF_TRICK_FRAC] == np.float32(1.0) / np.float32(20.0))
    assert np.all(step.obs[:, OFF_HAND:OFF_HAND + 40].sum(axis=1) == 3.0)
    # mask and own_hand agree
    assert np.array_equal(step.obs[:, OFF_HAND:OFF_HAND + 40] > 0.5, step.mask)
    # step_engine returns the same info arrays (checked thoroughly below)
    eng = vec.step_engine(vec.greedy_actions())
    assert isinstance(eng, EngineStep) and eng._fields == ("next_seat", "done", "rewards", "points", "trick_winner")


def test_constructor_and_method_validation():
    for bad in (0, -1, True, 1.5, "4"):
        with pytest.raises(ValueError):
            VecBriscola(bad)
    with pytest.raises(ValueError):
        VecBriscola(2, seed=-1)
    with pytest.raises(ValueError):
        VecBriscola(2, seed=1 << 64)
    with pytest.raises(ValueError):
        VecBriscola(2, seed=True)
    with pytest.raises(ValueError):
        VecBriscola(2, reward="points")
    with pytest.raises(ValueError):
        VecBriscola(2, reward=1)
    with pytest.raises(ValueError):
        VecBriscola(2).reset(seeds=[1, 2, 3])
    with pytest.raises(ValueError):
        VecBriscola(2).reset(seeds=[1, -2])
    with pytest.raises(ValueError):
        VecBriscola(2).reset(seeds=[1, 1 << 64])
    with pytest.raises(ValueError):
        VecBriscola(2).reset(seeds="ab")
    with pytest.raises(ValueError):
        VecBriscola(2).reset(seeds=5)
    with pytest.raises(ValueError):
        sample_games(5, 0, "unknown")
    with pytest.raises(ValueError):
        sample_games(-5, 0, "random")
    with pytest.raises(ValueError):
        sample_games(True, 0, "random")


# ---------------------------------------------------------------------------
# Reproducibility and reset semantics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("auto_reset", [True, False])
@pytest.mark.parametrize("reward", ["win", "margin"])
def test_same_seed_same_actions_gives_identical_trajectory(auto_reset, reward):
    n = 5
    steps_allowed = 200 if auto_reset else 39
    a = VecBriscola(n, seed=1234, reward=reward, auto_reset=auto_reset)
    b = VecBriscola(n, seed=1234, reward=reward, auto_reset=auto_reset)
    sa = a.reset()
    sb = b.reset()
    rng = np.random.default_rng(7)
    for t in range(steps_allowed):
        for name in ("obs", "mask", "next_seat", "done", "rewards", "points", "trick_winner"):
            assert np.array_equal(getattr(sa, name), getattr(sb, name)), f"{name} differs at step {t}"
        actions = _random_actions(sa, rng)
        sa = a.step(actions)
        sb = b.step(actions)
        if t % 25 == 0:
            _assert_state_equal(a.full_state(), b.full_state())
    _assert_state_equal(a.full_state(), b.full_state())


def test_reset_restores_constructor_seed_and_honours_explicit_seeds():
    n = 3
    a = VecBriscola(n, seed=1)
    b = VecBriscola(n, seed=99)
    s1 = a.reset([11, 12, 13])
    s2 = b.reset(seeds=(11, 12, 13))
    for name in ("obs", "mask", "next_seat", "done", "rewards", "points", "trick_winner"):
        assert np.array_equal(getattr(s1, name), getattr(s2, name))
    # After playing a while, reset() without seeds re-deals the constructor seed games.
    rng = np.random.default_rng(0)
    for _ in range(45):
        s1 = a.step(_random_actions(s1, rng))
    s1 = a.reset()
    c = VecBriscola(n, seed=1)
    sc = c.reset()
    for name in ("obs", "mask", "next_seat", "done", "rewards", "points", "trick_winner"):
        assert np.array_equal(getattr(s1, name), getattr(sc, name))
    # A failed reset (wrong seed length) leaves the batch untouched.
    before = _copy_state(a.full_state())
    with pytest.raises(ValueError):
        a.reset([1, 2])
    _assert_state_equal(a.full_state(), before)
    assert a.seed == 1


def test_explicit_seeds_drive_auto_reset_games_too():
    # Slot base seeds set through reset(seeds=...) are also used for later
    # auto-reset games: slot 0 of a 2-env batch behaves like a 1-env batch
    # with the same explicit seed.
    big = VecBriscola(2, seed=0)
    small = VecBriscola(1, seed=0)
    sb = big.reset(seeds=[42, 1000])
    ss = small.reset(seeds=[42])
    rng = np.random.default_rng(3)
    for _ in range(200):
        ab = _random_actions(sb, rng)
        ab[0] = greedy_from_obs(sb.obs[0], sb.mask[0])
        as_ = np.array([int(ab[0])], dtype=np.int64)
        sb = big.step(ab)
        ss = small.step(as_)
        assert sb.obs[0].tobytes() == ss.obs[0].tobytes()
        assert np.array_equal(sb.mask[0], ss.mask[0])
        assert sb.next_seat[0] == ss.next_seat[0]
        assert sb.done[0] == ss.done[0]
        assert np.array_equal(sb.points[0], ss.points[0])
        assert np.array_equal(sb.rewards[0], ss.rewards[0])
        assert sb.trick_winner[0] == ss.trick_winner[0]


# ---------------------------------------------------------------------------
# Slot independence
# ---------------------------------------------------------------------------


def _collect_slot_trace(vec, slot, steps, rng_seed=0, others="greedy"):
    """Run from a fresh reset; ``slot`` plays greedy-from-own-obs forever."""
    assert 0 <= slot < vec.num_envs
    step = vec.reset()
    rng = np.random.default_rng(rng_seed)
    rec = {k: [] for k in ("obs", "mask", "seat", "done", "rewards", "points", "tw")}
    for _ in range(steps):
        if others == "greedy":
            actions = vec.greedy_actions()
        else:
            actions = _random_actions(step, rng)
        actions[slot] = greedy_from_obs(step.obs[slot], step.mask[slot])
        step = vec.step(actions)
        rec["obs"].append(step.obs[slot].copy())
        rec["mask"].append(step.mask[slot].copy())
        rec["seat"].append(int(step.next_seat[slot]))
        rec["done"].append(bool(step.done[slot]))
        rec["rewards"].append(step.rewards[slot].copy())
        rec["points"].append(step.points[slot].copy())
        rec["tw"].append(int(step.trick_winner[slot]))
    return {k: np.asarray(v) for k, v in rec.items()}


def _assert_traces_equal(a, b):
    for k in a:
        assert np.array_equal(a[k], b[k]), f"slot trace {k!r} differs"


def test_slot_trajectory_independent_of_other_slots_actions():
    steps = 300  # 7.5 games per slot, includes several auto-resets
    base = _collect_slot_trace(VecBriscola(16, seed=321), 5, steps, others="greedy")
    assert int(base["done"].sum()) >= 7
    for seed in (0, 1, 2, 3):
        variant = _collect_slot_trace(VecBriscola(16, seed=321), 5, steps, rng_seed=seed, others="random")
        _assert_traces_equal(base, variant)


def test_slot_trajectory_independent_of_batch_size():
    steps = 300
    t16 = _collect_slot_trace(VecBriscola(16, seed=77), 0, steps)
    t1 = _collect_slot_trace(VecBriscola(1, seed=77), 0, steps)
    _assert_traces_equal(t16, t1)
    assert int(t1["done"].sum()) == 7

    t16_slot2 = _collect_slot_trace(VecBriscola(16, seed=77), 2, steps)
    t5 = _collect_slot_trace(VecBriscola(5, seed=77), 2, steps)
    t64 = _collect_slot_trace(VecBriscola(64, seed=77), 2, steps, others="random", rng_seed=9)
    _assert_traces_equal(t16_slot2, t5)
    _assert_traces_equal(t16_slot2, t64)


def test_different_slots_get_different_deals():
    vec = VecBriscola(8, seed=5)
    step = vec.reset()
    own_hands = onehot_to_bits(step.obs[:, OFF_HAND:OFF_HAND + 40])
    # With 8 slots the chance of two identical (hand, briscola) rows is negligible.
    assert len({int(x) for x in own_hands}) > 1
    # Explicitly giving every slot the same base seed still mixes in the slot index.
    step = vec.reset([5] * 8)
    own_hands2 = onehot_to_bits(step.obs[:, OFF_HAND:OFF_HAND + 40])
    assert len({int(x) for x in own_hands2}) > 1


# ---------------------------------------------------------------------------
# Auto-reset
# ---------------------------------------------------------------------------


def test_auto_reset_returns_terminal_info_and_deals_fresh_game():
    n = 8
    seed = 77
    vec = VecBriscola(n, seed=seed, reward="margin", auto_reset=True)
    step = vec.reset()
    dones_per_slot = np.zeros(n, dtype=int)
    for _ in range(40 * 5):
        actions = vec.greedy_actions()
        step = vec.step(actions)
        assert np.allclose(step.rewards.sum(axis=1), 0.0, atol=1e-7)
        assert np.all(step.rewards[~step.done] == 0.0)
        assert np.all(step.trick_winner <= 2)
        for i in np.flatnonzero(step.done):
            dones_per_slot[i] += 1
            p = step.points[i].astype(np.int64)
            assert p.sum() == 120
            # Terminal reward of the finished game (margin mode).
            assert abs(float(step.rewards[i, 0]) - (p[0] - p[1]) / 120.0) < 1e-6
            assert abs(float(step.rewards[i, 1]) + (p[0] - p[1]) / 120.0) < 1e-6
            assert int(step.trick_winner[i]) in (0, 1)
            # obs / mask / next_seat describe the fresh game.
            assert int(step.mask[i].sum()) == 3
            assert step.obs[i, OFF_OWN_POINTS] == 0.0
            assert step.obs[i, OFF_STOCK_FRAC] == 1.0
            assert step.obs[i, OFF_TRICK_FRAC] == np.float32(1.0) / np.float32(20.0)
            assert step.obs[i, OFF_IS_LEADER] == 1.0
            assert int(step.obs[i, OFF_HAND:OFF_HAND + 40].sum()) == 3
            assert int(step.next_seat[i]) in (0, 1)
            # The fresh deal equals the reference's game with the incremented counter.
            counter = int(dones_per_slot[i])
            ref = reference.new_game(seed, env_index=i, game_counter=counter)
            assert np.array_equal(step.obs[i], expected_obs_from_reference(ref))
            hand = np.zeros(40, dtype=bool)
            hand[ref.hands[ref.to_act]] = True
            assert np.array_equal(step.mask[i], hand)
            assert int(step.next_seat[i]) == ref.to_act
            fs = vec.full_state()
            assert int(fs["game_counter"][i]) == counter
            assert int(fs["tricks_done"][i]) == 0 and int(fs["points"][i].sum()) == 0
    # Exactly one game ends every 40 decisions in every slot.
    assert np.all(dones_per_slot == 5)


def test_no_auto_reset_terminal_state_and_game_over_error():
    vec = VecBriscola(2, seed=5, auto_reset=False)
    step = vec.reset()
    for _ in range(39):
        step = vec.step(vec.greedy_actions())
        assert not step.done.any()
        assert np.all(step.rewards == 0.0)
    step = vec.step(vec.greedy_actions())
    assert step.done.all()
    assert np.all(step.next_seat == 2)
    assert np.all(step.mask == 0) and np.all(step.obs == 0.0)
    assert np.all(step.points.sum(axis=1) == 120)
    assert np.allclose(step.rewards.sum(axis=1), 0.0, atol=1e-7)
    assert np.all((step.trick_winner == 0) | (step.trick_winner == 1))
    fs = vec.full_state()
    assert np.all(fs["done"]) and np.all(fs["next_seat"] == 2)
    assert set(fs["result"].tolist()) <= {0, 1, 2}
    obs, mask_now, seat_now = vec.observe()
    assert np.all(obs == 0.0) and not mask_now.any() and np.all(seat_now == 2)
    before = _copy_state(fs)
    with pytest.raises(ValueError, match="env 0"):
        vec.step(np.array([0, 0], dtype=np.int64))
    with pytest.raises(ValueError, match="auto_reset=False"):
        vec.step(np.array([0, 0], dtype=np.int64))
    _assert_state_equal(vec.full_state(), before)
    # reset() brings the batch back to life
    step = vec.reset()
    assert not step.done.any() and np.all(step.mask.sum(axis=1) == 3)


# ---------------------------------------------------------------------------
# Invalid actions
# ---------------------------------------------------------------------------


def test_invalid_actions_name_env_index_and_leave_batch_unchanged():
    n = 4
    vec = VecBriscola(n, seed=11, auto_reset=False)
    step = vec.reset()
    rng = np.random.default_rng(0)
    step = vec.step(_random_actions(step, rng))
    _, mask_now, _ = vec.observe()
    good = vec.greedy_actions()
    before = _copy_state(vec.full_state())

    missing1 = int(np.flatnonzero(~mask_now[1])[0])
    bad = good.copy()
    bad[1] = missing1
    with pytest.raises(ValueError, match=rf"env 1: invalid action {missing1}.*not in the acting seat's hand"):
        vec.step(bad)
    _assert_state_equal(vec.full_state(), before)

    bad = good.copy()
    bad[2] = 40
    with pytest.raises(ValueError, match=r"env 2: invalid action 40.*0\.\.39"):
        vec.step(bad)
    _assert_state_equal(vec.full_state(), before)

    bad = good.copy()
    bad[3] = -5
    with pytest.raises(ValueError, match=r"env 3: invalid action -5.*0\.\.39"):
        vec.step(bad)
    _assert_state_equal(vec.full_state(), before)

    # First offending env index wins when several slots are invalid.
    bad = good.copy()
    bad[1] = missing1
    bad[2] = 40
    with pytest.raises(ValueError, match=r"env 1"):
        vec.step(bad)
    _assert_state_equal(vec.full_state(), before)

    # Bad action array shapes / dtypes.
    with pytest.raises(ValueError, match=r"shape \(4,\)"):
        vec.step(good[:3])
    with pytest.raises(ValueError, match=r"shape \(4,\)"):
        vec.step(good.reshape(2, 2))
    with pytest.raises(ValueError, match="integer array"):
        vec.step(good.astype(np.float64))
    with pytest.raises(ValueError, match="integer array"):
        vec.step(np.ones(4, dtype=bool))
    with pytest.raises(ValueError, match="integer array"):
        vec.step(["a", "b", "c", "d"])
    with pytest.raises(ValueError, match="int64"):
        vec.step(np.array([1, 2, 3, 1 << 63], dtype=np.uint64))
    _assert_state_equal(vec.full_state(), before)

    # The same action sequence is accepted as list, int32, non-contiguous int64
    # and plain int64 array, producing identical results.
    results = []
    for kind in ("list", "int32", "noncontig", "int64"):
        vec.reset()
        g = vec.greedy_actions()
        if kind == "list":
            acts = [int(x) for x in g]
        elif kind == "int32":
            acts = g.astype(np.int32)
        elif kind == "noncontig":
            acts = np.repeat(g, 2)[::2]
            assert not acts.flags.c_contiguous
        else:
            acts = g
        vec.step(acts)
        results.append(_copy_state(vec.full_state()))
    for r in results[1:]:
        _assert_state_equal(r, results[0])


# ---------------------------------------------------------------------------
# Rewards, mask, points, privileged view, greedy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reward", ["win", "margin"])
def test_rewards_zero_sum_and_only_on_done(reward):
    vec = VecBriscola(8, seed=3, reward=reward, auto_reset=True)
    step = vec.reset()
    rng = np.random.default_rng(1)
    n_done = 0
    for _ in range(120):
        step = vec.step(_random_actions(step, rng))
        assert np.all(step.rewards[~step.done] == 0.0)
        assert np.allclose(step.rewards.sum(axis=1), 0.0, atol=1e-6)
        for i in np.flatnonzero(step.done):
            n_done += 1
            p = step.points[i].astype(np.int64)
            assert p.sum() == 120
            if reward == "win":
                expected = [1.0, -1.0] if p[0] > p[1] else ([-1.0, 1.0] if p[1] > p[0] else [0.0, 0.0])
            else:
                expected = [(p[0] - p[1]) / 120.0, (p[1] - p[0]) / 120.0]
            assert np.allclose(step.rewards[i], expected, atol=1e-6)
        if reward == "win":
            assert set(np.unique(step.rewards).tolist()) <= {-1.0, 0.0, 1.0}
        else:
            assert np.all(np.abs(step.rewards) <= 1.0)
    assert n_done >= 8


def test_mask_matches_hand_and_points_track_full_state():
    n = 16
    vec = VecBriscola(n, seed=99, auto_reset=True)
    step = vec.reset()
    rng = np.random.default_rng(5)
    any_done = 0
    for _ in range(300):
        actions = _random_actions(step, rng)
        step = vec.step(actions)
        obs, mask_now, seat_now = vec.observe()
        fs = vec.full_state()
        assert np.array_equal(obs, step.obs)
        assert np.array_equal(mask_now, step.mask)
        assert np.array_equal(seat_now, step.next_seat)
        for i in range(n):
            s = int(seat_now[i])
            assert 0 <= s <= 1
            assert np.array_equal(mask_now[i], fs["hands"][i, s])
            assert 1 <= int(mask_now[i].sum()) <= 3
            assert np.array_equal(step.obs[i, OFF_HAND:OFF_HAND + 40] > 0.5, fs["hands"][i, s])
            assert int(step.points[i].sum()) <= 120
            assert int(fs["points"][i].sum()) <= 120
            if step.done[i]:
                any_done += 1
                assert int(step.points[i].sum()) == 120
                assert int(fs["points"][i].sum()) == 0  # freshly dealt game
                assert int(fs["tricks_done"][i]) == 0
                assert step.mask[i].sum() == 3
                assert abs(float(step.rewards[i].sum())) < 1e-6
            else:
                assert np.array_equal(step.points[i], fs["points"][i])
                assert int(step.next_seat[i]) == int(fs["next_seat"][i])
                assert np.all(step.rewards[i] == 0.0)
    assert any_done == n * (300 // 40)


def test_privileged_opponent_hand_and_stock_order_are_consistent():
    n = 6
    vec = VecBriscola(n, seed=42)
    step = vec.reset()
    for _ in range(60):
        step = vec.step(vec.greedy_actions())
        priv = vec.privileged()
        fs = vec.full_state()
        assert set(priv.keys()) == {"opp_hand", "stock_order", "stock_len", "next_seat"}
        assert priv["opp_hand"].shape == (n, 40) and priv["opp_hand"].dtype == np.bool_
        assert priv["stock_order"].shape == (n, 34) and priv["stock_order"].dtype == np.uint8
        assert np.array_equal(priv["next_seat"], step.next_seat)
        for i in range(n):
            s = int(priv["next_seat"][i])
            assert 0 <= s <= 1
            assert np.array_equal(priv["opp_hand"][i], fs["hands"][i, 1 - s])
            sl = int(priv["stock_len"][i])
            assert sl == int(fs["stock_len"][i])
            assert np.array_equal(priv["stock_order"][i, :sl], fs["stock_order"][i, :sl])
            assert np.all(priv["stock_order"][i, sl:] == 0)
            # Last card in the draw order is the exposed briscola while stock > 0.
            if sl > 0:
                assert int(priv["stock_order"][i, sl - 1]) == int(fs["briscola_card"][i])
        own = onehot_to_bits(step.obs[:, OFF_HAND:OFF_HAND + 40])
        opp = onehot_to_bits(priv["opp_hand"])
        assert not np.any(own & opp)


def test_greedy_actions_match_python_policy_and_are_legal():
    n = 32
    vec = VecBriscola(n, seed=123)
    step = vec.reset()
    rng = np.random.default_rng(0)
    for t in range(200):
        g = vec.greedy_actions()
        gp = greedy_from_obs(step.obs, step.mask)
        assert np.array_equal(g, gp)
        for i in range(n):
            assert step.mask[i, g[i]]
        if t % 3 == 0:
            actions = _random_actions(step, rng)
        else:
            actions = g
        step = vec.step(actions)


def test_step_engine_matches_step_outputs():
    n = 10
    a = VecBriscola(n, seed=2024, reward="margin", auto_reset=True)
    b = VecBriscola(n, seed=2024, reward="margin", auto_reset=True)
    sa = a.reset()
    b.reset()
    rng = np.random.default_rng(4)
    for _ in range(150):
        acts = _random_actions(sa, rng)
        sa = a.step(acts)
        eb = b.step_engine(acts)
        assert np.array_equal(eb.next_seat, sa.next_seat)
        assert np.array_equal(eb.done, sa.done)
        assert np.array_equal(eb.rewards, sa.rewards)
        assert np.array_equal(eb.points, sa.points)
        assert np.array_equal(eb.trick_winner, sa.trick_winner)
        _assert_state_equal(a.full_state(), b.full_state())


def test_sample_games_shapes_and_conservation():
    for policy in ("random", "greedy"):
        pts, res = sample_games(500, 17, policy)
        assert pts.shape == (500, 2) and pts.dtype == np.uint16
        assert res.shape == (500,) and res.dtype == np.uint8
        assert np.all(pts.sum(axis=1) == 120)
        assert set(np.unique(res).tolist()) <= {0, 1, 2}
        assert np.all(res[pts[:, 0] > pts[:, 1]] == 0)
        assert np.all(res[pts[:, 1] > pts[:, 0]] == 1)
        assert np.all(res[(pts[:, 0] == pts[:, 1])] == 2)
        # deterministic
        pts2, res2 = sample_games(500, 17, policy)
        assert np.array_equal(pts, pts2) and np.array_equal(res, res2)


# ---------------------------------------------------------------------------
# Dense per-trick reward modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["trick_points", "trick_margin"])
@pytest.mark.parametrize("auto_reset", [True, False])
def test_dense_trick_reward_modes_track_trick_points(mode, auto_reset):
    n = 8
    vec = VecBriscola(n, seed=21, reward=mode, auto_reset=auto_reset)
    assert vec.reward == mode
    step = vec.reset()
    assert np.all(step.rewards == 0.0)
    rng = np.random.default_rng(2)
    game_totals = np.zeros((n, 2), dtype=np.float64)
    games_finished = np.zeros(n, dtype=int)
    prev_points = step.points.astype(np.int64)
    steps = 120 if auto_reset else 40
    for _ in range(steps):
        step = vec.step(_random_actions(step, rng))
        cur = step.points.astype(np.int64)
        delta = cur - prev_points
        open_rows = step.trick_winner == 2
        # Steps where only the leader played pay nothing and change no points.
        assert np.all(step.rewards[open_rows] == 0.0)
        assert np.all(delta[open_rows] == 0)
        completed = ~open_rows
        if completed.any():
            winners = step.trick_winner[completed].astype(np.int64)
            d = delta[completed]
            rows = np.arange(d.shape[0])
            other = 1 - winners
            # Only the trick winner's cumulative total grows, by the trick points.
            assert np.all(d[rows, other] == 0)
            trick_pts = d[rows, winners].astype(np.float32)
            v = trick_pts / np.float32(120.0)
            expected = np.zeros_like(step.rewards[completed])
            expected[rows, winners] = v
            if mode == "trick_margin":
                expected[rows, other] = -v
            assert np.array_equal(step.rewards[completed], expected)
        if mode == "trick_margin":
            assert np.all(step.rewards.sum(axis=1) == 0.0)  # zero-sum on every step
        else:
            assert np.all(step.rewards >= 0.0)
            assert np.all(step.rewards.sum(axis=1) >= 0.0)
            # Two-seat step sum is the trick's points / 120 (at most 11+11=22).
            assert np.all(step.rewards.sum(axis=1) <= np.float32(22.0 / 120.0) + 1e-6)
        game_totals += step.rewards.astype(np.float64)
        for i in np.flatnonzero(step.done):
            games_finished[i] += 1
            p = cur[i]
            if mode == "trick_points":
                # A seat's game return equals its final points / 120.
                assert abs(game_totals[i, 0] - p[0] / 120.0) < 1e-5
                assert abs(game_totals[i, 1] - p[1] / 120.0) < 1e-5
            else:
                # ... and for trick_margin the final margin / 120.
                assert abs(game_totals[i, 0] - (p[0] - p[1]) / 120.0) < 1e-5
                assert abs(game_totals[i, 1] + (p[0] - p[1]) / 120.0) < 1e-5
            game_totals[i] = 0.0
        # Auto-reset deals a fresh game at 0 points for the next step.
        prev_points = np.where(step.done[:, None], 0, cur)
    if auto_reset:
        assert np.all(games_finished == 3)
    else:
        assert np.all(games_finished == 1) and bool(step.done.all())


def test_dense_modes_agree_with_terminal_modes_over_full_games():
    n = 16
    steps = 40
    dense_p = VecBriscola(n, seed=5, reward="trick_points", auto_reset=True)
    dense_m = VecBriscola(n, seed=5, reward="trick_margin", auto_reset=True)
    win = VecBriscola(n, seed=5, reward="win", auto_reset=True)
    margin = VecBriscola(n, seed=5, reward="margin", auto_reset=True)
    sp, sm, sw, sg = dense_p.reset(), dense_m.reset(), win.reset(), margin.reset()
    rng = np.random.default_rng(9)
    tot_p = np.zeros((n, 2))
    tot_m = np.zeros((n, 2))
    for _ in range(steps):
        acts = _random_actions(sw, rng)
        sp = dense_p.step(acts)
        sm = dense_m.step(acts)
        sw = win.step(acts)
        sg = margin.step(acts)
        tot_p += sp.rewards
        tot_m += sm.rewards
        assert np.array_equal(sw.points, sp.points)
        assert np.array_equal(sw.done, sp.done)
        # Terminal modes only pay on done; dense modes agree on zero payout when no trick completed.
        assert np.all(sw.rewards[~sw.done] == 0.0)
        assert np.all(sg.rewards[~sg.done] == 0.0)
        assert np.all(tot_m[:, 0] + tot_m[:, 1] == 0.0)
    # Every slot finished exactly one game: dense returns equal the terminal ones.
    assert bool(sw.done.all())
    p = sw.points.astype(np.float64)
    assert np.allclose(tot_p[:, 0], p[:, 0] / 120.0, atol=1e-5)
    assert np.allclose(tot_p[:, 1], p[:, 1] / 120.0, atol=1e-5)
    assert np.allclose(tot_m, sg.rewards, atol=1e-5)


def test_reward_mode_validation_lists_all_modes():
    for mode in ("win", "margin", "trick_points", "trick_margin"):
        v = VecBriscola(2, seed=0, reward=mode)
        assert v.reward == mode
        assert "reward=" + repr(mode) in repr(v)
    with pytest.raises(ValueError, match="trick_points"):
        VecBriscola(2, reward="points")
    with pytest.raises(ValueError, match="trick_margin"):
        VecBriscola(2, reward="dense")
