"""Tests for the thin wrappers and the non-RL facade.

Covers ``SelfPlayEnv`` / ``Trajectory``, ``BriscolaGymEnv``, the optional
PettingZoo AEC wrapper, the ``Game`` facade (with JSON round-trips) and the
rich ``Card`` helpers.
"""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

import reference
from briscola_vec import (
    BriscolaGymEnv,
    Card,
    Event,
    Game,
    GreedyPolicy,
    Position,
    RandomPolicy,
    SelfPlayEnv,
    Trajectory,
    VecBriscola,
    greedy_from_obs,
)
from briscola_vec.cards import (
    card_name,
    card_points,
    card_strength,
    card_suit,
    cards_from_mask,
    mask_from_cards,
    parse_card,
)
from briscola_vec.obs import OFF_OWN_POINTS, OFF_STOCK_FRAC, OBS_DIM
from helpers import expected_obs_from_reference, mask


# ===========================================================================
# SelfPlayEnv
# ===========================================================================


def test_selfplay_collect_returns_consistent_trajectories():
    n = 8
    env = SelfPlayEnv(n, seed=11, reward="margin")
    p0 = GreedyPolicy()
    p1 = RandomPolicy(0)
    traj = env.collect(p0, p1, steps=40)
    assert isinstance(traj, Trajectory)
    assert traj.obs.shape == (40, n, OBS_DIM) and traj.obs.dtype == np.float32
    assert traj.mask.shape == (40, n, 40) and traj.mask.dtype == np.bool_
    assert traj.action.shape == (40, n) and traj.action.dtype == np.int64
    assert traj.next_seat.shape == (40, n) and traj.next_seat.dtype == np.uint8
    assert traj.done.shape == (40, n) and traj.done.dtype == np.bool_
    assert traj.rewards.shape == (40, n, 2) and traj.rewards.dtype == np.float32
    assert traj.points.shape == (40, n, 2) and traj.points.dtype == np.uint16
    assert traj.trick_winner.shape == (40, n) and traj.trick_winner.dtype == np.uint8
    # Actions are legal for the mask they were chosen from.
    t_idx, e_idx = np.nonzero(traj.mask[np.arange(40)[:, None], np.arange(n)[None, :], traj.action])
    assert t_idx.size == 40 * n
    # Every slot finishes exactly one game, on the last decision.
    assert traj.done[-1].all() and not traj.done[:-1].any()
    assert np.all(traj.rewards[:-1] == 0.0)
    assert np.allclose(traj.rewards[-1].sum(axis=1), 0.0, atol=1e-6)
    assert np.all(traj.points[-1].sum(axis=1) == 120)
    margin = (traj.points[-1, :, 0].astype(np.int64) - traj.points[-1, :, 1].astype(np.int64)) / 120.0
    assert np.allclose(traj.rewards[-1, :, 0], margin, atol=1e-6)
    assert np.allclose(traj.rewards[-1, :, 1], -margin, atol=1e-6)
    # After auto-reset, the final state is a fresh game.
    assert np.all(traj.final_obs[:, OFF_OWN_POINTS] == 0.0)
    assert np.all(traj.final_obs[:, OFF_STOCK_FRAC] == 1.0)
    assert np.all(traj.final_mask.sum(axis=1) == 3)
    assert traj.final_obs.shape == (n, OBS_DIM) and traj.final_mask.shape == (n, 40)
    # Replaying the recorded actions on a fresh VecBriscola reproduces every step.
    check = VecBriscola(n, seed=11, reward="margin", auto_reset=True)
    st = check.reset()
    for t in range(40):
        assert np.array_equal(traj.obs[t], st.obs)
        assert np.array_equal(traj.mask[t], st.mask)
        assert np.array_equal(traj.next_seat[t], st.next_seat)
        st = check.step(traj.action[t])
        assert np.array_equal(traj.rewards[t], st.rewards)
        assert np.array_equal(traj.done[t], st.done)
        assert np.array_equal(traj.points[t], st.points)
        assert np.array_equal(traj.trick_winner[t], st.trick_winner)
    assert np.array_equal(traj.final_obs, st.obs)
    assert np.array_equal(traj.final_mask, st.mask)
    assert np.array_equal(traj.final_next_seat, st.next_seat)

    # Per-seat views partition the decisions.
    s0 = traj.for_seat(0)
    s1 = traj.for_seat(1)
    assert set(s0.keys()) == {"t", "env", "obs", "mask", "action", "rewards", "done", "points"}
    total = len(s0["action"]) + len(s1["action"])
    assert total == 40 * n
    assert np.all(traj.next_seat[s0["t"], s0["env"]] == 0)
    assert np.all(traj.next_seat[s1["t"], s1["env"]] == 1)
    assert np.all(s0["mask"][np.arange(len(s0["action"])), s0["action"]])
    assert np.all(s1["mask"][np.arange(len(s1["action"])), s1["action"]])
    assert np.array_equal(s0["obs"], traj.obs[s0["t"], s0["env"]])
    with pytest.raises(ValueError):
        traj.for_seat(2)


def test_selfplay_continue_without_reset_and_validation():
    n = 4
    env = SelfPlayEnv(n, seed=5, reward="win")
    p = GreedyPolicy()
    t1 = env.collect(p, p, steps=40)
    t2 = env.collect(p, p, steps=40, reset=False)
    assert np.array_equal(t2.obs[0], t1.final_obs)
    assert np.array_equal(t2.mask[0], t1.final_mask)
    assert t2.done[-1].all() and not t2.done[:-1].any()
    assert set(np.unique(t2.rewards[-1]).tolist()) <= {-1.0, 0.0, 1.0}
    # reset=False before any reset=True is an error on a fresh object.
    fresh = SelfPlayEnv(n, seed=5)
    with pytest.raises(ValueError):
        fresh.collect(p, p, steps=4, reset=False)
    # Explicit seeds + steps=0 smoke.
    t0 = env.collect(p, p, steps=0, reset=True, seeds=[1, 2, 3, 4])
    assert t0.obs.shape == (0, n, OBS_DIM) and t0.final_obs.shape == (n, OBS_DIM)
    # Bad policy output lengths are rejected.
    with pytest.raises(ValueError):
        env.collect(lambda obs, m, s: np.zeros(obs.shape[0] + 1, dtype=np.int64), p, steps=1)
    with pytest.raises(ValueError):
        env.collect(p, p, steps=-1)
    with pytest.raises(ValueError):
        SelfPlayEnv(4, auto_reset=False)


def test_random_policy_only_picks_legal_cards():
    rng = np.random.default_rng(0)
    mask = np.zeros((200, 40), dtype=bool)
    for i in range(200):
        k = 1 + i % 3
        mask[i, rng.choice(40, size=k, replace=False)] = True
    pol = RandomPolicy(seed=1)
    seen = np.zeros(40, dtype=bool)
    for _ in range(50):
        acts = pol(np.zeros((200, OBS_DIM), dtype=np.float32), mask)
        assert acts.shape == (200,) and acts.dtype == np.int64
        assert np.all(mask[np.arange(200), acts])
        seen[np.unique(acts)] = True
    assert seen.all()  # every card id is picked at least once over 50 draws
    # A single-observation convenience call.
    row = np.zeros(40, dtype=bool)
    row[[3, 7, 39]] = True
    for _ in range(30):
        assert pol.action(np.zeros(OBS_DIM, dtype=np.float32), row) in (3, 7, 39)


# ===========================================================================
# BriscolaGymEnv
# ===========================================================================


def _greedy_step(obs, info_mask):
    return int(greedy_from_obs(obs, info_mask))


@pytest.mark.parametrize("opponent", ["random", "greedy"])
@pytest.mark.parametrize("reward_mode", ["win", "margin", "trick_points", "trick_margin"])
def test_gym_env_full_episodes(opponent, reward_mode):
    env = BriscolaGymEnv(opponent=opponent, seed=4, reward=reward_mode)
    obs, info = env.reset(seed=7)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert info["mask"].shape == (40,) and info["mask"].dtype == np.bool_
    assert np.array_equal(env.action_mask(), info["mask"])
    assert 1 <= int(info["mask"].sum()) <= 3
    assert info["next_seat"] == 0 and info["result"] is None
    rng = np.random.default_rng(0)
    total_reward = 0.0
    n_steps = 0
    while True:
        if n_steps % 2 == 0:
            a = _greedy_step(obs, info["mask"])
        else:
            a = int(rng.choice(np.flatnonzero(info["mask"])))
        obs, rew, term, trunc, info = env.step(a)
        assert trunc is False
        total_reward += rew
        n_steps += 1
        if term:
            break
        if reward_mode in ("win", "margin"):
            assert rew == 0.0  # terminal-only modes pay nothing mid-episode
        else:
            assert np.isfinite(rew)
        assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
        assert np.all(np.isfinite(obs)) and np.all((obs >= 0.0) & (obs <= 1.0))
        assert info["next_seat"] == 0
        assert np.array_equal(env.action_mask(), info["mask"])
        assert info["result"] is None
    # The agent (seat 0) plays exactly one card per trick: 20 decisions per game.
    assert n_steps == 20
    assert info["result"] in (0, 1, 2)
    p = info["points"]
    assert sum(p) == 120
    assert not info["mask"].any() and not env.action_mask().any()
    assert info["next_seat"] == 2
    if reward_mode == "win":
        expected = 1.0 if p[0] > p[1] else (-1.0 if p[1] > p[0] else 0.0)
    elif reward_mode in ("margin", "trick_margin"):
        expected = (p[0] - p[1]) / 120.0
    else:  # trick_points: the agent's game return equals its own final points / 120
        expected = p[0] / 120.0
    assert abs(total_reward - expected) < 1e-6
    # Terminal observation is zero and terminal info mask matches.
    assert np.all(obs == 0.0)
    with pytest.raises(RuntimeError):
        env.step(0)


def test_gym_env_illegal_actions_and_errors():
    env = BriscolaGymEnv(opponent="greedy", seed=1)
    obs, info = env.reset(seed=2)
    legal = int(np.flatnonzero(info["mask"])[0])
    illegal = int(np.flatnonzero(~info["mask"])[0])
    mask_before = env.action_mask()
    with pytest.raises(ValueError, match="illegal action"):
        env.step(illegal)
    with pytest.raises(ValueError, match="illegal action"):
        env.step(40)
    with pytest.raises(ValueError, match="illegal action"):
        env.step(-1)
    with pytest.raises(ValueError):
        env.step(True)
    with pytest.raises(ValueError):
        env.step(1.5)
    with pytest.raises(ValueError):
        env.step("A of Spade")
    # No state changed by the failed calls.
    assert np.array_equal(env.action_mask(), mask_before)
    obs2, rew, term, trunc, info2 = env.step(legal)
    assert np.array_equal(env.action_mask(), info2["mask"])
    assert rew == 0.0 and not term and not trunc
    # Fresh env step before reset raises RuntimeError.
    with pytest.raises(RuntimeError):
        BriscolaGymEnv(seed=0).step(0)


def test_gym_env_constructor_validation():
    for bad in ("bogus", 3, None, ["random"]):
        with pytest.raises(ValueError):
            BriscolaGymEnv(opponent=bad)
    with pytest.raises(ValueError):
        BriscolaGymEnv(reward="points")
    with pytest.raises(ValueError):
        BriscolaGymEnv(render_mode="rgb_array")
    with pytest.raises(ValueError):
        BriscolaGymEnv(seed=-1)
    with pytest.raises(ValueError):
        BriscolaGymEnv(seed=True)
    with pytest.raises(ValueError):
        BriscolaGymEnv(seed=1 << 64)
    env = BriscolaGymEnv(seed=0)
    with pytest.raises(ValueError):
        env.reset(seed=-3)
    with pytest.raises(ValueError):
        env.reset(seed=1 << 64)


def test_gym_env_seed_determinism_and_seed_stream():
    e1 = BriscolaGymEnv(opponent="random", seed=5, reward="margin")
    e2 = BriscolaGymEnv(opponent="random", seed=5, reward="margin")
    o1, i1 = e1.reset(seed=123)
    o2, i2 = e2.reset(seed=123)
    assert np.array_equal(o1, o2) and np.array_equal(i1["mask"], i2["mask"])
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = int(rng.choice(np.flatnonzero(i1["mask"])))
        o1, r1, te1, tr1, i1 = e1.step(a)
        o2, r2, te2, tr2, i2 = e2.step(a)
        assert np.array_equal(o1, o2) and r1 == r2 and te1 == te2 and tr1 == tr2
        assert i1["points"] == i2["points"] and np.array_equal(i1["mask"], i2["mask"])
        if te1:
            break
    assert te1
    # reset(seed=s) is reproducible even after other games were played.
    oa, ia = e1.reset(seed=77)
    e1.step(int(np.flatnonzero(ia["mask"])[0]))
    ob, ib = e1.reset(seed=77)
    assert np.array_equal(oa, ob) and np.array_equal(ia["mask"], ib["mask"])
    # reset() without a seed advances the internal seed counter.
    assert e1._next_seed == 78
    x1 = e1.reset()
    x2 = e1.reset()
    assert not (np.array_equal(x1[0], x2[0]) and np.array_equal(x1[1]["mask"], x2[1]["mask"]))
    assert e1._next_seed == 80


def test_gym_env_callable_opponent_and_render(capsys):
    calls = []

    def opp(obs, m):
        calls.append((obs.shape, m.dtype, bool(m.any())))
        return int(greedy_from_obs(obs, m))

    def play(env, seed):
        obs, info = env.reset(seed=seed)
        trace = []
        while True:
            a = _greedy_step(obs, info["mask"])
            obs, rew, term, trunc, info = env.step(a)
            trace.append((obs.copy(), rew, term, info["points"], info["mask"].copy()))
            if term:
                return trace

    e_callable = BriscolaGymEnv(opponent=opp, seed=3)
    t_call = play(e_callable, 9)
    assert len(calls) >= 19 and all(c == ((OBS_DIM,), np.bool_, True) for c in calls)
    e_builtin = BriscolaGymEnv(opponent="greedy", seed=3)
    t_builtin = play(e_builtin, 9)
    assert len(t_call) == len(t_builtin) == 20
    for a, b in zip(t_call, t_builtin):
        assert np.array_equal(a[0], b[0]) and a[1] == b[1] and a[2] == b[2]
        assert a[3] == b[3] and np.array_equal(a[4], b[4])

    # An opponent returning an illegal action is reported clearly (either on the
    # lead played during reset, or after the agent's first card).
    bad_env = BriscolaGymEnv(opponent=lambda o, m: int(np.flatnonzero(~m)[0]), seed=0)
    with pytest.raises(ValueError, match="opponent returned illegal action"):
        obs, info = bad_env.reset(seed=0)
        bad_env.step(int(np.flatnonzero(info["mask"])[0]))

    env = BriscolaGymEnv(opponent="random", seed=0, render_mode="ansi")
    assert env.render() is None
    env.reset(seed=0)
    text = env.render()
    assert isinstance(text, str) and "Briscola:" in text and "Scores:" in text
    env_h = BriscolaGymEnv(opponent="random", seed=0, render_mode="human")
    env_h.reset(seed=0)
    out = env_h.render()
    assert out is None and "Briscola:" in capsys.readouterr().out
    env.close()


# ===========================================================================
# PettingZoo AEC wrapper (optional dependency)
# ===========================================================================


def test_pettingzoo_aec_rollout_and_api_test():
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import api_test

    from briscola_vec.pettingzoo_env import BriscolaAECEnv, env as aec_env

    # PettingZoo's own conformance test (includes illegal-action and
    # termination checks over several episodes).
    api_test(aec_env(seed=0), num_cycles=2)

    e = aec_env(seed=0)
    assert isinstance(e, BriscolaAECEnv)
    assert e.possible_agents == ["seat_0", "seat_1"]
    e.reset(seed=42)
    ref = reference.new_game(42, env_index=0, game_counter=0)
    rng = np.random.default_rng(1)
    observed = []
    terminal_rewards = {}
    while e.agents:
        agent = e.agent_selection
        obs, reward, term, trunc, info = e.last()
        if term or trunc:
            terminal_rewards[agent] = reward
            e.step(None)
            continue
        other = "seat_1" if agent == "seat_0" else "seat_0"
        assert np.all(e.observe(other) == 0.0)  # no observation for the waiting seat
        seat = 0 if agent == "seat_0" else 1
        assert seat == ref.to_act
        assert np.array_equal(e.observe(agent), expected_obs_from_reference(ref))
        m = info["action_mask"]
        assert m.dtype == np.int8 and m.shape == (40,)
        legal = [c for c in range(40) if m[c]]
        assert legal == sorted(ref.hands[seat])
        a = int(rng.choice(legal))
        res = reference.step(ref, a)
        e.step(a)
        observed.append((agent, a, res))
    assert ref.done and len(observed) == 40
    assert not e.agents
    assert terminal_rewards == {"seat_0": res.rewards[0], "seat_1": res.rewards[1]}
    # Illegal action is rejected and leaves the env usable.
    e.reset(seed=5)
    agent = e.agent_selection
    info = e.infos[agent]
    illegal = int(np.flatnonzero(~info["action_mask"].astype(bool))[0])
    before = e.observe(agent).copy()
    with pytest.raises(ValueError, match="illegal action"):
        e.step(illegal)
    assert e.agent_selection == agent and np.array_equal(e.observe(agent), before)
    assert isinstance(e.render(), str) and "Briscola:" in e.render()
    e2 = aec_env(seed=0, render_mode="ansi")
    e2.reset(seed=0)
    assert isinstance(e2.render(), str) and "Briscola:" in e2.render()
    with pytest.raises(ValueError):
        aec_env(seed=0, reward="bad")


# ===========================================================================
# Card helpers and non-RL Game facade
# ===========================================================================


def test_card_helpers():
    assert card_name(0) == "A of Denari" and card_name(20) == "A of Spade" and card_name(39) == "2 of Bastoni"
    assert card_points(0) == 11 and card_points(1) == 10 and card_points(2) == 4
    assert card_points(3) == 3 and card_points(4) == 2 and card_points(9) == 0
    assert card_suit(29) == 2 and card_strength(29) == 9 and card_strength(0) == 0
    c = Card(11)
    assert c.name == "3 of Coppe" and c.rank == "3" and c.suit == "Coppe"
    assert c.suit_index == 1 and c.points == 10 and c.strength == 1 and int(c) == 11
    assert str(c) == "3 of Coppe" and repr(c) == "Card('3 of Coppe', id=11)"
    for text, expected in [
        ("A of Spade", 20), ("a di spade", 20), ("asso di spade", 20), ("A spade", 20),
        ("3 coppe", 11), ("Re Denari", 2), ("K of Bastoni", 32), ("2 bastoni", 39),
        ("Due di Bastoni", 39), ("fante denari", 4), ("cavallo spade", 23), ("7 of Coppe", 15),
        ("Q Coppe", 13), ("J Spade", 24), ("6 bastoni", 36), ("5 denari", 7), ("4 coppe", 18),
    ]:
        assert Card.parse(text).id == expected, text
        assert parse_card(text) == expected, text
    for bad in (40, -1, True, 1.5, "A"):
        with pytest.raises(ValueError):
            Card(bad)
    for bad in ("A of Wands", "A", "15 coppe", "", "A of Spade extra", "Z coppe"):
        with pytest.raises(ValueError):
            parse_card(bad)
    assert cards_from_mask(mask([0, 11, 39])) == (Card(0), Card(11), Card(39))
    assert cards_from_mask(0) == ()
    assert mask_from_cards([Card(0), "A of Spade", 39]) == mask([0, 20, 39])
    for bad_mask in (-1, 1 << 40, True, 1.5):
        with pytest.raises(ValueError):
            cards_from_mask(bad_mask)


def test_game_matches_reference_with_greedy_play():
    for seed in range(6):
        g = Game(seed=seed)
        ref = reference.new_game(seed, env_index=0, game_counter=0)
        assert isinstance(g.position, Position)
        assert g.seed == seed and g.next_seed == seed + 1 and g.is_over is False
        assert g.winner is None and g.scores == (0, 0) and g.reward_mode == "win"
        assert g.to_act == ref.to_act
        assert [c.id for c in g.legal_moves] == sorted(ref.hands[ref.to_act])
        assert g.legal_ids() == sorted(ref.hands[ref.to_act])
        events = []
        drawn_events = 0
        while not g.is_over:
            seat = g.to_act
            a = reference.greedy_action(ref)
            ev = g.play(a)
            res = reference.step(ref, a)
            events.append(ev)
            assert isinstance(ev, Event)
            assert ev.ply == len(events) and ev.seat == seat and ev.card.id == a
            assert ev.trick_winner == res.trick_winner
            assert ev.points == tuple(res.points)
            assert ev.done == res.done
            assert ev.next_seat == (None if ref.done else ref.to_act)
            assert ev.result == (reference.result_seat(tuple(ref.points)) if ref.done else None)
            if res.trick_winner is not None:
                assert ev.trick_cards is not None
                assert ev.trick_cards[1].id == a
                expected_drawn = tuple(None if not d else d[0] for d in res.drawn)
                actual_drawn = tuple(None if c is None else c.id for c in ev.drawn)
                assert actual_drawn == expected_drawn
                if expected_drawn != (None, None):
                    drawn_events += 1
            else:
                assert ev.trick_cards is None and ev.drawn == (None, None)
            # Position mirrors the reference state.
            pos = g.position
            assert pos.points == tuple(ref.points)
            assert [c.id for c in pos.hands[0]] == sorted(ref.hands[0])
            assert [c.id for c in pos.hands[1]] == sorted(ref.hands[1])
            assert [c.id for c in pos.stock] == list(reversed(ref.stock))  # draw order
            assert (pos.table_card is None) == (ref.table_card is None)
            if ref.table_card is not None:
                assert pos.table_card.id == ref.table_card
            assert pos.leader == ref.leader
            assert pos.to_act == (None if ref.done else ref.to_act)
            assert pos.done == ref.done and pos.tricks_done == ref.tricks_done
            assert pos.briscola.id == ref.briscola_card
            assert [c.id for c in pos.seen] == sorted(ref.touched)
            assert pos.trick_number == min(ref.tricks_done, 19) + 1
            assert pos.stock_count == len(ref.stock)
            assert [c.id for c in pos.legal_moves] == ([] if ref.done else sorted(ref.hands[ref.to_act]))
            assert (pos.winner is None) == (not ref.done)
            if ref.done:
                assert pos.winner == reference.result_seat(tuple(ref.points))
        assert len(events) == 40 and g.is_over
        assert sum(1 for e in events if e.trick_winner is not None) == 20
        assert drawn_events == 17  # draws happen after tricks 1..17 only
        assert g.legal_moves == () and g.legal_ids() == []
        assert g.scores == tuple(ref.points) and sum(g.scores) == 120
        assert g.winner == reference.result_seat(tuple(ref.points))
        assert len(g.history) == 40 and g.history[-1] == events[-1]
        assert g.position.done and g.position.result == g.winner
        with pytest.raises(ValueError, match="game is over"):
            g.play(0)


def test_game_accepts_card_ids_cards_and_names_and_rejects_illegal_moves():
    g1, g2, g3, g4 = (Game(seed=1) for _ in range(4))
    c1 = g1.legal_moves[0]
    e1 = g1.play(c1)
    e2 = g2.play(c1.id)
    e3 = g3.play(str(c1))
    e4 = g4.play(c1.name.lower())
    assert e1.card == e2.card == e3.card == e4.card == c1
    assert g1.position == g2.position == g3.position == g4.position
    assert g1.history == g2.history
    # Playing a card that is not in hand is rejected and changes nothing.
    before = g1.position
    illegal = next(c for c in range(40) if c not in g1.legal_ids())
    with pytest.raises(ValueError, match="illegal move"):
        g1.play(illegal)
    with pytest.raises(ValueError):
        g1.play(99)
    with pytest.raises(ValueError):
        g1.play("not a card")
    assert g1.position == before and len(g1.history) == 1


def test_game_json_roundtrip_midgame_and_terminal():
    g = Game(seed=3)
    rng = random.Random(3)
    for _ in range(17):
        g.play(rng.choice(g.legal_ids()))
    d = g.to_dict()
    payload = json.dumps(d)
    parsed = json.loads(payload)
    assert parsed == d
    g2 = Game.from_dict(parsed)
    assert g2.position == g.position
    assert g2.render() == g.render()
    assert g2.seed == g.seed and g2.next_seed == g.next_seed and g2.reward_mode == g.reward_mode
    assert g2.history == g.history
    assert g2.legal_ids() == g.legal_ids()
    # Continue both games with the same deterministic choices: identical forever.
    rng2 = random.Random(99)
    while not g.is_over:
        a = rng2.choice(g.legal_ids())
        e1 = g.play(a)
        e2 = g2.play(a)
        assert e1 == e2 and g.position == g2.position
    assert g.winner == g2.winner and g.scores == g2.scores
    assert sum(g.scores) == 120
    assert len(g.history) == len(g2.history) == 40
    # Terminal state round-trips too.
    g3 = Game.from_dict(json.loads(json.dumps(g.to_dict())))
    assert g3.position == g.position and g3.history == g.history and g3.is_over
    with pytest.raises(ValueError, match="game is over"):
        g3.play(0)
    # Both continue to the same next game.
    assert g.reset() == g2.reset() == g3.reset()
    assert g.seed == 4


def test_game_invalid_state_objects_are_rejected():
    d = Game(seed=0).to_dict()
    with pytest.raises(ValueError, match="version"):
        Game.from_dict({**d, "version": 2})
    with pytest.raises(ValueError):
        Game.from_dict("not a dict")
    with pytest.raises(ValueError):
        Game.from_dict({})
    with pytest.raises(ValueError):
        Game.from_dict({**d, "state": {**d["state"], "hands": [[40], []]}})
    with pytest.raises(ValueError):
        Game.from_dict({**d, "state": {**d["state"], "hands": [[0], [0, 1, 2, 3]]}})
    with pytest.raises(ValueError):
        Game.from_dict({**d, "state": {**d["state"], "points": [1]}})
    with pytest.raises(ValueError):
        Game.from_dict({**d, "reward": "bogus"})
    with pytest.raises(ValueError):
        Game.from_dict({**d, "history": [{"ply": 1}]})


def test_game_reset_stream_seeds_and_validation():
    g1 = Game(seed=10)
    g2 = Game(seed=10)
    assert g1.position == g2.position and g1.seed == 10 and g1.next_seed == 11
    p = g1.reset()
    assert g1.seed == 11 and g1.history == []
    assert p == g2.reset(seed=11)
    assert g2.seed == 11 and g2.next_seed == 12
    assert g2.reset(seed=0) == Game(seed=0).position
    with pytest.raises(ValueError):
        g1.reset(-1)
    with pytest.raises(ValueError):
        g1.reset(1 << 64)
    with pytest.raises(ValueError):
        Game(seed=-1)
    with pytest.raises(ValueError):
        Game(seed=True)
    with pytest.raises(ValueError):
        Game(reward="points")


def test_game_render_and_reward_mode():
    g = Game(seed=5, reward="margin")
    text = g.render()
    assert "Briscola:" in text and "Score: seat 0 0 - 0 seat 1" in text
    assert "Trick 1/20" in text and "Stock: 34" in text
    assert "seat 0 [to act]" in text or "seat 1 [to act]" in text
    assert "to lead" in text
    g.play(g.legal_moves[0])
    text = g.render()
    assert "Current trick led by seat" in text and "to follow" in text
    while not g.is_over:
        g.play(g.legal_moves[0])
    text = g.render()
    assert "Result: " in text and "Last trick:" in text
    assert ("seat 0 wins" in text) or ("seat 1 wins" in text) or ("tie 60-60" in text)
    assert g.reward_mode == "margin" and "Game(seed=5" in repr(g)


def test_game_reports_real_tie(tie_game):
    seed, actions = tie_game
    g = Game(seed=seed)
    for a in actions:
        ev = g.play(a)
    assert g.is_over and g.winner == 2 and g.scores == (60, 60)
    assert ev.done and ev.result == 2 and ev.next_seat is None
    assert "tie 60-60" in g.render()
    assert g.position.result == 2 and g.position.winner == 2


def test_gymnasium_versioned_registration_and_dense_reward():
    gym = pytest.importorskip("gymnasium")
    import briscola_vec
    from briscola_vec import GYM_ENV_ID

    assert GYM_ENV_ID == "BriscolaVec-v0"
    assert GYM_ENV_ID in gym.envs.registry
    env = gym.make("BriscolaVec-v0", opponent="greedy", reward="trick_margin", seed=0)
    assert isinstance(env.unwrapped, BriscolaGymEnv)
    obs, info = env.reset(seed=3)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert info["mask"].dtype == np.bool_
    total = 0.0
    while True:
        a = _greedy_step(obs, info["mask"])
        obs, r, term, trunc, info = env.step(a)
        total += r
        assert trunc is False
        if term:
            break
    p = info["points"]
    assert abs(total - (p[0] - p[1]) / 120.0) < 1e-6
    env.close()
    assert briscola_vec.GYM_ENV_ID == "BriscolaVec-v0"


def test_pettingzoo_dense_reward_modes():
    pytest.importorskip("pettingzoo")
    from briscola_vec.pettingzoo_env import env as aec_env

    for reward_mode in ("trick_points", "trick_margin"):
        e = aec_env(seed=11, reward=reward_mode)
        e.reset(seed=11)
        ref = reference.new_game(11, env_index=0, game_counter=0)
        rng = np.random.default_rng(4)
        totals = {"seat_0": 0.0, "seat_1": 0.0}
        while e.agents:
            agent = e.agent_selection
            obs, reward, term, trunc, info = e.last()
            if term or trunc:
                e.step(None)
                continue
            legal = [int(c) for c in np.flatnonzero(info["action_mask"])]
            card = int(rng.choice(legal))
            reference.step(ref, card)
            e.step(card)
            totals["seat_0"] += e.rewards["seat_0"]
            totals["seat_1"] += e.rewards["seat_1"]
        p = tuple(ref.points)
        if reward_mode == "trick_points":
            assert abs(totals["seat_0"] - p[0] / 120.0) < 1e-5
            assert abs(totals["seat_1"] - p[1] / 120.0) < 1e-5
        else:
            d = (p[0] - p[1]) / 120.0
            assert abs(totals["seat_0"] - d) < 1e-5
            assert abs(totals["seat_1"] + d) < 1e-5
    with pytest.raises(ValueError, match="trick_margin"):
        aec_env(seed=0, reward="dense")


def test_game_accepts_dense_reward_modes():
    for mode in ("win", "margin", "trick_points", "trick_margin"):
        g = Game(seed=2, reward=mode)
        assert g.reward_mode == mode
        g.play(g.legal_moves[0])
        g2 = Game.from_dict(json.loads(json.dumps(g.to_dict())))
        assert g2.reward_mode == mode and g2.position == g.position
    with pytest.raises(ValueError, match="trick_points"):
        Game(seed=0, reward="dense")
