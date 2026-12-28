"""Shared helpers for the pytest suite (not part of the shipped package)."""

from __future__ import annotations

import random
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

import reference
from briscola_vec import VecBriscola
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

NONE_CARD = 40
NO_SEAT = 2
POW2 = (1 << np.arange(40, dtype=np.uint64)).astype(np.uint64)


def mask(cards: Iterable[int]) -> int:
    m = 0
    for c in cards:
        m |= 1 << int(c)
    return m


def cards_of(m: int) -> List[int]:
    return [c for c in range(40) if (m >> c) & 1]


def onehot_to_bits(block: np.ndarray) -> np.ndarray:
    """Convert a [..., 40] one-hot block (bool or numeric) to uint64 bitmasks."""
    block = np.asarray(block)
    return ((block > 0.5).astype(np.uint64) * POW2).sum(axis=-1).astype(np.uint64)


def popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Population count of a uint64 array (portable across numpy versions)."""
    a = np.ascontiguousarray(arr, dtype="<u8")
    return np.unpackbits(a.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1).astype(np.int64)


def expected_obs_from_reference(state: reference.GameState) -> np.ndarray:
    """Recompute the policy observation from the pure-Python reference state."""
    out = np.zeros(OBS_DIM, dtype=np.float32)
    if state.done:
        return out
    me = state.to_act
    opp = 1 - me
    for c in state.hands[me]:
        out[OFF_HAND + c] = 1.0
    if state.table_card is not None:
        out[OFF_TABLE + state.table_card] = 1.0
    for c in state.touched:
        out[OFF_SEEN + c] = 1.0
    out[OFF_BRISCOLA_SUIT + state.briscola_suit] = 1.0
    if state.stock:
        out[OFF_BRISCOLA_CARD + state.briscola_card] = 1.0
    f32 = np.float32
    out[OFF_OWN_POINTS] = f32(state.points[me]) / f32(120.0)
    out[OFF_OPP_POINTS] = f32(state.points[opp]) / f32(120.0)
    out[OFF_STOCK_FRAC] = f32(len(state.stock)) / f32(34.0)
    out[OFF_TRICK_FRAC] = (f32(state.tricks_done) + f32(1.0)) / f32(20.0)
    out[OFF_IS_LEADER] = 1.0 if state.table_card is None else 0.0
    out[OFF_OWN_HAND_SIZE] = f32(len(state.hands[me])) / f32(3.0)
    out[OFF_OPP_HAND_SIZE] = f32(len(state.hands[opp])) / f32(3.0)
    return out


def reference_snapshot(state: reference.GameState) -> Dict[str, Any]:
    if state.done:
        result = 0 if state.points[0] > state.points[1] else (1 if state.points[1] > state.points[0] else 2)
        next_seat = NO_SEAT
    else:
        result = 255
        next_seat = state.to_act
    return {
        "hands": (mask(state.hands[0]), mask(state.hands[1])),
        "stock": list(state.stock),
        "stock_len": len(state.stock),
        "briscola_card": state.briscola_card,
        "briscola_suit": state.briscola_suit,
        "table_card": NONE_CARD if state.table_card is None else state.table_card,
        "leader": state.leader,
        "next_seat": next_seat,
        "points": (state.points[0], state.points[1]),
        "tricks_done": state.tricks_done,
        "last_trick_winner": NO_SEAT if state.last_trick_winner is None else state.last_trick_winner,
        "done": state.done,
        "result": result,
        "seen_mask": mask(state.touched),
    }


def engine_snapshot(vec: VecBriscola, i: int = 0) -> Dict[str, Any]:
    fs = vec.full_state()
    hand_bits = onehot_to_bits(fs["hands"][i])
    stock_len = int(fs["stock_len"][i])
    draw_order = [int(c) for c in fs["stock_order"][i, :stock_len]]
    return {
        "hands": (int(hand_bits[0]), int(hand_bits[1])),
        "stock": list(reversed(draw_order)),  # stack layout: [briscola, ..., next drawn]
        "stock_len": stock_len,
        "briscola_card": int(fs["briscola_card"][i]),
        "briscola_suit": int(fs["briscola_suit"][i]),
        "table_card": int(fs["table_card"][i]),
        "leader": int(fs["leader"][i]),
        "next_seat": int(fs["next_seat"][i]),
        "points": (int(fs["points"][i, 0]), int(fs["points"][i, 1])),
        "tricks_done": int(fs["tricks_done"][i]),
        "last_trick_winner": int(fs["last_trick_winner"][i]),
        "done": bool(fs["done"][i]),
        "result": int(fs["result"][i]),
        "seen_mask": int(fs["seen_mask"][i]),
    }


def play_reference_game(seed: int, env_index: int = 0, action_rng: Any = None):
    """Play a full reference game with random legal moves.

    Returns ``(state, actions, results)`` where ``results`` are the
    :class:`reference.StepResult` objects.
    """
    if action_rng is None:
        action_rng = random.Random(seed)
    state = reference.new_game(seed, env_index=env_index, game_counter=0)
    actions: List[int] = []
    results: List[Any] = []
    while not state.done:
        a = reference.random_action(state, action_rng)
        actions.append(a)
        results.append(reference.step(state, a))
    return state, actions, results


def find_tie_game(max_games: int = 20000) -> Tuple[int, List[int]]:
    """Find a real game (seed, actions) that ends 60-60 under random play."""
    for seed in range(max_games):
        state, actions, _ = play_reference_game(seed, env_index=0, action_rng=random.Random(seed))
        if state.points == [60, 60]:
            return seed, actions
    raise RuntimeError(f"no 60-60 tie found in {max_games} random games")


def reference_play_policy(seed: int, policy: str, env_index: int = 0, game_counter: int = 0):
    """Play a reference game with the built-in 'random' (RNG stream) or 'greedy' policy."""
    state = reference.new_game(seed, env_index=env_index, game_counter=game_counter)
    actions: List[int] = []
    while not state.done:
        if policy == "greedy":
            a = reference.greedy_action(state)
        elif policy == "random":
            hand = sorted(state.hands[state.to_act])
            k = state.rng.bounded(len(hand))
            a = hand[k]
        else:  # pragma: no cover
            raise ValueError(policy)
        actions.append(a)
        reference.step(state, a)
    return state, actions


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


def random_consistent_state(rng: np.random.Generator) -> dict:
    """Generate a consistent mid-game public state with two different hidden completions.

    Public info: acting seat's own hand, briscola (in stock, at the bottom),
    table card (or empty), discard pile (seen minus briscola), points,
    completed tricks (0..16), stock length, leader. Hidden: opponent hand
    (which cards of the remaining pool it holds) and the order/set of the
    rest of the stock.
    """
    td = int(rng.integers(0, 17))  # 0..16 completed tricks -> stock_len = 34 - 2*td >= 2
    stock_len = 34 - 2 * td
    base = 3 - max(0, td - 17)
    open_trick = bool(rng.integers(2))
    seat = int(rng.integers(2))
    own_n = base
    opp_n = base - 1 if open_trick else base
    played_before = 2 * td
    played_extra_n = played_before  # card on the table (if any) is part of seen separately
    # perms: briscola, own, table, played_extra, pool_hidden
    perm = [int(c) for c in rng.permutation(40)]
    pos = 0
    briscola = perm[pos]
    pos += 1
    own = perm[pos:pos + own_n]
    pos += own_n
    table = None
    if open_trick:
        table = perm[pos]
        pos += 1
    played_extra = perm[pos:pos + played_extra_n]
    pos += played_extra_n
    pool = perm[pos:]
    assert len(pool) == opp_n + stock_len - 1, (len(pool), opp_n, stock_len)
    opp_a = pool[:opp_n]
    stock_a = [briscola] + pool[opp_n:]
    opp_b = pool[-opp_n:][::-1]
    stock_b = [briscola] + pool[:-opp_n][::-1]
    assert opp_a != opp_b and stock_a != stock_b
    seen_cards = [briscola] + played_extra + ([table] if table is not None else [])
    leader = (1 - seat) if open_trick else seat
    p0 = int(rng.integers(0, 61))
    p1 = int(rng.integers(0, 61))
    return {
        "seat": seat,
        "own": own,
        "opp_a": opp_a,
        "opp_b": opp_b,
        "stock_a": stock_a,
        "stock_b": stock_b,
        "briscola": briscola,
        "table": table,
        "leader": leader,
        "points": (p0, p1),
        "tricks_done": td,
        "seen": mask(seen_cards),
        "seen_cards": seen_cards,
    }
