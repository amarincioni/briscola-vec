#!/usr/bin/env python3
"""Rule-conformance audit for briscola_vec.

A standalone, one-command (and CI-friendly) verification harness that checks
the simulator against the rules of 2-player Briscola in docs/rules.md. It is
independent of pytest so it can be run against an installed package at any
time::

    python scripts/verify_rules.py                 # full audit (~10-15 s)
    python scripts/verify_rules.py --games 20000   # longer differential fuzz
    python scripts/verify_rules.py --json out.json

Sections
--------
deck          card ids, points per rank, 120 total, rank ordering A > 3 > ... > 2
trick         exhaustive trick resolution vs an independent rule + engine probes
rules         each rule in isolation driven through the real Rust engine
deal          1000 deals vs the reference, shuffle uniformity (chi-square)
differential  random-legal games compared step-by-step against tests/reference.py
leakage       random public states with different hidden info -> identical obs
batch         determinism, slot independence, auto-reset streams, errors, fuzz
game          non-RL Game facade vs reference and JSON round-trip

Exit code is 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# briscola_vec itself must be installed (maturin develop --release or pip install .);
# only the oracle/reference helpers are imported from the source tree.
_TESTS = str(ROOT / "tests")
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

import reference  # noqa: E402
from briscola_vec import (  # noqa: E402
    Card,
    Game,
    VecBriscola,
    _briscolavec as ext,
    sample_games,
)
from briscola_vec.cards import (  # noqa: E402
    POINTS_BY_S,
    card_name,
    card_points,
    card_strength,
    card_suit,
)
from briscola_vec.obs import (  # noqa: E402
    OFF_BRISCOLA_CARD,
    OFF_HAND,
    OFF_SEEN,
    OFF_STOCK_FRAC,
)
from briscola_vec.policies import TRICK_TABLE, greedy_from_obs  # noqa: E402
from helpers import (  # noqa: E402
    NONE_CARD,
    NO_SEAT,
    expected_obs_from_reference,
    mask,
    onehot_to_bits,
    random_consistent_state,
    run_scenario,
)


class Audit:
    def __init__(self, verbose: bool = True) -> None:
        self.verbose = verbose
        self.results = []
        self.t0 = time.time()
        self.section_t0 = self.t0

    def section(self, title: str) -> None:
        if self.verbose:
            print(f"\n== {title} ==", flush=True)
        self.section_t0 = time.time()

    def check(self, section: str, name: str, ok, detail: str = "") -> bool:
        ok = bool(ok)
        self.results.append({"section": section, "name": name, "ok": ok, "detail": detail})
        if self.verbose:
            tag = "PASS" if ok else "FAIL"
            line = f"[{tag}] {section}: {name}"
            if detail:
                line += f"  ({detail})"
            print(line, flush=True)
        return ok

    def summary(self) -> tuple[int, int]:
        passed = sum(1 for r in self.results if r["ok"])
        failed = len(self.results) - passed
        if self.verbose:
            print("\n" + "=" * 78)
            print(f"RULE AUDIT SUMMARY: {passed} passed, {failed} failed, {len(self.results)} checks, {time.time() - self.t0:.1f}s")
            for r in self.results:
                if not r["ok"]:
                    print(f"  FAILED: {r['section']}: {r['name']} ({r['detail']})")
            print("=" * 78)
        return passed, failed


# ---------------------------------------------------------------------------
# Independent helpers (intentionally not imported from the package)
# ---------------------------------------------------------------------------

_RANK_POINTS = [11, 10, 4, 3, 2, 0, 0, 0, 0, 0]


def independent_points(card: int) -> int:
    return _RANK_POINTS[card % 10]


def independent_follower_wins(led: int, follow: int, trump: int) -> bool:
    """Rule from docs/rules.md: if either card is trump the higher trump wins;
    else if the follower matched the led suit the higher card wins; else the
    leader wins. Strength index s: smaller is stronger."""
    led_trump = led // 10 == trump
    follow_trump = follow // 10 == trump
    if led_trump or follow_trump:
        if led_trump and follow_trump:
            return follow % 10 < led % 10
        return follow_trump
    if follow // 10 == led // 10:
        return follow % 10 < led % 10
    return False


def branch_name(led: int, follow: int, trump: int) -> str:
    lt, ft = led // 10 == trump, follow // 10 == trump
    if lt and ft:
        return "both_trump"
    if lt:
        return "leader_trump_only"
    if ft:
        return "follower_trump_only"
    return "same_suit_non_trump" if follow // 10 == led // 10 else "off_suit_non_trump"


def _random_actions(mask_: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    scores = rng.random(mask_.shape)
    scores[~mask_] = -1.0
    return scores.argmax(axis=1).astype(np.int64)


def _ref_mask(ref: reference.GameState) -> np.ndarray:
    m = np.zeros(40, dtype=bool)
    if not ref.done:
        m[ref.hands[ref.to_act]] = True
    return m


def _chi2(observed: np.ndarray, expected: float) -> float:
    obs = observed.astype(np.float64)
    return float((((obs - expected) ** 2) / expected).sum())


# ---------------------------------------------------------------------------
# 1. Deck and tables
# ---------------------------------------------------------------------------

def audit_deck(a: Audit) -> None:
    sec = "deck"
    a.section("Deck, points and rank ordering")
    pts = [independent_points(c) for c in range(40)]
    a.check(sec, "40 cards (4 suits x 10 ranks), 30 points per suit, 120 total",
            all(sum(pts[s * 10:(s + 1) * 10]) == 30 for s in range(4)) and sum(pts) == 120, f"total={sum(pts)}")
    a.check(sec, "points by strength index are [11,10,4,3,2,0,0,0,0,0] (A,3,K,Q,J,7,6,5,4,2)",
            list(POINTS_BY_S) == _RANK_POINTS and list(reference.POINTS_BY_S) == _RANK_POINTS)
    agree = all(
        card_points(c) == reference.POINTS[c]
        and card_strength(c) == reference.STRENGTH[c]
        and card_suit(c) == reference.SUIT[c]
        and Card(c).name == reference.card_name(c)
        and ext.trick_winner  # (imported extension reachable)
        for c in range(40)
    )
    a.check(sec, "Card helper tables (points/suit/strength/names) agree with the reference", agree)

    ok = True
    order = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # strength index order, strongest first
    for suit in range(4):
        other_trump = (suit + 1) % 4
        for strong, weak in zip(order, order[1:]):
            # weaker led, stronger follows -> follower wins; stronger led, weaker follows -> leader wins
            ok &= ext.trick_winner(suit * 10 + weak, suit * 10 + strong, other_trump, 0) == 1
            ok &= ext.trick_winner(suit * 10 + strong, suit * 10 + weak, other_trump, 0) == 0
    a.check(sec, "rank strength order A > 3 > K > Q > J > 7 > 6 > 5 > 4 > 2 in every suit", ok)


# ---------------------------------------------------------------------------
# 2. Trick resolution
# ---------------------------------------------------------------------------

def audit_trick_resolution(a: Audit) -> None:
    sec = "trick"
    a.section("Trick resolution (exhaustive table + full engine state machine)")

    mismatches = 0
    counts: dict[str, int] = {}
    total = 0
    for trump in range(4):
        for led in range(40):
            for follow in range(40):
                indep = independent_follower_wins(led, follow, trump)
                e0 = ext.trick_winner(led, follow, trump, 0)
                e1 = ext.trick_winner(led, follow, trump, 1)
                table = bool(TRICK_TABLE[trump, led, follow])
                ok = e0 == (1 if indep else 0) and e1 == (0 if indep else 1) and table == indep
                mismatches += 0 if ok else 1
                total += 1
                b = branch_name(led, follow, trump)
                counts[b] = counts.get(b, 0) + 1
    a.check(sec, f"exhaustive {total} cases (4 trump x 40 led x 40 follow) agree between Rust table, NumPy table and an independent rule",
            mismatches == 0, f"mismatches={mismatches}")
    expected_branches = ("both_trump", "leader_trump_only", "follower_trump_only", "same_suit_non_trump", "off_suit_non_trump")
    a.check(sec, "every trick-resolution branch exists and is exercised", all(counts.get(k, 0) > 0 for k in expected_branches),
            ", ".join(f"{k}={counts[k]}" for k in expected_branches))

    # End-to-end through the real state machine on random single-trick positions.
    rng = np.random.default_rng(2024)
    bad = 0
    checked = 0
    for _ in range(240):
        cards = [int(c) for c in rng.choice(40, size=6, replace=False)]
        led, follow, filler = cards[0], cards[1], cards[2:6]
        trump = int(rng.integers(4))
        briscola_card = trump * 10 + int(rng.integers(10))
        leader = int(rng.integers(2))
        if leader == 0:
            hand0, hand1 = [led] + filler[:2], [follow] + filler[2:4]
        else:
            hand0, hand1 = [follow] + filler[:2], [led] + filler[2:4]
        follower_wins = independent_follower_wins(led, follow, trump)
        expected_winner = (1 - leader) if follower_wins else leader
        pts = independent_points(led) + independent_points(follow)
        expected_points = (pts, 0) if expected_winner == 0 else (0, pts)
        expected_result = 2 if pts == 0 else expected_winner

        vec = VecBriscola(1, seed=0, reward="win", auto_reset=False)
        vec.set_state(0, mask(hand0), mask(hand1), [], briscola_card, NONE_CARD, leader, 0, 0, 19)
        o1 = vec.step(np.array([led], dtype=np.int64))
        o2 = vec.step(np.array([follow], dtype=np.int64))
        fs = vec.full_state()
        ok = (
            int(o1.next_seat[0]) == 1 - leader
            and int(o1.trick_winner[0]) == NO_SEAT
            and not bool(o1.done[0])
            and int(o2.trick_winner[0]) == expected_winner
            and tuple(int(x) for x in o2.points[0]) == expected_points
            and bool(o2.done[0])
            and int(o2.next_seat[0]) == NO_SEAT
            and int(fs["result"][0]) == expected_result
        )
        bad += 0 if ok else 1
        checked += 1
    a.check(sec, f"engine state machine resolves {checked} random single-trick positions (winner, points, result, turn order)",
            bad == 0, f"mismatches={bad}")


# ---------------------------------------------------------------------------
# 3. Rule probes through the real engine (and the reference oracle)
# ---------------------------------------------------------------------------

def audit_rule_probes(a: Audit) -> None:
    sec = "rules"
    a.section("Rule probes on the real Rust engine")

    # --- no obligation to follow suit / to trump ---
    hand0, hand1 = [10, 33, 31], [11, 0, 32]  # seat 1 holds 3 Coppe (led suit) and A Denari (trump)
    ref, vec, trace = run_scenario(hand0=hand0, hand1=hand1, stock=[], briscola_card=0, leader=0,
                                   actions=[10, 32], tricks_done=19)
    remaining1 = int(onehot_to_bits(vec.full_state()["hands"][0])[1])
    a.check(sec, "no follow-suit obligation: follower may discard off-suit while holding the led suit",
            ref.last_trick_winner == 0 and int(trace[-1][1].trick_winner[0]) == 0 and remaining1 == mask([11, 0]),
            "leader's A Coppe wins; follower keeps 3 Coppe and A Denari")
    ref, vec, trace = run_scenario(hand0=hand0, hand1=hand1, stock=[], briscola_card=0, leader=0,
                                   actions=[10, 0], tricks_done=19)
    a.check(sec, "no follow-suit obligation: follower may ruff with a trump instead of following suit",
            ref.last_trick_winner == 1 and tuple(ref.points) == (0, 22) and int(trace[-1][1].trick_winner[0]) == 1,
            "A Denari (trump) beats A Coppe, +22 points to seat 1")
    ref, vec, trace = run_scenario(hand0=[10, 30, 31], hand1=[11, 0, 32], stock=[], briscola_card=0, leader=0,
                                   actions=[10, 11], tricks_done=19)
    a.check(sec, "follower may play the led suit even when holding a trump", ref.last_trick_winner == 0,
            "3 Coppe loses to A Coppe; A Denari stays in hand")

    # --- draw order: winner first, then loser (best-of-2 determines who draws) ---
    hand0, hand1, stock2 = [11, 33, 36], [29, 34, 35], [20, 1, 2]
    for leader, actions, label in ((0, [11, 29], "follower wins"), (1, [29, 11], "leader wins")):
        ref, vec, trace = run_scenario(hand0=hand0, hand1=hand1, stock=stock2, briscola_card=20, leader=leader,
                                       actions=actions, tricks_done=3)
        ok = (
            ref.last_trick_winner == 1
            and sorted(ref.hands[1]) == [2, 34, 35]  # winner drew the top card 2 first
            and sorted(ref.hands[0]) == [1, 33, 36]  # loser drew 1 second
            and ref.stock == [20]
            and ref.leader == 1
            and int(trace[-1][1].next_seat[0]) == 1
        )
        a.check(sec, f"draw phase: winner draws first, then loser ({label})", ok,
                "seat 1 drew 2, seat 0 drew 1, briscola 20 stays at the bottom; winner leads")

    # --- exposed briscola: face-up until drawn last, after trick 17 ---
    hand0, hand1, stock = [29, 34, 35], [11, 33, 36], [20, 39]
    ref, vec_ref, trace = run_scenario(hand0=hand0, hand1=hand1, stock=stock, briscola_card=20, leader=0,
                                       actions=[29, 11, 39, 20], tricks_done=16)
    vec = VecBriscola(1, seed=0, auto_reset=False)
    vec.set_state(0, mask(hand0), mask(hand1), stock, 20, NONE_CARD, 0, 0, 0, 16)
    obs0, _, _ = vec.observe()
    o1 = vec.step(np.array([29], dtype=np.int64))
    o2 = vec.step(np.array([11], dtype=np.int64))
    fs17 = vec.full_state()
    h17 = onehot_to_bits(fs17["hands"][0])
    o3 = vec.step(np.array([39], dtype=np.int64))
    o4 = vec.step(np.array([20], dtype=np.int64))
    fs18 = vec.full_state()
    exposed_ok = (
        obs0[0, OFF_BRISCOLA_CARD + 20] == 1.0
        and o1.obs[0, OFF_BRISCOLA_CARD + 20] == 1.0
        and not o2.obs[0, OFF_BRISCOLA_CARD:OFF_BRISCOLA_CARD + 40].any()
        and o2.obs[0, OFF_SEEN + 20] == 1.0
        and o2.obs[0, OFF_STOCK_FRAC] == np.float32(0.0)  # stock empty after trick 17
    )
    order_ok = (
        int(h17[0]) == mask([34, 35, 39])  # winner seat 0 drew 39 first
        and int(h17[1]) == mask([20, 33, 36])  # loser seat 1 drew the briscola 20 last
        and int(fs17["stock_len"][0]) == 0
        and int(fs17["tricks_done"][0]) == 17
        and not bool(fs17["done"][0])
    )
    briscola_ok = (
        int(o3.next_seat[0]) == 1
        and int(o3.trick_winner[0]) == NO_SEAT
        and int(o4.trick_winner[0]) == 1
        and tuple(int(x) for x in o4.points[0]) == (10, 11)
        and int(fs18["tricks_done"][0]) == 18
        and not bool(fs18["done"][0])
    )
    a.check(sec, "exposed briscola is drawn last, by the loser of trick 17", order_ok,
            "stock [20, 39]: winner drew 39, loser drew 20; stock empty after trick 17")
    a.check(sec, "exposed-briscola observation is set while in stock and zero once drawn; seen keeps the briscola",
            exposed_ok)
    a.check(sec, "the drawn briscola is a normal trump card (2 Spade wins trick 18 with A Spade, +11 for seat 1)",
            briscola_ok and ref.points == [10, 11] and ref.tricks_done == 18)

    # --- no draws in tricks 18, 19, 20; game ends after trick 20 ---
    ref = reference.make_custom_state([0, 1, 2], [10, 11, 12], [], briscola_card=30, leader=0, tricks_done=17)
    vec = VecBriscola(1, seed=0, auto_reset=False)
    vec.set_state(0, mask([0, 1, 2]), mask([10, 11, 12]), [], 30, NONE_CARD, 0, 0, 0, 17)
    actions = [0, 10, 1, 11, 2, 12]
    exp_done = [False, False, False, False, False, True]
    exp_sizes = [(2, 3), (2, 2), (1, 2), (1, 1), (0, 1), (0, 0)]
    ok = True
    for i, card in enumerate(actions):
        res = reference.step(ref, card)
        out = vec.step(np.array([card], dtype=np.int64))
        ok &= bool(out.done[0]) == res.done == exp_done[i]
        ok &= (len(ref.hands[0]), len(ref.hands[1])) == exp_sizes[i]
        ok &= tuple(int(x) for x in out.points[0]) == tuple(res.points)
        ok &= int(out.trick_winner[0]) == (NO_SEAT if res.trick_winner is None else res.trick_winner)
    ok &= ref.done and ref.points == [50, 0] and ref.tricks_done == 20 and int(out.trick_winner[0]) == 0
    a.check(sec, "no draws in tricks 18-20 (hand sizes 3->2->1->0); the game ends exactly after trick 20", ok,
            "points from these three tricks = 22 + 20 + 8 = 50 for seat 0")

    # --- 60-60 tie ---
    tie_ok = True
    for reward_mode in ("win", "margin"):
        ref, vec, trace = run_scenario(hand0=[29], hand1=[11], stock=[], briscola_card=11, leader=0,
                                       actions=[29, 11], points=(60, 50), tricks_done=19, reward=reward_mode)
        res, out = trace[-1]
        tie_ok &= (
            ref.done and ref.points == [60, 60] and ref.last_trick_winner == 1
            and res.rewards == [0.0, 0.0]
            and bool(out.done[0]) and out.rewards[0].tolist() == [0.0, 0.0]
            and int(vec.full_state()["result"][0]) == 2
        )
    # A real random-legal game ending 60-60, found through the oracle.
    found_tie = None
    for seed in range(5000):
        st, acts, _ = _reference_random_game(seed)
        if st.points == [60, 60]:
            found_tie = (seed, acts)
            break
    if found_tie is not None:
        seed, acts = found_tie
        v = VecBriscola(1, seed=0, reward="win", auto_reset=False)
        v.reset(seeds=[seed])
        for card in acts:
            o = v.step(np.array([card], dtype=np.int64))
        tie_ok &= (tuple(int(x) for x in o.points[0]) == (60, 60) and o.rewards[0].tolist() == [0.0, 0.0]
                   and bool(o.done[0]) and int(v.full_state()["result"][0]) == 2)
    a.check(sec, "a 60-60 tie is reported as a draw with zero reward in both reward modes (crafted and real game)",
            tie_ok and found_tie is not None, f"real tie seed={found_tie[0] if found_tie else None}" if found_tie else "no tie found")

    # --- full games: 40 decisions, 20 tricks, every card once, 120 points, leader = previous winner ---
    ng = 150
    bad = 0
    for seed in range(ng):
        ref = reference.new_game(seed, env_index=0, game_counter=0)
        vec = VecBriscola(1, seed=0, reward="win", auto_reset=False)
        vec.reset(seeds=[seed])
        py_rng = random.Random(seed ^ 0xBEEF)
        played = set()
        tricks = 0
        plies = 0
        ok = True
        while not ref.done:
            a_card = py_rng.choice(sorted(ref.hands[ref.to_act]))
            ok &= a_card not in played
            played.add(a_card)
            actor = ref.to_act
            res = reference.step(ref, a_card)
            out = vec.step(np.array([a_card], dtype=np.int64))
            plies += 1
            ok &= tuple(int(x) for x in out.points[0]) == tuple(ref.points)
            ok &= bool(out.done[0]) == ref.done
            ok &= bool(np.allclose(out.rewards[0].sum(), 0.0))
            if res.trick_winner is not None:
                tricks += 1
                ok &= int(out.trick_winner[0]) == res.trick_winner
                if not ref.done:
                    # winner of the trick leads the next one
                    ok &= int(out.next_seat[0]) == res.trick_winner and ref.to_act == res.trick_winner
                else:
                    ok &= np.array_equal(out.rewards[0], np.array(res.rewards, dtype=np.float32))
            else:
                ok &= int(out.next_seat[0]) == 1 - actor and int(out.trick_winner[0]) == NO_SEAT
                ok &= out.rewards[0].tolist() == [0.0, 0.0]
        fs = vec.full_state()
        expected_result = 0 if ref.points[0] > ref.points[1] else (1 if ref.points[1] > ref.points[0] else 2)
        ok &= (
            plies == 40 and tricks == 20 and ref.tricks_done == 20
            and len(played) == 40 and sum(ref.points) == 120
            and int(fs["result"][0]) == expected_result
        )
        bad += 0 if ok else 1
    a.check(sec, f"{ng} full games: 40 decisions, 20 tricks, every card played once, 120 points, winner leads next",
            bad == 0, f"mismatches={bad}")

    # --- rewards: zero-sum, only on done, correct values (batched, both modes) ---
    reward_ok = True
    for reward_mode in ("win", "margin"):
        v = VecBriscola(8, seed=3, reward=reward_mode, auto_reset=True)
        step = v.reset()
        rng = np.random.default_rng(1)
        n_done = 0
        for _ in range(120):
            step = v.step(_random_actions(step.mask, rng))
            reward_ok &= bool(np.all(step.rewards[~step.done] == 0.0))
            reward_ok &= bool(np.allclose(step.rewards.sum(axis=1), 0.0, atol=1e-6))
            for i in np.flatnonzero(step.done):
                n_done += 1
                p = step.points[i].astype(np.int64)
                reward_ok &= int(p.sum()) == 120
                if reward_mode == "win":
                    exp = [1.0, -1.0] if p[0] > p[1] else ([-1.0, 1.0] if p[1] > p[0] else [0.0, 0.0])
                else:
                    exp = [(p[0] - p[1]) / 120.0, (p[1] - p[0]) / 120.0]
                reward_ok &= bool(np.allclose(step.rewards[i], exp, atol=1e-6))
        reward_ok &= n_done >= 8
    a.check(sec, "rewards are zero-sum, zero unless done, and follow the win/margin formulas", reward_ok)


def _reference_random_game(seed: int):
    state = reference.new_game(seed, env_index=0, game_counter=0)
    rng = random.Random(seed)
    actions = []
    results = []
    while not state.done:
        a = reference.random_action(state, rng)
        actions.append(a)
        results.append(reference.step(state, a))
    return state, actions, results


# ---------------------------------------------------------------------------
# 4. Deal, RNG and shuffle quality
# ---------------------------------------------------------------------------

def audit_deal(a: Audit, quick: bool = False) -> None:
    sec = "deal"
    a.section("Deal, RNG stream and shuffle quality")
    n = 500 if quick else 1000
    vec = VecBriscola(n, seed=0, auto_reset=False)
    vec.reset(seeds=list(range(n)))
    fs = vec.full_state()
    hand_bits = onehot_to_bits(fs["hands"])
    mismatches = 0
    perms_ok = True
    for i in range(n):
        ref = reference.new_game(i, env_index=i, game_counter=0)
        sl = int(fs["stock_len"][i])
        stack = list(reversed([int(c) for c in fs["stock_order"][i, :sl]]))
        ok = (
            int(hand_bits[i, 0]) == mask(ref.hands[0])
            and int(hand_bits[i, 1]) == mask(ref.hands[1])
            and stack == ref.stock
            and int(fs["briscola_card"][i]) == ref.briscola_card
            and int(fs["next_seat"][i]) == ref.leader
            and sl == 34
        )
        mismatches += 0 if ok else 1
        all_cards = ref.hands[0] + ref.hands[1] + ref.stock
        perms_ok &= sorted(all_cards) == list(range(40))
        perms_ok &= sum(independent_points(c) for c in all_cards) == 120
    a.check(sec, f"{n} deals match the reference exactly (hands, briscola, stock order, starting leader)",
            mismatches == 0, f"mismatches={mismatches}")
    a.check(sec, "every deal is a permutation of the 40 cards (3+3 dealt, 34 stock incl. briscola), 120 points",
            perms_ok)

    # Shuffle uniformity: chi-square goodness-of-fit with deterministic seeds.
    rounds = 10 if quick else 20
    bn = 1024
    bris = np.zeros(40, dtype=np.int64)
    first_draw = np.zeros(40, dtype=np.int64)
    leaders = np.zeros(2, dtype=np.int64)
    hand0_counts = np.zeros(40, dtype=np.int64)
    hand1_counts = np.zeros(40, dtype=np.int64)
    layout_ok = True
    deals = 0
    for r in range(rounds):
        v = VecBriscola(bn, seed=5000 + r, auto_reset=False)
        v.reset(seeds=list(range(r * bn, (r + 1) * bn)))
        f = v.full_state()
        sl = f["stock_len"].astype(np.int64)
        so = f["stock_order"].astype(np.int64)
        idx = np.arange(bn)
        bris_col = f["briscola_card"].astype(np.int64)
        first = so[idx, 0]
        last_valid = so[idx, sl - 1]
        layout_ok &= bool(np.all(last_valid == bris_col))  # briscola is drawn last
        layout_ok &= bool(np.all(first != bris_col))  # never drawn first (34 cards in stock)
        layout_ok &= bool(np.all(sl == 34))
        bris += np.bincount(bris_col, minlength=40)
        first_draw += np.bincount(first, minlength=40)
        leaders += np.bincount(f["next_seat"].astype(np.int64), minlength=2)
        hand0_counts += f["hands"][:, 0, :].sum(axis=0).astype(np.int64)
        hand1_counts += f["hands"][:, 1, :].sum(axis=0).astype(np.int64)
        deals += bn
    a.check(sec, "briscola is always the last card in the draw order and never the first drawn", layout_ok)
    # chi-square df=39: mean 39, sd 8.8 -> threshold 100 is ~7 sigma (p ~ 1e-7)
    thresh = 100.0
    c_bris = _chi2(bris, deals / 40.0)
    c_first = _chi2(first_draw, deals / 40.0)
    c_h0 = _chi2(hand0_counts, deals * 3 / 40.0)
    c_h1 = _chi2(hand1_counts, deals * 3 / 40.0)
    c_lead = _chi2(leaders, deals / 2.0)
    a.check(sec, f"shuffle uniformity over {deals} deals: briscola card counts chi2={c_bris:.1f} (df=39, threshold {thresh:.0f})",
            c_bris < thresh, f"min={int(bris.min())}, max={int(bris.max())}, expected={deals / 40:.1f}")
    a.check(sec, f"shuffle uniformity: first-drawn card counts chi2={c_first:.1f} (df=39, threshold {thresh:.0f})",
            c_first < thresh, f"min={int(first_draw.min())}, max={int(first_draw.max())}")
    a.check(sec, f"shuffle uniformity: seat hand membership chi2 seat0={c_h0:.1f}, seat1={c_h1:.1f} (df=39, threshold {thresh:.0f})",
            c_h0 < thresh and c_h1 < thresh)
    a.check(sec, f"starting leader is uniform 50/50: seat0={int(leaders[0])}, seat1={int(leaders[1])}, chi2={c_lead:.2f} (df=1, threshold 25)",
            c_lead < 25.0)

    v1 = VecBriscola(4, seed=42, auto_reset=False)
    v1.reset(seeds=[7, 7, 7, 7])
    v2 = VecBriscola(4, seed=42, auto_reset=False)
    v2.reset(seeds=[7, 7, 7, 7])
    f1, f2 = v1.full_state(), v2.full_state()
    a.check(sec, "reset(seeds=...) is deterministic: same seeds -> identical deals and state",
            all(np.array_equal(f1[k], f2[k]) for k in f1))
    h = onehot_to_bits(f1["hands"])
    a.check(sec, "same base seed at different env indices gives different deals (env index is mixed into the seed)",
            len({int(x) for x in h[:, 0]}) > 1 and len({int(x) for x in f1["briscola_card"]}) > 1)


# ---------------------------------------------------------------------------
# 5. Differential simulation against the pure-Python oracle
# ---------------------------------------------------------------------------

def audit_differential(a: Audit, games: int, base_seed: int) -> None:
    sec = "differential"
    a.section(f"Differential simulation: {games} random-legal games vs pure-Python reference")
    vec = VecBriscola(1, seed=0, reward="win", auto_reset=False)
    mismatches = 0
    decisions = 0
    first_bad = None
    for g in range(games):
        seed = base_seed + g
        ref = reference.new_game(seed, env_index=0, game_counter=0)
        vec.reset(seeds=[seed])
        obs, mrow, sea = vec.observe()
        if not (
            np.array_equal(obs[0], expected_obs_from_reference(ref))
            and int(sea[0]) == ref.to_act
            and np.array_equal(mrow[0], _ref_mask(ref))
        ):
            mismatches += 1
            first_bad = first_bad or (seed, "initial")
        rng = random.Random(0xABCD + seed)
        while not ref.done:
            card = rng.choice(sorted(ref.hands[ref.to_act]))
            res = reference.step(ref, card)
            out = vec.step(np.array([card], dtype=np.int64))
            decisions += 1
            ok = (
                np.array_equal(out.obs[0], expected_obs_from_reference(ref))
                and np.array_equal(out.mask[0], _ref_mask(ref))
                and int(out.next_seat[0]) == (NO_SEAT if ref.done else ref.to_act)
                and bool(out.done[0]) == ref.done
                and tuple(int(x) for x in out.points[0]) == tuple(ref.points)
                and int(out.trick_winner[0]) == (NO_SEAT if res.trick_winner is None else res.trick_winner)
                and np.allclose(out.rewards[0], np.array(res.rewards, dtype=np.float32), atol=1e-6, rtol=0)
            )
            if not ok:
                mismatches += 1
                first_bad = first_bad or (seed, decisions)
                break
        fs = vec.full_state()
        if int(fs["result"][0]) != reference.result_seat(tuple(ref.points)):
            mismatches += 1
            first_bad = first_bad or (seed, "result")
    detail = f"mismatches={mismatches}, decisions={decisions}"
    if first_bad:
        detail += f", first at {first_bad}"
    a.check(
        sec,
        f"{games} games ({decisions} decisions): full 171-float obs, mask, next seat, points, trick winner, done, rewards and result identical on every step",
        mismatches == 0,
        detail,
    )


# ---------------------------------------------------------------------------
# 6. Hidden-information leakage fuzz
# ---------------------------------------------------------------------------

def audit_leakage(a: Audit, trials: int) -> None:
    sec = "leakage"
    a.section(f"Hidden-information leakage fuzz ({trials} random public states x 2 completions)")
    rng = np.random.default_rng(777)
    bad = 0
    bad_expected = 0
    hidden_was_different = 0
    for _ in range(trials):
        st = random_consistent_state(rng)
        seat = st["seat"]
        h0_a = st["own"] if seat == 0 else st["opp_a"]
        h1_a = st["opp_a"] if seat == 0 else st["own"]
        h0_b = st["own"] if seat == 0 else st["opp_b"]
        h1_b = st["opp_b"] if seat == 0 else st["own"]
        table_raw = NONE_CARD if st["table"] is None else st["table"]
        vec = VecBriscola(2, seed=0, auto_reset=False)
        vec.set_state(0, mask(h0_a), mask(h1_a), st["stock_a"], st["briscola"], table_raw, st["leader"],
                      st["points"][0], st["points"][1], st["tricks_done"], seen=st["seen"])
        vec.set_state(1, mask(h0_b), mask(h1_b), st["stock_b"], st["briscola"], table_raw, st["leader"],
                      st["points"][0], st["points"][1], st["tricks_done"], seen=st["seen"])
        obs, mrow, sea = vec.observe()
        fs = vec.full_state()
        hidden_seat = 1 - seat  # the opponent of the acting seat
        hidden_was_different += int(
            not np.array_equal(fs["hands"][0, hidden_seat], fs["hands"][1, hidden_seat])
            and not np.array_equal(fs["stock_order"][0], fs["stock_order"][1])
        )
        if not (obs[0].tobytes() == obs[1].tobytes() and np.array_equal(mrow[0], mrow[1]) and sea[0] == sea[1]):
            bad += 1
            continue
        # Cross-check the observation against the public fields via the reference.
        ref = reference.make_custom_state(
            h0_a, h1_a, st["stock_a"], briscola_card=st["briscola"], leader=st["leader"],
            table_card=st["table"], points=list(st["points"]), tricks_done=st["tricks_done"],
        )
        ref.touched = st["seen_cards"]
        if not np.array_equal(obs[0], expected_obs_from_reference(ref)):
            bad_expected += 1
    a.check(sec, f"{trials} random public states: two completions with different opponent hand / stock order give byte-identical obs and masks",
            bad == 0 and hidden_was_different == trials, f"violations={bad}, hidden differed in {hidden_was_different}/{trials}")
    a.check(sec, "those observations equal the observation rebuilt from the public fields alone (reference encoder)",
            bad_expected == 0, f"mismatches={bad_expected}")


# ---------------------------------------------------------------------------
# 7. Batched semantics
# ---------------------------------------------------------------------------

def audit_batch(a: Audit, quick: bool = False) -> None:
    sec = "batch"
    a.section("Batch semantics: determinism, independence, auto-reset, errors, fuzz")
    n = 8
    seed = 123
    va = VecBriscola(n, seed=seed, reward="margin", auto_reset=True)
    vb = VecBriscola(n, seed=seed, reward="margin", auto_reset=True)
    sa, sb = va.reset(), vb.reset()
    rng = np.random.default_rng(0)
    deterministic = True
    zero_sum = True
    only_done = True
    stream_ok = True
    done_counts = np.zeros(n, dtype=int)
    steps = 40 * 3
    for _ in range(steps):
        for f in ("obs", "mask", "next_seat", "done", "rewards", "points", "trick_winner"):
            deterministic &= bool(np.array_equal(getattr(sa, f), getattr(sb, f)))
        actions = _random_actions(sa.mask, rng)
        sa = va.step(actions)
        sb = vb.step(actions)
        zero_sum &= bool(np.allclose(sa.rewards.sum(axis=1), 0.0, atol=1e-6))
        only_done &= bool(np.all(sa.rewards[~sa.done] == 0.0))
        for i in np.flatnonzero(sa.done):
            done_counts[i] += 1
            ref = reference.new_game(seed, env_index=int(i), game_counter=int(done_counts[i]))
            stream_ok &= bool(
                np.array_equal(sa.obs[i], expected_obs_from_reference(ref))
                and int(sa.next_seat[i]) == ref.to_act
                and int(sa.points[i].sum()) == 120
                and abs(float(sa.rewards[i].sum())) < 1e-6
            )
    done_events = int(done_counts.sum())
    a.check(sec, f"two same-seed batches are bit-identical over {steps} steps (margin mode, auto-reset)", deterministic)
    a.check(sec, "rewards are zero-sum and zero unless done", zero_sum and only_done)
    a.check(sec, f"auto-reset: {done_events} game ends; every fresh deal equals the reference game_seed(seed, slot, counter)",
            stream_ok and bool(np.all(done_counts == 3)), f"done per slot={done_counts.tolist()}")

    # --- slot independence ---
    def trace(vec, slot, n_steps, others, np_seed):
        step = vec.reset()
        r = np.random.default_rng(np_seed)
        rec = {k: [] for k in ("obs", "mask", "seat", "done", "rewards", "points", "tw")}
        for _ in range(n_steps):
            if others == "greedy":
                acts = vec.greedy_actions()
            else:
                acts = _random_actions(step.mask, r)
            acts[slot] = int(greedy_from_obs(step.obs[slot], step.mask[slot]))
            step = vec.step(acts)
            rec["obs"].append(step.obs[slot].copy())
            rec["mask"].append(step.mask[slot].copy())
            rec["seat"].append(int(step.next_seat[slot]))
            rec["done"].append(bool(step.done[slot]))
            rec["rewards"].append(step.rewards[slot].copy())
            rec["points"].append(step.points[slot].copy())
            rec["tw"].append(int(step.trick_winner[slot]))
        return {k: np.asarray(v) for k, v in rec.items()}

    steps = 160 if quick else 280
    base = trace(VecBriscola(16, seed=321), 5, steps, "greedy", 0)
    indep = True
    for r in range(3):
        variant = trace(VecBriscola(16, seed=321), 5, steps, "random", r)
        indep &= all(np.array_equal(base[k], variant[k]) for k in base)
    a.check(sec, f"slot 5's {steps}-step trace is unchanged when the other 15 slots play different actions", indep)
    t4 = trace(VecBriscola(4, seed=321), 2, steps, "greedy", 0)
    t32 = trace(VecBriscola(32, seed=321), 2, steps, "greedy", 0)
    t1 = trace(VecBriscola(1, seed=321), 0, steps, "greedy", 0)
    t32s0 = trace(VecBriscola(32, seed=321), 0, steps, "greedy", 0)
    same_slot = all(np.array_equal(t4[k], t32[k]) for k in t4)
    same_slot0 = all(np.array_equal(t1[k], t32s0[k]) for k in t1)
    a.check(sec, "slot trajectories do not depend on batch size (slot 2: n=4 vs n=32; slot 0: n=1 vs n=32)",
            same_slot and same_slot0)

    # --- invalid actions leave the batch unchanged and name the env index ---
    v = VecBriscola(3, seed=5, auto_reset=False)
    v.reset()
    v.step(v.greedy_actions())
    before = {k: x.copy() for k, x in v.full_state().items()}
    _, m, _ = v.observe()
    bad_actions = v.greedy_actions()
    missing = int(np.flatnonzero(~m[1])[0])
    bad_actions[1] = missing
    err_ok = False
    try:
        v.step(bad_actions)
    except ValueError as exc:
        err_ok = "env 1" in str(exc) and "not in the acting seat" in str(exc)
    unchanged = all(np.array_equal(before[k], v.full_state()[k]) for k in before)
    a.check(sec, "an invalid card raises ValueError naming the env index and mutates no slot", err_ok and unchanged,
            f"missing card {missing} for env 1")

    # --- random-legal fuzz: obs/mask/points/reward invariants ---
    v = VecBriscola(16, seed=7, reward="win", auto_reset=True)
    step = v.reset()
    rng = np.random.default_rng(3)
    inv = True
    total_done = 0
    fuzz_steps = 160
    for _ in range(fuzz_steps):
        step = v.step(_random_actions(step.mask, rng))
        total_done += int(step.done.sum())
        inv &= bool(np.all(np.isfinite(step.obs)) and np.all((step.obs >= 0.0) & (step.obs <= 1.0)))
        inv &= bool(np.array_equal(step.obs[:, OFF_HAND:OFF_HAND + 40] > 0.5, step.mask))
        inv &= bool(np.all((step.mask.sum(axis=1) >= 1) & (step.mask.sum(axis=1) <= 3)))
        inv &= bool(np.all(step.points.sum(axis=1) <= 120))
        inv &= bool(np.all(step.points[step.done].sum(axis=1) == 120))
        inv &= bool(np.allclose(step.rewards.sum(axis=1), 0.0, atol=1e-6))
        inv &= bool(np.all(step.rewards[~step.done] == 0.0))
        inv &= bool(np.all(step.trick_winner <= 2) and np.all(step.next_seat <= 1))
    a.check(sec, f"random-legal fuzz: {16 * fuzz_steps} decisions keep all obs/mask/points/reward invariants",
            inv and total_done == 16 * (fuzz_steps // 40), f"games finished={total_done}")

    # --- dense per-trick reward modes ---
    dense_ok = True
    for mode in ("trick_points", "trick_margin"):
        vp = VecBriscola(8, seed=3, reward=mode, auto_reset=True)
        sv = vp.reset()
        rng_d = np.random.default_rng(1)
        total = np.zeros((8, 2), dtype=np.float64)
        for _ in range(40):
            sv = vp.step(_random_actions(sv.mask, rng_d))
            if mode == "trick_margin":
                dense_ok &= bool(np.all(sv.rewards.sum(axis=1) == 0.0))
            else:
                dense_ok &= bool(np.all(sv.rewards >= 0.0))
            # Steps where only the leader played (trick still open) pay nothing.
            dense_ok &= bool(np.all(sv.rewards[sv.trick_winner == 2] == 0.0))
            total += sv.rewards
        p = sv.points.astype(np.float64)
        if mode == "trick_points":
            dense_ok &= bool(np.allclose(total[:, 0], p[:, 0] / 120.0, atol=1e-5))
            dense_ok &= bool(np.allclose(total[:, 1], p[:, 1] / 120.0, atol=1e-5))
        else:
            d = (p[:, 0] - p[:, 1]) / 120.0
            dense_ok &= bool(np.allclose(total[:, 0], d, atol=1e-5))
            dense_ok &= bool(np.allclose(total[:, 1], -d, atol=1e-5))
        dense_ok &= bool(sv.done.all())
    a.check(sec, "dense reward modes: trick_points return = own points/120, trick_margin return = margin; open-trick steps pay 0",
            dense_ok)

    # --- sample_games fast path ---
    pts, res = sample_games(20_000, seed=99, policy="random")
    ok = (
        pts.shape == (20_000, 2)
        and bool(np.all(pts.sum(axis=1) == 120))
        and bool(np.all(res[pts[:, 0] > pts[:, 1]] == 0))
        and bool(np.all(res[pts[:, 1] > pts[:, 0]] == 1))
        and bool(np.all(pts[res == 2] == 60))
    )
    a.check(sec, "sample_games(20000, 'random'): points sum to 120, results match the score, ties are 60-60", ok,
            f"ties={int((res == 2).sum())}")


# ---------------------------------------------------------------------------
# 8. Non-RL Game facade
# ---------------------------------------------------------------------------

def audit_game_facade(a: Audit) -> None:
    sec = "game"
    a.section("Non-RL Game facade: rules, history and JSON round-trip")
    ok = True
    for seed in range(5):
        g = Game(seed=seed)
        ref = reference.new_game(seed, env_index=0, game_counter=0)
        g_ok = [c.id for c in g.legal_moves] == sorted(ref.hands[ref.to_act])
        while not g.is_over:
            card = reference.greedy_action(ref)
            ev = g.play(card)
            res = reference.step(ref, card)
            g_ok &= (
                ev.seat == g.history[-1].seat
                and ev.trick_winner == res.trick_winner
                and ev.points == tuple(res.points)
                and ev.done == res.done
                and ev.next_seat == (None if ref.done else ref.to_act)
            )
        g_ok &= g.scores == tuple(ref.points) and sum(g.scores) == 120
        g_ok &= g.winner == reference.result_seat(tuple(ref.points))
        ok &= g_ok
    a.check(sec, "Game matches the reference over 5 full greedy games (legal moves, events, scores, winner)", ok)

    g = Game(seed=3)
    rng = random.Random(3)
    for _ in range(17):
        g.play(rng.choice(g.legal_ids()))
    g2 = Game.from_dict(json.loads(json.dumps(g.to_dict())))
    rt_ok = g2.position == g.position and g2.history == g.history
    rng2 = random.Random(77)
    while not g.is_over:
        mv = rng2.choice(g.legal_ids())
        rt_ok &= g.play(mv) == g2.play(mv)
    rt_ok &= g2.scores == g.scores and g2.winner == g.winner
    a.check(sec, "Game.to_dict() -> JSON -> Game.from_dict() mid-game continues identically to the end", rt_ok)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=3000, help="differential games vs the Python reference (default 3000; pytest cross-check runs 50,000)")
    parser.add_argument("--seed", type=int, default=1000, help="base seed for the differential games")
    parser.add_argument("--leak-trials", type=int, default=250, help="random public states for the leakage fuzz")
    parser.add_argument("--quick", action="store_true", help="shorter run (CI)")
    parser.add_argument("--json", default=None, help="write the full report as JSON")
    args = parser.parse_args()
    if args.games < 1 or args.leak_trials < 1:
        parser.error("--games and --leak-trials must be >= 1")
    games = min(args.games, 800) if args.quick else args.games
    trials = min(args.leak_trials, 60) if args.quick else args.leak_trials

    a = Audit()
    print("briscola_vec rule audit")
    audit_deck(a)
    audit_trick_resolution(a)
    audit_rule_probes(a)
    audit_deal(a, quick=args.quick)
    audit_differential(a, games, args.seed)
    audit_leakage(a, trials)
    audit_batch(a, quick=args.quick)
    audit_game_facade(a)
    passed, failed = a.summary()
    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "passed": passed,
                    "failed": failed,
                    "elapsed_s": round(time.time() - a.t0, 2),
                    "args": vars(args),
                    "results": a.results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
