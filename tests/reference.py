"""Dead-simple pure-Python reference implementation of 2-player Briscola.

This module is the correctness oracle for the Rust engine. It is written for
obviousness, not speed: plain lists, plain loops, no bit tricks, no numpy.
The exact rules are documented in docs/rules.md; the exact RNG stream (so
that deals match the Rust engine seed-for-seed) is documented there too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

MASK64 = (1 << 64) - 1

SUITS = ("Denari", "Coppe", "Spade", "Bastoni")
RANK_NAMES = ("A", "3", "K", "Q", "J", "7", "6", "5", "4", "2")  # index = s

POINTS_BY_S = (11, 10, 4, 3, 2, 0, 0, 0, 0, 0)
TOTAL_POINTS = 120

# Precomputed per-card tables (id = suit * 10 + s).
POINTS = tuple(POINTS_BY_S[card % 10] for card in range(40))
SUIT = tuple(card // 10 for card in range(40))
STRENGTH = tuple(card % 10 for card in range(40))


def card_name(card: int) -> str:
    return f"{RANK_NAMES[card % 10]} of {SUITS[card // 10]}"


# ---------------------------------------------------------------------------
# RNG (must match crates/briscola-core/src/rng.rs exactly)
# ---------------------------------------------------------------------------

def mix64(z: int) -> int:
    z &= MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def game_seed(base: int, env_index: int, game_counter: int) -> int:
    base, env_index, game_counter = int(base), int(env_index), int(game_counter)
    h = mix64((base + 0x9E3779B97F4A7C15) & MASK64)
    h = mix64(h ^ ((env_index * 0xD1B54A32D192ED03) & MASK64))
    h = mix64(h ^ ((game_counter * 0x94D049BB133111EB) & MASK64))
    return h


class SplitMix64:
    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        return mix64(self.state)

    def bounded(self, bound: int) -> int:
        """Uniform integer in [0, bound). Lemire's unbiased method."""
        assert bound >= 1
        x = self.next_u64() & 0xFFFFFFFF
        m = x * bound
        low = m & 0xFFFFFFFF
        if low < bound:
            threshold = ((1 << 32) - bound) % bound
            while low < threshold:
                x = self.next_u64() & 0xFFFFFFFF
                m = x * bound
                low = m & 0xFFFFFFFF
        return m >> 32


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def trick_winner_seat(led: int, follow: int, briscola_suit: int, leader_seat: int) -> int:
    """Return the seat (0/1) that wins the trick led by ``leader_seat``."""
    led_trump = SUIT[led] == briscola_suit
    follow_trump = SUIT[follow] == briscola_suit
    if led_trump or follow_trump:
        if led_trump and follow_trump:
            follower_wins = STRENGTH[follow] < STRENGTH[led]
        else:
            follower_wins = follow_trump
    elif SUIT[follow] == SUIT[led]:
        follower_wins = STRENGTH[follow] < STRENGTH[led]
    else:
        follower_wins = False
    return (leader_seat + 1) % 2 if follower_wins else leader_seat


def reward_for(reward_mode: str, points: Tuple[int, int], done: bool) -> List[float]:
    """Terminal rewards for both seats (zero on non-terminal steps)."""
    if not done:
        return [0.0, 0.0]
    if reward_mode == "margin":
        d = (points[0] - points[1]) / 120.0
        return [d, -d]
    if reward_mode == "win":
        if points[0] > points[1]:
            return [1.0, -1.0]
        if points[1] > points[0]:
            return [-1.0, 1.0]
        return [0.0, 0.0]
    raise ValueError(f"unknown reward mode: {reward_mode!r}")


def result_seat(points: Tuple[int, int]) -> int:
    """0 if seat 0 won, 1 if seat 1 won, 2 for a 60-60 tie."""
    if points[0] > points[1]:
        return 0
    if points[1] > points[0]:
        return 1
    return 2


@dataclass
class GameState:
    hands: List[List[int]]
    stock: List[int]                 # stock[0] is the briscola (bottom); draw with stock.pop()
    briscola_card: int
    briscola_suit: int
    table_card: Optional[int]        # leader's card, None while leading a new trick
    leader: int                      # leader of the current trick
    to_act: int                      # seat that must play next
    points: List[int] = field(default_factory=lambda: [0, 0])
    tricks_done: int = 0
    done: bool = False
    last_trick_winner: Optional[int] = None
    touched: List[int] = field(default_factory=list)  # all cards ever seen in play
    rng: Optional[SplitMix64] = None
    game_counter: int = 0
    env_index: int = 0
    base_seed: int = 0


@dataclass
class StepResult:
    trick_winner: Optional[int]   # winner seat if this play completed a trick, else None
    points: Tuple[int, int]
    done: bool
    rewards: List[float]
    to_act: int
    drawn: Tuple[List[int], List[int]]  # cards drawn by (seat 0, seat 1) on this step


def new_game(seed: int, env_index: int = 0, game_counter: int = 0) -> GameState:
    """Deal a fresh game. ``seed`` is the slot base seed; game k uses
    game_seed(seed, env_index, game_counter)."""
    rng = SplitMix64(game_seed(seed, env_index, game_counter))
    deck = list(range(40))
    for i in range(39, 0, -1):
        j = rng.bounded(i + 1)
        deck[i], deck[j] = deck[j], deck[i]
    hand0 = [deck[0], deck[1], deck[2]]
    hand1 = [deck[3], deck[4], deck[5]]
    briscola_card = deck[6]
    stock = [briscola_card] + [deck[7 + k] for k in range(33)]
    leader = rng.bounded(2)
    state = GameState(
        hands=[sorted(hand0), sorted(hand1)],
        stock=stock,
        briscola_card=briscola_card,
        briscola_suit=briscola_card // 10,
        table_card=None,
        leader=leader,
        to_act=leader,
        touched=[briscola_card],
        rng=rng,
        game_counter=game_counter,
        env_index=env_index,
        base_seed=seed,
    )
    return state


def legal_cards(state: GameState) -> List[int]:
    assert not state.done
    return sorted(state.hands[state.to_act])


def step(state: GameState, card: int, reward_mode: str = "win") -> StepResult:
    """Play ``card`` for state.to_act. Mutates ``state`` in place."""
    if state.done:
        raise ValueError("game is over")
    seat = state.to_act
    if card not in state.hands[seat]:
        raise ValueError(f"seat {seat} holds no card {card}")
    state.hands[seat].remove(card)
    if card not in state.touched:
        state.touched.append(card)

    drawn: Tuple[List[int], List[int]] = ([], [])
    trick_winner: Optional[int] = None

    if state.table_card is None:
        # Leader's play: the trick is now open and the follower acts.
        state.table_card = card
        state.to_act = 1 - seat
        assert not state.done
        return StepResult(None, (state.points[0], state.points[1]), False, [0.0, 0.0], state.to_act, drawn)

    # Follower's play: resolve the trick.
    led = state.table_card
    led_seat = state.leader
    assert seat == 1 - led_seat
    winner = trick_winner_seat(led, card, state.briscola_suit, led_seat)
    trick_winner = winner
    state.last_trick_winner = winner
    state.points[winner] += POINTS[led] + POINTS[card]
    state.tricks_done += 1

    # Draw phase: winner first, then loser, only while the stock is non-empty.
    for draw_seat in (winner, 1 - winner):
        if state.stock:
            c = state.stock.pop()
            state.hands[draw_seat].append(c)
            state.hands[draw_seat].sort()
            drawn[draw_seat].append(c)

    if state.tricks_done == 20:
        state.done = True
        state.table_card = None
        rewards = reward_for(reward_mode, (state.points[0], state.points[1]), True)
        return StepResult(trick_winner, (state.points[0], state.points[1]), True, rewards, state.to_act, drawn)

    state.table_card = None
    state.leader = winner
    state.to_act = winner
    return StepResult(trick_winner, (state.points[0], state.points[1]), False, [0.0, 0.0], state.to_act, drawn)


# ---------------------------------------------------------------------------
# Policies (mirror the Rust implementations in crates/briscola-core)
# ---------------------------------------------------------------------------

def random_action(state: GameState, action_rng) -> int:
    """Uniform random legal card. ``action_rng`` is any object with choice()."""
    return action_rng.choice(legal_cards(state))


def greedy_action(state: GameState) -> int:
    """Documented 1-ply greedy heuristic (see docs/rules.md)."""
    hand = legal_cards(state)
    trump = state.briscola_suit

    def low_point_key(c: int):
        # lowest points, then weakest card (larger s), then smaller id
        return (POINTS[c], -STRENGTH[c], c)

    if state.table_card is not None:
        winners = [
            c for c in hand
            if trick_winner_seat(state.table_card, c, trump, state.leader) == state.to_act
        ]
        if winners:
            return min(winners, key=low_point_key)
        return min(hand, key=low_point_key)

    non_trumps = [c for c in hand if SUIT[c] != trump]
    if non_trumps:
        # highest points, then strongest (smaller s), then smaller id
        return min(non_trumps, key=lambda c: (-POINTS[c], STRENGTH[c], c))
    return min(hand, key=low_point_key)


def play_game(states_seed: int, action_rng, reward_mode: str = "win", env_index: int = 0):
    """Play a full game with random legal actions. Returns (state, history).

    history is a list of (action, StepResult) pairs.
    """
    state = new_game(states_seed, env_index=env_index)
    history = []
    while not state.done:
        action = random_action(state, action_rng)
        result = step(state, action, reward_mode=reward_mode)
        history.append((action, result))
    return state, history


def make_custom_state(
    hand0: List[int],
    hand1: List[int],
    stock: List[int],
    briscola_card: Optional[int] = None,
    leader: int = 0,
    table_card: Optional[int] = None,
    points: Optional[List[int]] = None,
    tricks_done: int = 0,
) -> GameState:
    """Build an arbitrary mid-game state for focused rule tests.

    ``stock`` is in draw order (index -1 drawn first). ``briscola_card``
    defaults to stock[0] when stock is non-empty, otherwise hand1[-1] (only
    used for the trump suit).
    """
    if briscola_card is None:
        briscola_card = stock[0] if stock else 0
    if table_card is None:
        to_act = leader
    else:
        to_act = 1 - leader
    return GameState(
        hands=[sorted(hand0), sorted(hand1)],
        stock=list(stock),
        briscola_card=briscola_card,
        briscola_suit=briscola_card // 10,
        table_card=table_card,
        leader=leader,
        to_act=to_act,
        points=list(points) if points is not None else [0, 0],
        tricks_done=tricks_done,
        # Publicly seen cards start as the exposed briscola (mirrors the engine's `seen`).
        touched=[briscola_card],
    )


if __name__ == "__main__":  # tiny self-check: play one random game with the stdlib RNG
    import random as _random

    st, hist = play_game(0, _random.Random(0))
    print(f"final points {st.points}, tricks {st.tricks_done}, actions {len(hist)}")
