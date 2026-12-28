# Briscola rules (authoritative for this project)

This document is the exact specification implemented by both
`tests/reference.py` (the pure-Python oracle) and `crates/briscola-core`
(the Rust engine). Where traditional Briscola allows table variants, this
document wins.

## Cards

A 40-card Italian deck, 4 suits × 10 ranks.

- Suits: `0 = Denari (Coins)`, `1 = Coppe (Cups)`, `2 = Spade (Swords)`,
  `3 = Bastoni (Batons)`.
- A card is an integer id `card = suit * 10 + s`, where `s` is the strength
  index (`0` = strongest):

  | s | rank | name | points |
  |---|------|------|--------|
  | 0 | A    | Asso | 11 |
  | 1 | 3    | Tre  | 10 |
  | 2 | K    | Re   | 4  |
  | 3 | Q    | Cavallo | 3 |
  | 4 | J    | Fante | 2 |
  | 5 | 7    | Sette | 0 |
  | 6 | 6    | Sei   | 0 |
  | 7 | 5    | Cinque | 0 |
  | 8 | 4    | Quattro | 0 |
  | 9 | 2    | Due   | 0  |

- Points by `s`: `[11, 10, 4, 3, 2, 0, 0, 0, 0, 0]`. Total deck points = 120.
- "Strength" comparisons always mean: larger `s` is weaker, smaller `s` is
  stronger. Card `A` of a suit beats `3` of the same suit.

## Setup (one game)

1. Start with the ordered deck `[0, 1, ..., 39]`.
2. Shuffle uniformly with Fisher–Yates (see "RNG" below for the exact draw
   sequence).
3. Deal 3 cards to seat 0 (`deck[0..3]`), then 3 cards to seat 1
   (`deck[3..6]`).
4. `briscola = deck[6]` is flipped face-up. Its suit `briscola // 10` is the
   trump suit for the whole game. The card itself keeps its printed points and
   strength.
5. The stock is the 34 cards `[briscola, deck[7], deck[8], ..., deck[39]]`:
   the briscola sits at the **bottom** (index 0), the remaining 33 undealt
   cards sit above it. Cards are drawn from the top, i.e. `deck[39]` first and
   the briscola last. After the deal the stock holds 34 cards.
6. The starting leader is drawn uniformly from `{0, 1}` (50/50) using the same
   RNG, *after* the shuffle.

## Trick play

A game has 20 tricks, each made of two card plays.

1. The leader of the trick plays any card from their hand. That card is placed
   face-up on the table.
2. The follower plays any card from their hand. There is **no obligation to
   follow suit** and no obligation to trump.
3. The winner of the trick is decided by these rules, in order:
   1. If either card is a trump (suit == briscola suit), the higher-strength
      trump wins. If both are trumps, the smaller `s` wins.
   2. Otherwise (neither card is a trump), if the follower matched the led
      suit, the higher-strength card wins (smaller `s`).
   3. Otherwise (neither card is a trump and the follower did not match the
      led suit), the leader wins.
4. The winner collects the points of both cards (`points[winner] += pts(led) +
   pts(follow)`). Trick points are added immediately.
5. **Draw phase.** If the stock is non-empty, the winner draws first, then the
   loser. Draws happen after each of the first 17 tricks (2 cards per trick,
   34 cards total). After trick 17 the stock is empty, so tricks 18, 19 and 20
   are played without drawing. The last card drawn is the exposed briscola,
   drawn by the loser of trick 17.
6. The winner of the trick leads the next trick.

Each player therefore plays 3 cards in tricks 1–18 (drawing one card after
each of tricks 1–17) and has 3, 2, 1 cards at the start of tricks 18, 19, 20
respectively.

## End of game

After 20 tricks both hands are empty and all 120 points have been collected.

- Higher total points wins the game.
- 60–60 is a tie ("draw"). Ties are possible and are reported as such
  (`winner = 2`, reward `0` for both seats in both terminal reward modes).

## Rewards (decided by the `reward` option)

There are two **terminal** reward modes and two **dense per-trick** reward
modes. All rewards are `float32` values in `[-1, 1]`, and every mode is exactly
reproducible in closed form:

| `reward` | when paid | seat 0 / seat 1 | zero-sum? | game return (per seat) |
|---|---|---|---|---|
| `"win"` (default) | only on the step that ends the game | winner `+1`, loser `-1`, tie `0` | yes | `+1 / 0 / -1` (win / tie / loss) |
| `"margin"` | only on the step that ends the game | `+(p0−p1)/120`, `−(p0−p1)/120` | yes | final point margin / 120 |
| `"trick_points"` | every step that completes a trick | winner `+trick_pts/120`, loser `0` | no | own final points / 120 |
| `"trick_margin"` | every step that completes a trick | winner `+trick_pts/120`, loser `−trick_pts/120` | yes | final point margin / 120 |

Details:

- `p0`, `p1` are the final points of the two seats (sum 120). `trick_pts` is
  the sum of the point values of the two cards played in the completed trick
  (0..22; `A + A` of different suits = 22).
- Dense modes pay **nothing** on steps where the leader plays and the trick is
  still open (`trick_winner == 2`), and nothing for a trick worth 0 points.
  They pay the last trick on the step that ends the game; there is no extra
  terminal bonus.
- `"trick_points"` is the only non-zero-sum mode: the two seats' rewards on a
  trick sum to `trick_pts/120`. Its game return for a seat is
  `own_points/120 = (1 + margin)/2`, a positive affine transform of `"margin"`.
- `"trick_margin"` sums to exactly the `"margin"` terminal reward over a game
  (γ = 1), just paid per trick.

Which objective is "right"?

- `"win"` is the game-theoretic payoff: maximize the probability of winning
  (having more than 60 points). Because the win condition is a threshold, it
  is **not** identical to maximizing expected points: a sure 61-point game
  beats a risky line with higher expected points but a lower win probability.
- `"margin"` / `"trick_margin"` maximize expected point difference. They are
  the right terminal objective if the score itself matters (e.g. tournaments
  scored on points) or as a denser terminal signal.
- `"trick_points"` is the per-step "points gained" signal. At γ = 1 it is a
  redistribution of `"margin"` (affine in the same final score), so it selects
  the same policies as `"margin"`; it is convenient when an algorithm expects
  rewards on every step. With γ < 1 it would overweight early tricks — avoid
  discounting here.
- Dense rewards do not change the *information* available to a policy: `obs`
  already contains the cumulative points, so `trick_points` at step `t` is
  simply the change in `Step.points` caused by that step.

## RNG (shared by the Rust engine and the Python oracle)

All randomness comes from a SplitMix64 stream seeded per (base seed, env
index, game counter):

```
mix64(z):
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9   (mod 2^64)
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB   (mod 2^64)
    return z ^ (z >> 31)

game_seed(base, env_index, game_counter):
    h = mix64(base + 0x9E3779B97F4A7C15)
    h = mix64(h ^ (env_index * 0xD1B54A32D192ED03))
    h = mix64(h ^ (game_counter * 0x94D049BB133111EB))
    return h

SplitMix64 state = game_seed(...)
next_u64():
    state = state + 0x9E3779B97F4A7C15   (mod 2^64)
    return mix64(state)

bounded(bound):   # uniformly distributed in [0, bound), unbiased (Lemire)
    x = next_u64() & 0xFFFFFFFF
    m = x * bound
    l = m & 0xFFFFFFFF
    if l < bound:
        t = ((2^32 - bound) mod bound)
        while l < t:
            x = next_u64() & 0xFFFFFFFF
            m = x * bound
            l = m & 0xFFFFFFFF
    return m >> 32
```

Per game, the RNG is consumed in this order:

1. Fisher–Yates shuffle: `for i in 39, 38, ..., 1: j = bounded(i + 1); swap(deck[i], deck[j])`.
2. Starting leader: `leader = bounded(2)`.
3. No further RNG draws happen while the game is played: a game is a pure
   deterministic function of its seed and the action sequence.

Each env slot owns an independent stream. Env `i`'s game number `k` (0 for the
first game after `reset`, incremented by one on every auto-reset of that slot)
uses `game_seed(slot_base_seed, i, k)`. Env `i`'s trajectory therefore does
not depend on other slots, their actions, or the batch size.

## Sample policies (used by `sample_games` and the wrappers)

- `random`: choose uniformly among the legal cards in hand using `bounded(hand_count)`.
- `greedy`: a documented 1-ply heuristic, identical in Rust and Python:
  - **Following:** among the cards in hand that would win the trick, play the
    one with the lowest point value (ties broken by the weaker card, i.e.
    larger `s`, then smaller card id). If no card wins, play the card with the
    lowest point value (same tie-break).
  - **Leading:** play the highest-point non-trump card in hand (ties broken by
    the stronger card, smaller `s`, then smaller card id). If every card in
    hand is a trump, play the lowest-point trump (ties broken by the weaker
    card, larger `s`, then smaller card id).

## Explicitly out of scope for v1

- 4-player partnership Briscola and Briscola Chiamata.
- The "briscola in due" variants with different deck sizes or different
  points.
- Any rule variant where the follower must follow suit or must beat the table.
