# Policy observation layout (`OBS_VERSION = 1`, `OBS_DIM = 171`)

Every row of `Step.obs` (`float32[n, 171]`) is built from the **acting seat's
perspective only** — the seat given by `Step.next_seat`. The same layout is
implemented in three places that must stay in sync:

- `crates/briscola-core/src/vec.rs` (`OFF_*` constants and `encode_obs`)
- `python/briscola_vec/obs.py` (`OFF_*`, `LAYOUT`, `describe_layout()`)
- this document.

`python/briscola_vec/obs.py` checks at import time that the compiled extension
reports the same `OBS_VERSION` and `OBS_DIM`.

## Offsets

| Offset | Size | Feature | Description |
|---:|---:|---|---|
| 0 | 40 | `own_hand` | One-hot of the acting seat's own cards. Equals `Step.mask` row. |
| 40 | 40 | `table_card` | One-hot of the leader's card on the table. All zeros when the acting seat is leading (a new trick has no table card). |
| 80 | 40 | `seen` | One-hot of publicly seen cards: the exposed briscola from the start plus every card once it is played to the table. |
| 120 | 4 | `briscola_suit` | One-hot of the trump suit (constant for the whole game). |
| 124 | 40 | `exposed_briscola` | One-hot of the face-up briscola card while it is still in the stock; all zeros after it has been drawn. |
| 164 | 1 | `own_points` | Acting seat's collected points / 120. |
| 165 | 1 | `opp_points` | Opponent's collected points / 120. |
| 166 | 1 | `stock_frac` | Cards remaining in the stock / 34 (the stock includes the briscola; 34 at the start, 0 from trick 18 on). |
| 167 | 1 | `trick_frac` | Current trick number / 20. Trick 1 at the first lead; trick 20 during the last trick. |
| 168 | 1 | `is_leader` | `1.0` if the acting seat is leading this trick (table is empty), else `0.0`. |
| 169 | 1 | `own_hand_size` | Acting seat's hand size / 3. |
| 170 | 1 | `opp_hand_size` | Opponent's hand size / 3. |

Total: `171` floats, no padding. `OBS_DIM` is fixed for encoding version 1;
any change of the layout must bump `OBS_VERSION` and update all three places.

## Semantics and edge cases

- **Whose turn it is.** `obs` always describes `next_seat`. After a leader
  plays, `next_seat` is the follower; after a trick is completed, `next_seat`
  is the trick winner (who leads the next trick).
- **`seen` set.** `seen = {briscola} ∪ {all cards played so far}`. It is
  monotone during a game and always contains the briscola card, even after
  that card has been drawn and played. Cards drawn from the stock are private
  to the drawing player: they appear in that player's `own_hand` block when it
  is their turn, but never in `seen` until played. (The briscola is the
  exception: it was face-up from the start, so it is already in `seen`.)
- **Exposed briscola.** The briscola card sits at the bottom of the stock and
  is drawn last, by the loser of trick 17. While `stock_frac > 0` the
  `exposed_briscola` block holds a one-hot of that card; when the stock becomes
  empty (`stock_frac == 0`, trick 18 onward) the block is all zeros. The
  briscola then remains in `seen` and behaves like any other trump card.
- **Points.** `own_points` and `opp_points` only count already collected
  tricks; the two cards on the table are not yet scored. `own_points +
  opp_points` is always a multiple of `1/120` in `[0, 1]`.
- **Floating point.** The scalar features are computed in IEEE-754 `float32`
  as `float(value) / float(constant)` (`120`, `34`, `20`, `3`) directly in
  `f32`, so Python/NumPy can reproduce them bit-exactly.
- **Acting seat with no legal move.** Only possible on a terminal step with
  `auto_reset=False` (and in `observe()` for a finished slot): the whole row
  is zeros, `mask` is all `False` and `next_seat == 2`.
- **Auto-reset.** On a step that ends a game with `auto_reset=True`, the
  returned `obs` / `mask` / `next_seat` already describe the freshly dealt
  next game, while `done`, `rewards`, `points` and `trick_winner` describe the
  finished game.
- **After a play (what `step` returns).** `obs` is always the state *after*
  applying the action: e.g. right after the leader plays, the `table_card`
  block shows the card just played and `own_hand` shows the follower's hand.

## What is intentionally not in the observation

- Opponent hand, stock order, cards drawn by the opponent, RNG state.
- A "last trick" block. The public state (own hand, seen set, table, points,
  stock size, briscola) is already a sufficient statistic for optimal play in
  the public-information sense; the last trick's cards are in `seen` and its
  points are in the score. Leaving it out keeps the row at 171 floats (684
  bytes), which matters for throughput and replay buffers.

## Guarantee: zero hidden-information leakage

`encode_obs` reads only: the acting seat's hand, `table_card`, `seen`,
`briscola_suit`, `briscola_card`, `stock_len`, `points`, `tricks_done`, and
`next_seat`. It never reads the opponent's hand, the stock order, the RNG, or
`game_counter`.

Three tests enforce this:

1. `tests/test_reference_vs_rust.py` rebuilds every float of `obs` from the
   pure-Python reference's public state for **2,000,000 decisions** and
   requires exact equality.
2. `tests/test_obs.py::test_identical_public_info_gives_byte_identical_policy_observations`
   constructs slots with identical public information but different opponent
   hands and different stock orders (via `set_state`) and asserts
   `obs[i].tobytes() == obs[0].tobytes()` and identical masks.
3. `tests/test_obs.py::test_obs_does_not_change_when_only_hidden_fields_change_after_a_step`
   plays the same card from such states and checks that every public block of
   the follower's next observation is identical across slots while `own_hand`
   tracks only the follower's own (different) hand.

## Privileged information (separate from policy observations)

Training critics and debugging tools can call `VecBriscola.privileged()`
(NOT a policy input):

| Key | Shape / dtype | Meaning |
|---|---|---|
| `opp_hand` | `bool[n, 40]` | One-hot of the opponent's hand from `next_seat`'s perspective (zeros if no seat acts). |
| `stock_order` | `uint8[n, 34]` | Stock draw order: index 0 is drawn next, the last valid entry is the briscola; zero-padded after `stock_len`. |
| `stock_len` | `uint8[n]` | Number of cards in the stock. |
| `next_seat` | `uint8[n]` | Acting seat (2 = none). |

`VecBriscola.full_state()` exposes the complete internal state of every slot
(both hands, stock order, seen and stock bitmasks, briscola, table, leader,
points, trick counters, result, game counter, RNG state).

## Example: slicing an observation in Python

```python
import numpy as np
from briscola_vec import VecBriscola
from briscola_vec.obs import *

vec = VecBriscola(4, seed=0)
step = vec.reset()
obs = step.obs[0]
own_hand = obs[OFF_HAND:OFF_HAND + 40]                 # [40] float32 one-hot
table = obs[OFF_TABLE:OFF_TABLE + 40]
seen = obs[OFF_SEEN:OFF_SEEN + 40]
briscola_suit = obs[OFF_BRISCOLA_SUIT:OFF_BRISCOLA_SUIT + 4]
exposed_briscola = obs[OFF_BRISCOLA_CARD:OFF_BRISCOLA_CARD + 40]
own_pts = float(obs[OFF_OWN_POINTS]) * 120
opp_pts = float(obs[OFF_OPP_POINTS]) * 120
stock_left = float(obs[OFF_STOCK_FRAC]) * 34
trick = float(obs[OFF_TRICK_FRAC]) * 20
is_leader = bool(obs[OFF_IS_LEADER] > 0.5)
hand_sizes = (float(obs[OFF_OWN_HAND_SIZE]) * 3, float(obs[OFF_OPP_HAND_SIZE]) * 3)

print(describe_layout())
```
