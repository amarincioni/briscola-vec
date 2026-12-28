# Is this a POMDP? State vs observation in briscola_vec

Short answer: **the simulator has a fully observable Markov state, but each
player's policy sees only a partial observation of it.** From the point of
view of one seat, a game of Briscola is a two-player, zero-sum, imperfect-
information game — which is a POMDP for that player (with the opponent folded
into the environment and acting according to its own policy). The engine
exposes both views side by side, and they must not be confused:

- `full_state()` / `privileged()` → the *state* (everything, including hidden
  cards). For analysis, critics, debugging, replay and the `Game` facade.
- `Step.obs` (`float32[171]`) → the *observation* available to the policy.
  Public information plus the acting seat's own hand only.

## 1. The formal POMDP tuple

A POMDP is `⟨S, A, T, R, Ω, O, γ⟩` (plus an initial belief `b₀`):

| Symbol | Meaning | In briscola_vec (seat 0's view) |
|---|---|---|
| `S` | hidden state space | The full game state after the deal: both hands, the stock order (including the briscola at the bottom), the table card, leader, points, completed tricks, `seen`, next seat, plus the deal seed / game counter. Concretely the fields returned by `full_state()`. |
| `A` | actions | Card ids `0..39`; only the cards in the acting seat's hand are legal (`Step.mask`). 40 decisions per game. |
| `T(s' \| s, a)` | transition kernel | Deterministic given the state and the action: play the card, resolve the trick, score it, draw cards (winner first, then loser), rotate the leader. Only the initial deal is stochastic. In the batched engine, auto-reset after decision 40 deals a fresh game from a new deterministic seed (`game_seed(slot_seed, slot, counter)`), which is also deterministic once the slot seed and counter are fixed. |
| `R(s, a, s')` | reward | Terminal modes (`reward="win"` / `"margin"`): zero on every non-terminal decision, then `+1 / -1 / 0` or `(own_points − opp_points)/120` on the decision that ends the game (zero-sum, `0` for a 60–60 tie). Dense modes (`reward="trick_points"` / `"trick_margin"`): the completed trick's points paid on every step that completes a trick (`trick_margin` is zero-sum per step and sums to `margin`; `trick_points` gives each seat its own points/120). See [rules.md](rules.md#rewards-decided-by-the-reward-option). |
| `Ω` | observation space | The 171-float vector described in [obs.md](obs.md), plus the legal mask and the acting seat. |
| `O(o \| s', a)` | observation function | Deterministic and provided by `encode_obs`: a one-hot own hand, table card, public seen cards, briscola suit, exposed briscola (only while in stock), scalar points/stock/trick/leader/hand-size features. It reads **no** hidden field (see below). |
| `γ` | discount | `1.0` for the episodic, fixed-horizon game (20 tricks per seat; 40 decisions total). |
| `b₀` | initial belief | Uniform over deals consistent with the seat's dealt hand and the exposed briscola (and the opponent's observable action history as the game progresses). |

Because the opponent also has private information, the underlying object is
really an **extensive-form game with imperfect information** (a two-player
zero-sum stochastic game with partial observation); the single-agent POMDP is
what you get once you fix the opponent's policy and treat it as part of the
environment.

## 2. State vs observation: what is in which

```
full state (full_state / privileged)        = public info  +  own hand  +  hidden info
                                                              │
policy observation (Step.obs)  = f(public info, own hand) ───┘   (nothing else)

public info:
  briscola card (face-up from the start)
  briscola suit
  table card (leader's card; empty while leading)
  seen cards  = exposed briscola ∪ every card played so far
  points (both seats, already collected)
  stock length (34 → 0)
  completed tricks / current trick number
  leader seat, seat to act
  hand sizes (derivable from the above)

own hand (private to the acting seat):
  the cards currently held, including cards it drew from the stock

hidden from the acting seat:
  opponent's hand
  the order of the remaining stock (which card is drawn next, etc.)
  cards drawn by the opponent
  the deal seed / RNG state and future auto-reset deals
```

Important details:

- **The briscola is public.** It is face-up from the start, so it is in
  `seen` and in the exposed-briscola block while in stock; the card is drawn
  last (loser of trick 17).
- **Drawn cards are private.** When a player draws from the stock, the card
  enters *that player's hand* and therefore appears in `own_hand` when that
  player is next to act. It does not enter the opponent's `seen` set until it
  is played. The briscola is the exception because it was already public.
- **`obs` is from `next_seat`'s perspective.** After a leader plays, the
  next observation is built for the follower; after a trick is completed, for
  the trick winner (who leads next).
- **Terminal observation.** Once a game is over and the slot is not
  auto-reset, there is no acting seat: `obs` and `mask` are zero and
  `next_seat == 2`. With `auto_reset=True`, the terminal step's `obs` already
  describes the fresh game, while `done`, `rewards`, `points` and
  `trick_winner` describe the finished one.

## 3. Is the observation a sufficient statistic?

- **For the rules (dynamics and rewards): almost.** The future evolution of a
  game depends on the acting seat's hand, the opponent's hand, the stock order
  and the public fields. Given the *full state*, `obs` drops exactly the two
  pieces that determine future chance events (opponent hand and stock order).
  If those were known, the public fields in `obs` would be sufficient to
  simulate the rest of the game. `seen` + own hand + points + trick + stock
  length is a compact description of the public history.
- **For inference (belief): not necessarily.** The sequence of past tricks —
  which cards were played together, by whom, and when — is only summarised in
  `obs` through the unordered `seen` set and the aggregate points. A player's
  belief about the opponent's hidden hand can depend on that order (for
  example, a defender discarding a suit may reveal something about their
  hand). `obs` is therefore a compact public state, not the full public
  *history*. It is a valid POMDP observation; policy performance with
  memoryless policies over `obs` is an empirical question (and a recurrent
  policy or a history-conditioned belief model can only do better in theory,
  at extra cost).
- **Never leaked.** `encode_obs` reads only: `hands[next_seat]`, `table_card`,
  `seen`, `briscola_suit`, `briscola_card`, `stock_len`, `points`,
  `tricks_done`, and `next_seat`. Opponent hand, stock order, RNG state and
  game counter are never read. [docs/obs.md](obs.md) lists the checks,
  including a fuzz test over random public states with different hidden
  completions.

## 4. What the engine gives you for each role

| You need | Use | Contains hidden info? |
|---|---|---|
| Policy input | `Step.obs`, `Step.mask` | No (own hand + public info only) |
| Legal action mask | `Step.mask` (or `info["mask"]` in wrappers) | No |
| Actor-critic critic input | `privileged()` (opponent hand, stock order), `full_state()` | Yes — training/debug only |
| Analysis, replay, UI, non-RL bots | `full_state()`, `render()`, or the `Game` facade | Yes (it is a simulator) |
| Reproducibility / debugging | `full_state()["game_counter"]`, `["rng_state"]`, `set_state(...)` | Yes |

This is the standard **asymmetric actor-critic** setup: the policy is
restricted to `obs`, while a critic (or a search/rollout helper) may look at
the privileged full state during training. At deployment the policy needs only
`obs` and `mask` — which is exactly what a real-time player or a web backend
would be allowed to see.

## 5. Why this matters when using the simulator

- **Training a policy:** feed `obs` (and `mask` for action masking) from the
  acting seat's perspective; each env slot alternates seats naturally, so
  either treat seats as interchangeable (same policy for both seats, using the
  perspective-relative `obs`) or track `next_seat` if you want two different
  seat policies (see `SelfPlayEnv`, which routes observations to `policy0` /
  `policy1` by seat).
- **Computing values / returns:** rewards are per seat; they are zero-sum and
  only nonzero on `done`. With `auto_reset=True`, the step that ends a game
  carries the terminal reward and the fresh game's first observation — split
  the transition at `done` when storing episodes.
- **Belief-based reasoning:** if you want the true posterior over the hidden
  hand/stock, you have to maintain it yourself from the public history (the
  `Event` log in the `Game` facade or the `Trick`/`points` stream in
  `SelfPlayEnv`), or learn a recurrent policy over observations.
- **Leakage hygiene:** never feed `privileged()` or `full_state()` to the
  actor, and do not train a critic on privileged state and then use its
  features as actor inputs without re-labelling the data.
