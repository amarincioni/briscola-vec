# API reference (`briscola_vec`, v1.0.0)

All array shapes below use `n = num_envs`; `obs_dim = 171` (see
[obs.md](obs.md)).

## `VecBriscola` — batched environment

```python
class VecBriscola:
    def __init__(self, num_envs: int, seed: int = 0, reward: str = "win", auto_reset: bool = True): ...
    def reset(self, seeds: Sequence[int] | None = None) -> Step: ...
    def step(self, actions: np.ndarray) -> Step: ...
```

- **`num_envs`** (`int >= 1`): number of independent game slots.
- **`seed`** (`int`, `0 <= seed < 2**64`): base seed. Slot `i` plays game `k`
  (0-based) on the SplitMix64 stream `game_seed(slot_base_seed, i, k)` (see
  [rules.md](rules.md#rng-shared-by-the-rust-engine-and-the-python-oracle)).
- **`reward`**: one of four modes (exact formulas in
  [rules.md](rules.md#rewards-decided-by-the-reward-option)):
  - `"win"` (default): terminal reward `+1 / -1` per seat (`0` on a 60–60
    tie), paid only on the step that ends the game.
  - `"margin"`: terminal `(own_points - opp_points) / 120` per seat.
  - `"trick_points"` (dense): on every step that completes a trick, the trick
    winner receives `trick_points / 120` and the loser `0`. Return over a game
    = own points / 120. Not zero-sum on a step.
  - `"trick_margin"` (dense, zero-sum): winner `+trick_points / 120`, loser
    `−trick_points / 120` on every step that completes a trick. Return over a
    game = `"margin"`.

  Steps where only the leader plays (trick still open) always return zeros.
- **`auto_reset`**: see below.

`Step` is a dataclass of NumPy arrays — no per-env Python objects:

| Field | Shape / dtype | Meaning |
|---|---|---|
| `obs` | `float32 [n, 171]` | Policy observation after the call, from the perspective of `next_seat` (fresh game for auto-reset slots that finished). |
| `mask` | `bool [n, 40]` | Legal cards (`True` = in the acting seat's hand). `action = card id`; all other ids are masked out. |
| `next_seat` | `uint8 [n]` | Seat that must act next: `0`, `1`, or `2` ("no seat", terminal without auto-reset). Also available as the alias **`Step.seat`**. |
| `done` | `bool [n]` | `True` iff the action just taken finished a game in that slot. |
| `rewards` | `float32 [n, 2]` | Per-seat reward of this decision. `"win"`/`"margin"`: terminal reward on `done` slots, zeros otherwise (zero-sum). `"trick_points"`/`"trick_margin"`: the trick payout on steps that complete a trick (`"trick_points"` is not zero-sum; sum of both seats = trick points / 120), zeros otherwise. |
| `points` | `uint16 [n, 2]` | Current collected points, or the final points of the finished game on `done` slots. |
| `trick_winner` | `uint8 [n]` | Winner (`0`/`1`) of the trick completed by this step, or `2` if the trick is still open (leader just played). |

### `reset(seeds=None) -> Step`

Re-deals every slot at game counter 0 and returns the initial `Step`
(`done=False`, `rewards=0`, `points=0`, `trick_winner=2`, `next_seat` = the
random starting leader).

- `seeds=None`: every slot uses the constructor `seed`.
- `seeds=[s0, ..., s_{n-1}]`: slot `i` uses `seeds[i]` as its base seed, also
  for its future auto-reset games. Length must equal `num_envs`; every entry
  must be an integer in `[0, 2**64)`. Violations raise `ValueError` and leave
  the batch unchanged.
- `reset()` is deterministic: calling it twice with the same seeds produces
  identical deals.

### `step(actions) -> Step`

`actions[i]` is the card id (`0..39`) played by slot `i`'s acting seat
(`next_seat` from the previous `Step` / `reset`). One decision per env slot;
no Python loop over environments.

For each slot the engine plays the card, resolves the trick if it became
complete, adds trick points, draws cards (winner first, then loser, while the
stock is non-empty), and advances `next_seat` to the trick winner or to the
other seat if the trick is still open.

**Invalid actions raise `ValueError` with the env index**, e.g.

```
ValueError: env 1: invalid action 24: card is not in the acting seat's hand
ValueError: env 2: invalid action 40: card ids must be in 0..39
ValueError: env 0: game is over and auto_reset=False; call reset() before stepping again
ValueError: actions must have shape (4,), got (3,)
ValueError: actions must be an integer array, got dtype float64
```

All actions are validated *before* any slot is mutated, so after an error the
batch is exactly as it was before the call. `actions` may be any 1-D integer
array-like of length `num_envs` (int64 is zero-copy; int32 and lists go through
a conversion).

**Auto-reset.** With `auto_reset=True` (default), a slot whose game ends on
this step returns `done=True`, the terminal `rewards` and final `points` of the
finished game, and `trick_winner` of its final trick, while `obs`, `mask` and
`next_seat` already describe the freshly dealt next game (counter incremented,
new seed from the slot's stream, so the fresh deal is reproducible). With
`auto_reset=False`, the finished slot keeps `done=True` forever (until
`reset`): its `obs` and `mask` are zeros and `next_seat == 2`; stepping it
again raises the `Game over` `ValueError` above.

**Determinism and slot independence.** The same seeds and action sequence give
identical arrays on every run. Slot `i`'s trajectory depends only on its own
base seed, its index `i`, its own actions and its own auto-reset counter — not
on other slots, their actions or the batch size.

### Other methods

| Method | Returns | Purpose |
|---|---|---|
| `observe()` | `(obs, mask, next_seat)` | Current state's observation/mask/seat without stepping. |
| `step_engine(actions)` | `EngineStep(next_seat, done, rewards, points, trick_winner)` | Same update as `step` but no obs/mask encoding (benchmarking, cheap training loops without observations). |
| `greedy_actions()` | `int64 [n]` | Built-in greedy policy (`255` if no seat acts). |
| `privileged()` | dict | Opponent hand one-hot, full stock draw order, stock length, next seat (training critics / debugging). Not a policy input. |
| `full_state()` | dict | Complete internal state of all slots: `hands bool[n,2,40]`, `stock_order uint8[n,34]` (draw order, index 0 drawn first, last valid entry = briscola), `stock_len uint8[n]`, `briscola_card`, `briscola_suit`, `table_card` (40 = empty), `leader`, `next_seat` (2 = none), `points uint16[n,2]`, `tricks_done`, `last_trick_winner` (2 = none yet), `done bool[n]`, `result uint8[n]` (0/1/2, 255 unfinished), `seen_mask uint64[n]`, `stock_mask uint64[n]`, `game_counter uint64[n]`, `rng_state uint64[n]`. |
| `render(env_index=0)` | `str` | Multi-line plain-text debug dump of one slot (includes hidden information). |
| `set_state(env_index, hand0, hand1, stock, briscola_card, table_card, leader, points0=0, points1=0, tricks_done=0, seen=None, last_trick_winner=2, game_counter=0)` | `None` | Overwrite one slot with an explicit position. `hand0/hand1` are 40-bit masks; `stock` is a stack list with the briscola first (bottom, drawn last) and the next drawn card last; `table_card=40` = empty table; `seen=None` defaults to just the briscola. Used by tests, custom positions and `Game.from_dict`; the slot's RNG stream is unchanged. |

Read-only properties: `num_envs`, `obs_dim` (=171), `obs_version` (=1),
`seed`, `reward`, `auto_reset`.

## `TorchBriscola` — CUDA environment

```python
import torch
from briscola_vec import TorchBriscola, TorchStep

class TorchBriscola:
    def __init__(self, num_envs: int, seed: int = 0, reward: str = "win",
                 auto_reset: bool = True, device="cuda", debug: bool = False,
                 build_dir: str | None = None): ...
    def reset(self, seeds: Sequence[int] | None = None) -> TorchStep: ...
    def step(self, actions: torch.Tensor) -> TorchStep: ...
```

Device-resident CUDA twin of `VecBriscola` (requires `torch` with CUDA and a
CUDA toolkit/nvcc + ninja to JIT-build the extension on first use; cached in
`~/.cache/briscola_vec_cuda` or `build_dir` / `BRISCOLA_CUDA_BUILD_DIR`).
Same constructor validation, seed derivation, deals, rules, observation
layout, reward modes, auto-reset semantics and slot independence as the CPU
engine; the full torch extension source is
`python/briscola_vec/_cuda_src/briscola_cuda.cu`.

`TorchStep` (all fields are CUDA tensors on `device`):

| Field | Shape / dtype | Notes |
|---|---|---|
| `obs` | `float32 [n, 171]` | identical encoding to `Step.obs` |
| `mask` | `bool [n, 40]` | legal cards |
| `next_seat` | `uint8 [n]` | acting seat; `2` = no seat. Alias: `step.seat` |
| `done` | `bool [n]` | terminal flag (auto-reset returns fresh `obs`/`mask`/`next_seat`) |
| `rewards` | `float32 [n, 2]` | same reward modes as CPU |
| `points` | `int16 [n, 2]` | `uint16` does not exist in PyTorch 2.2; values 0..120 |
| `trick_winner` | `uint8 [n]` | winner of the trick completed by this step, or `2` |

- **`step(actions)`**: `actions` must be an integer CUDA tensor of shape `[n]`
  on the env device (`int64`; other integer dtypes are cast on device).
  NumPy/CPU arrays are accepted and copied to device for convenience, but the
  zero-transfer path requires device tensors. Two kernels launch on the
  current torch CUDA stream: one thread-per-slot state update and one
  warp-per-slot observation/mask encode. Nothing is copied to the host.
- **Output buffers**: outputs are views into one of two preallocated device
  buffers; the previous `TorchStep` stays valid until the same buffer is
  reused (two calls later). Copy values you need to keep.
- **`debug`**: with `debug=True`, a validate kernel runs first and the host
  syncs error flags, raising `ValueError` with the same messages as the CPU
  engine *before* mutating any slot. With `debug=False` (default, fast) there
  is no sync; illegal actions leave their slot unchanged in memory but are
  not reported.
- **Other methods**: `reset(seeds=None)` (same seed rules as CPU),
  `observe() -> (obs, mask, next_seat)`, `greedy_actions() -> int64 [n] CUDA`
  (greedy card id per slot, 255 if no seat acts), `privileged()` (dict of CUDA
  tensors: `opp_hand bool[n,40]`, `stock_order uint8[n,34]`,
  `stock_len uint8[n]`, `next_seat uint8[n]`), and `full_state()` (host
  NumPy dict with the same keys/dtypes as `VecBriscola.full_state()`; debug
  and parity testing only, forces a sync).
- **Read-only properties**: `num_envs`, `obs_dim`, `obs_version`, `seed`,
  `reward`, `auto_reset`, `device`, `debug`.
- **Not implemented**: `set_state`, `render`, `step_engine`; use the CPU
  `VecBriscola` for custom positions/debug rendering.
- **Training**: `scripts/train_ppo.py --env-device cuda` runs the whole
  rollout and PPO update on device (device rollout buffers, GPU sampling,
  GPU snapshot/league opponents, GPU GAE, GPU minibatch updates); see
  [../TRAINING.md](../TRAINING.md).

## `sample_games(n, seed=0, policy="random")`

Rust fast path that plays `n` complete games with a built-in policy
(`"random"` or `"greedy"`) and returns
`(points uint16[n, 2], results uint8[n])` where results are `0` (seat 0 won),
`1` (seat 1 won) or `2` (60–60 tie). Game `g` is dealt to
`game_seed(seed, 0, g)`; the `"random"` policy keeps drawing from that same
SplitMix64 stream after the deal, and both policies are identical to the
reference implementations in `tests/reference.py` (checked by pytest).

## Policies

```python
from briscola_vec import RandomPolicy, GreedyPolicy, greedy_from_obs

rnd = RandomPolicy(seed=0)      # batched uniform-random legal policy
grd = GreedyPolicy()            # batched greedy policy
actions = grd(obs, mask, next_seat)   # int64[k], for a subset of rows
actions = greedy_from_obs(obs_row, mask_row)  # single row -> int
```

Batched policies are called as `policy(obs[k, 171], mask[k, 40], next_seat[k])`
and return `k` card ids. `GreedyPolicy` is vectorized NumPy and matches the
Rust `greedy_actions()` exactly (checked by pytest). The greedy heuristic is
documented in [rules.md](rules.md#sample-policies-used-by-sample_games-and-the-wrappers).

## `SelfPlayEnv`

```python
env = SelfPlayEnv(num_envs=64, seed=0, reward="win")   # requires auto_reset=True
traj = env.collect(policy0, policy1, steps=40, reset=True, seeds=None)
```

Drives a `VecBriscola` with two batched policy callables (one per seat).
Returns a `Trajectory` with per-decision arrays of shape `[T, n, ...]`:
`obs float32[T,n,171]`, `mask bool[T,n,40]`, `next_seat uint8[T,n]` (the seat
that acted), `action int64[T,n]`, `rewards float32[T,n,2]` (terminal reward
per seat on `done` steps, else zeros), `done bool[T,n]`, `points uint16[T,n,2]`,
`trick_winner uint8[T,n]`, plus `final_obs`, `final_mask`, `final_next_seat`
(the state after the last step, for bootstrapping). `steps=40` is exactly one
game per slot. `traj.for_seat(s)` returns flat arrays (`t`, `env`, `obs`,
`mask`, `action`, `rewards`, `done`, `points`) for the decisions made by seat
`s`. Note that for the terminal reward modes the terminal reward of a game is
attached to the step that ended it (which belongs to whichever seat played
last), not necessarily to the last decision of each seat; the dense modes
(`"trick_points"` / `"trick_margin"`) instead put the per-trick payout of each
decision in `rewards`.

## `BriscolaGymEnv`

```python
from briscola_vec import BriscolaGymEnv

env = BriscolaGymEnv(opponent="random", seed=0, reward="win", render_mode=None)
obs, info = env.reset(seed=123)
obs, reward, terminated, truncated, info = env.step(action)
mask = env.action_mask()
```

Single-agent Gymnasium-style env; the agent is **seat 0**. `opponent` is
`"random"`, `"greedy"`, or a callable `opponent(obs, mask) -> int` that
receives seat 1's own policy observation. Opponent moves are auto-played
inside `reset`/`step`, so the env only returns at agent decision points (the
agent plays exactly 20 cards per game). `info` contains `mask` (bool[40]),
`next_seat`, `points` (seat 0, seat 1), `trick_winner`, `result` (`None` while
playing, else `0`/`1`/`2`). `truncated` is always `False`. For the terminal
modes the returned `reward` is zero on every non-terminal step and the agent's
terminal reward on the last step; for the dense modes it is the sum of the
agent's per-trick payouts during that env step (so the episode return equals
own points / 120 for `"trick_points"` and the point margin for
`"trick_margin"`). Illegal actions raise `ValueError` and leave the state
unchanged; stepping after `terminated` raises `RuntimeError`.
`gymnasium` is optional: without it the class is still a duck-typed env with
the same methods (the `observation_space`/`action_space` attributes are only
created when `gymnasium` is installed). `render()` returns the text board
(prints it for `render_mode="human"`). Note that Gymnasium's generic
`env_checker.check_env` is not applicable because it samples unmasked actions,
which this env rejects by design.

When `gymnasium` is installed and `briscola_vec` is imported, the env is also
registered under the versioned Gymnasium id **`BriscolaVec-v0`**:

```python
import gymnasium as gym
import briscola_vec  # registers "BriscolaVec-v0"

env = gym.make("BriscolaVec-v0", opponent="greedy", reward="trick_margin", seed=0)
obs, info = env.reset(seed=123)
```

`briscola_vec.GYM_ENV_ID` is that id and `register_gymnasium_envs()` re-runs
the (idempotent) registration.

## PettingZoo AEC wrapper (optional)

```python
from briscola_vec.pettingzoo_env import env as briscola_aec_env
env = briscola_aec_env(seed=0, reward="win", render_mode=None)   # BriscolaAECEnv
```

Agents are `"seat_0"` and `"seat_1"`. `observe(agent)` returns the 171-float
policy observation from that seat's perspective when it is that seat's turn,
and zeros otherwise. `infos[agent]["action_mask"]` is an `int8[40]` legal-card
mask for the acting agent. Rewards follow the `reward` mode: terminal modes
deliver the terminal per-seat rewards on the final step, dense modes pay out
per trick. `env.reset(seed=...)`, `step(action)`, `last()`,
`agent_iter()`, `render()`, `close()` follow the PettingZoo AEC API; the
wrapper passes `pettingzoo.test.api_test`.

## Versioning

| Thing | Current value | When it changes |
|---|---|---|
| Package version (`briscola_vec.__version__`, `pyproject.toml`, `Cargo.toml`) | `1.0.0` (semver) | Backward-compatible additions → minor bump (1.0 → 1.1); breaking changes → major |
| Policy observation encoding (`OBS_VERSION`, `OBS_DIM`) | `1` / `171` | Any change to the layout; checked at import time against the compiled extension |
| `Game` JSON state (`STATE_VERSION`, `"version"` key) | `1` | Any change to `Game.to_dict()` / `from_dict()` |
| Gymnasium env id (`GYM_ENV_ID`) | `BriscolaVec-v0` | Gymnasium convention: bump `-vN` when the env's observation, action space, reward semantics, termination or dynamics change; the class itself is also importable directly |
| PettingZoo env `metadata["name"]` | `briscola_vec_aec_v0` | Same convention for the AEC wrapper |
| Rules | [rules.md](rules.md) | Authoritative; a rule change is a breaking change |

The observation layout, rules and seeds did not change between 0.1.0 and
1.0.0. 0.2.0 added the two dense reward modes, `observe()`, the
`BriscolaVec-v0` Gymnasium registration and the rule-audit tooling. 1.0.0 adds
the optional CUDA backend (`TorchBriscola`, `TorchStep`), the CUDA parity
tests and benchmark, the fully-GPU training path in `scripts/train_ppo.py`
(`--env-device cuda`), training/arena docs and the `gpu` extra.

## Single-game facade for non-RL use

See [game.md](game.md) for `Game`, `Position`, `Event` and the `Card` helpers.
