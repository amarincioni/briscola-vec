# briscola-vec

[![CI](https://github.com/amarincioni/briscola-vec/actions/workflows/ci.yml/badge.svg)](https://github.com/amarincioni/briscola-vec/actions/workflows/ci.yml)

A fast, vectorized, self-contained **2-player Briscola** simulator for
reinforcement learning (and, via a thin extra facade, for bots, analysis and
game backends).

- **Rust core** (`crates/briscola-core`): pure Rust, no Python dependency. The
  game state is fixed-size and `Copy`; hands, stock and seen cards are `u64`
  bitmasks; trick resolution is a compile-time lookup table; stepping never
  allocates. Each slot has its own SplitMix64 stream seeded from
  `(seed, env_index, game_counter)`.
- **PyO3 + NumPy bindings** (`crates/briscola-py`): the whole batch is stepped
  in Rust with the GIL released, then copied into freshly allocated NumPy
  arrays. There is no Python loop over environments anywhere.
- **Python package** (`python/briscola_vec`): `VecBriscola`, `SelfPlayEnv`,
  `BriscolaGymEnv`, an optional PettingZoo AEC wrapper, a non-RL `Game`
  facade, and `sample_games`.
- **CUDA GPU backend** (`TorchBriscola`, `briscola_vec.cuda_env`): the same
  environment with device-resident state, RNG, observations and outputs as
  PyTorch CUDA tensors (`TorchStep`). One `step()` is one CUDA kernel launch
  plus a warp-per-slot observation encode on the current torch stream — no
  host copies or synchronisation in the training path. A C++/CUDA extension is
  JIT-compiled on first use (`nvcc` + `torch` + `ninja`).
- **Correctness first**: a dead-simple pure-Python oracle in `tests/reference.py`
  is cross-checked against the Rust engine over **50,000 full games
  (2,000,000 decisions)** — every observation float, mask, trick winner,
  point total, draw, reward and final result. The CUDA backend is checked
  against the Rust engine on every step and on full game state
  (`tests/test_cuda.py`, 16 tests across all reward modes and auto-reset
  settings).
- **Throughput**: CPU — the Python `step()` API with full observations and
  info arrays runs at **~9–15M decisions/s (~230–385k full games/s)** for
  batch sizes 64–4096 (13.05M decisions/s at batch 1024 in the saved run;
  8–15M across runs); engine-only in pure Rust runs at **~32–44M
  decisions/s**. GPU — `TorchBriscola.step()` reaches **~15–36M
  decisions/s** on an RTX 3050 Ti laptop (2–16x the CPU path for batch
  sizes 1024–65536; see [GPU environment benchmark](#gpu-environment-benchmark)).

Everything below is measured; see [Benchmarks](#benchmarks).

## Installation

Requirements: Python >= 3.10, NumPy, and a Rust toolchain (stable) to build
from source. `gymnasium` and `pettingzoo` are optional extras.

```bash
# 1) From a clone (recommended for development; builds the release extension)
git clone https://github.com/amarincioni/briscola-vec.git
cd briscola-vec
python -m venv .venv && source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install maturin numpy
maturin develop --release                                # builds & installs in editable mode
pytest -q                                                # full test suite
```

```bash
# 2) As a regular package (builds an abi3 wheel for Python >= 3.10)
pip install .                                            # or: pip install ".[dev,gym,pettingzoo]"
# or straight from GitHub:
pip install "git+https://github.com/amarincioni/briscola-vec.git"
```

```bash
# 3) Optional extras
pip install ".[gym]"          # gymnasium wrapper
pip install ".[pettingzoo]"   # PettingZoo AEC wrapper (also installs gymnasium)
pip install ".[gpu]"          # CUDA env backend: torch + ninja (see below)
```

**GPU backend requirements**: an NVIDIA GPU with a working CUDA driver, a
PyTorch build with CUDA (`torch.cuda.is_available() == True`), `ninja`, and a
CUDA toolkit providing `nvcc` whose CUDA major version matches PyTorch (for
example torch 2.2+cu121 with nvcc 12.4 works; the driver may be newer). The
base install (Rust CPU engine) does **not** need torch or CUDA. The CUDA
extension is compiled automatically the first time `TorchBriscola` is created
(about a minute) and cached in `~/.cache/briscola_vec_cuda` (override with
`BRISCOLA_CUDA_BUILD_DIR`). The PyTorch CUDA backend is optional and is not
built by the maturin wheel.

Quick smoke check without pytest: `python scripts/smoke.py`.

## Quickstart

```python
import numpy as np
from briscola_vec import VecBriscola

vec = VecBriscola(num_envs=4, seed=0, reward="win", auto_reset=True)
step = vec.reset()                      # Step(obs, mask, next_seat, done, rewards, points, trick_winner)

for _ in range(40):                     # every game has exactly 40 decisions (20 tricks x 2 plays)
    actions = step.mask.argmax(axis=1).astype(np.int64)   # any legal card per slot
    step = vec.step(actions)

print(step.done)                        # [ True  True  True  True]  (all four games just finished)
print(step.points)                      # final points of the finished games, rows sum to 120
print(step.rewards)                     # terminal win rewards, e.g. [[ 1. -1.] [-1.  1.] ...]
print(step.obs.shape, step.mask.shape)  # (4, 171) (4, 40) -- already the fresh games' initial state
```

### GPU quickstart (CUDA)

`TorchBriscola` is the GPU twin of `VecBriscola`: same arguments, same rules,
same seeds/deals/trajectories, same observation layout and reward modes — but
the state lives in GPU memory and every field of `TorchStep` is a CUDA
`torch.Tensor`:

```python
import torch
from briscola_vec import TorchBriscola

env = TorchBriscola(num_envs=8192, seed=0, reward="win", device="cuda")
step = env.reset()                      # TorchStep of CUDA tensors at initial state

for _ in range(40):                     # all on device; no host copies
    logits = ...                        # your policy network on `step.obs` / `step.mask`
    actions = logits.masked_fill(~step.mask, -1e9).argmax(dim=1)  # int64 CUDA [n]
    step = env.step(actions)            # one CUDA kernel + one encode kernel

print(step.done)                        # CUDA bool [n]
print(step.done.all().item())           # True (one host sync when you inspect)
```

`TorchStep` fields mirror `Step`: `obs float32 [n,171]`, `mask bool [n,40]`,
`next_seat uint8 [n]`, `done bool [n]`, `rewards float32 [n,2]`,
`points int16 [n,2]` (PyTorch 2.2 has no `uint16`), `trick_winner uint8 [n]`,
plus the `seat` alias for `next_seat`. `step()` returns views into one of two
preallocated output buffers; copy what you need to keep beyond two calls.
`actions` must be a CUDA integer tensor of shape `[n]` on the env device
(other integer dtypes are cast on device; CPU arrays are copied, which is
fine for tests but defeats the zero-transfer path).

GPU-specific notes:

- **Errors**: by default (`debug=False`) there is no host sync; illegal
  actions are ignored for that slot in memory but not reported. Pass
  `debug=True` to validate on device, sync and raise the same `ValueError` as
  `VecBriscola` **before** mutating any slot (slower; use in tests).
- **Extra methods**: `observe()`, `greedy_actions()` (returns CUDA `int64`),
  `privileged()` (CUDA tensors), and `full_state()` (copies to host NumPy;
  debug/parity only).
- **No `set_state`/`render` yet** on the GPU class; use the CPU `VecBriscola`
  for those.
- GPU training is wired into `scripts/train_ppo.py --env-device cuda`; see
  [TRAINING.md](TRAINING.md) for the fully device-resident PPO path.

A tiny self-play example (`examples/random_selfplay.py`) with two batched
policies, one per seat:

```python
from briscola_vec import SelfPlayEnv, GreedyPolicy, RandomPolicy

env = SelfPlayEnv(num_envs=64, seed=0, reward="win")
traj = env.collect(policy0=GreedyPolicy(), policy1=RandomPolicy(seed=0), steps=40)  # 1 game per slot
print(traj.obs.shape, traj.mask.shape, traj.action.shape)   # (40, 64, 171) (40, 64, 40) (40, 64)
done_t, done_env = traj.done.nonzero()
print(traj.points[done_t, done_env][:4])                     # final points of finished games
seat0 = traj.for_seat(0)                                     # flat per-seat decision arrays
print(seat0["obs"].shape, seat0["action"].shape)
```

## Public API

Full reference: [docs/api.md](docs/api.md).

```python
class VecBriscola:
    def __init__(self, num_envs: int, seed: int = 0, reward: str = "win", auto_reset: bool = True): ...
    def reset(self, seeds: Sequence[int] | None = None) -> Step: ...
    def step(self, actions: np.ndarray) -> Step: ...   # one card decision per env slot
```

The CUDA counterpart is `TorchBriscola(num_envs, seed=0, reward="win",
auto_reset=True, device="cuda", debug=False)` returning `TorchStep`; its full
reference is in [docs/api.md](docs/api.md#torchbriscola--cuda-environment).

`Step` is a dataclass of NumPy arrays, one row per env, with no per-env Python
objects:

| Field | Shape / dtype | Meaning |
|---|---|---|
| `obs` | `float32 [n, 171]` | Policy observation from the acting seat's perspective (see [docs/obs.md](docs/obs.md)). |
| `mask` | `bool [n, 40]` | Legal cards: `True` for cards in the acting seat's hand. `action = card id in 0..39`. |
| `next_seat` | `uint8 [n]` | Seat that must act next (`0`, `1`; `2` = no seat after a terminal step without auto-reset). Also available as `Step.seat`. |
| `done` | `bool [n]` | `True` iff this step ended a game in that slot. |
| `rewards` | `float32 [n, 2]` | Terminal reward per seat when `done`, otherwise zeros. Zero-sum. |
| `points` | `uint16 [n, 2]` | Collected points now; final points of the finished game when `done`. |
| `trick_winner` | `uint8 [n]` | Winner (`0`/`1`) of the trick completed by this step, or `2` if the trick is still open. |

- `reward` — four modes, exact formulas in [docs/rules.md](docs/rules.md#rewards-decided-by-the-reward-option):
  - `"win"` (default): terminal `+1 / -1` per seat (`0 / 0` on a 60–60 tie), paid only on the step that ends the game.
  - `"margin"`: terminal `(own_points - opp_points) / 120` per seat.
  - `"trick_points"` (dense): on every step that completes a trick, the trick winner gets `trick_points / 120`, the loser `0`; game return = own points / 120. Not zero-sum per step.
  - `"trick_margin"` (dense, zero-sum): winner `+trick_points / 120`, loser `−trick_points / 120` per completed trick; game return = `"margin"`.

  Steps where only the leader plays pay `[0, 0]` in every mode. The dense modes
  are per-trick redistributions of the point-based objective; `"win"` remains
  the default because maximizing win probability (points > 60) is not the same
  as maximizing expected points.
- **Invalid or unavailable cards raise `ValueError` naming the env index**,
  e.g. `ValueError: env 3: invalid action 17: card is not in the acting seat's hand`.
  Out-of-range ids, non-integer / wrong-shape action arrays and stepping a
  finished slot with `auto_reset=False` raise `ValueError` as well. All actions
  are validated *before* any slot is mutated, so a failed `step()` leaves the
  batch unchanged.
- **Auto-reset** (`auto_reset=True`, default): a slot whose game ends on this
  step returns terminal `done`, `rewards`, `points` and `trick_winner` for the
  finished game, and is immediately dealt a fresh game (next counter on the
  same slot RNG stream); its `obs`, `mask` and `next_seat` describe that fresh
  game. With `auto_reset=False` a finished slot stays done (`obs`/`mask` zeros,
  `next_seat == 2`) and stepping it again raises `ValueError` until `reset()`.
- **Determinism**: same seed + same actions ⇒ identical states, points and
  rewards. Slot `i`'s trajectory does not depend on other slots, their actions
  or the batch size (its stream is `game_seed(slot_seed, i, game_counter)`).
- **Other methods**: `observe()` (current `obs, mask, next_seat` without
  stepping), `step_engine(actions)` (no obs/mask encoding), `greedy_actions()`,
  `privileged()` (opponent hand, full stock order, stock length, next seat),
  `full_state()` (everything, as arrays), `render(env_index=0)` (text debug
  dump), `set_state(...)` (overwrite a slot with an explicit position).

Module-level: `sample_games(n, seed=0, policy="random"|"greedy") ->
(points uint16[n,2], results uint8[n])`, playing complete games entirely in
Rust. Policies: `RandomPolicy(seed)`, `GreedyPolicy()`, `greedy_from_obs`.
`SelfPlayEnv(num_envs, seed, reward)` with `.collect(policy0, policy1,
steps=40, reset=True, seeds=None) -> Trajectory`. `BriscolaGymEnv(opponent=
"random"|"greedy"|callable, seed=0, reward="win", render_mode=None)` is a
single-agent Gymnasium-style env (agent = seat 0) with `action_mask()`,
registered with Gymnasium as `BriscolaVec-v0` (`gym.make("BriscolaVec-v0", ...)`
after `import briscola_vec`).
`briscola_vec.pettingzoo_env.env()` is an optional PettingZoo AEC wrapper.

## Observation layout

`obs` is a fixed `float32[171]` vector built **only from the acting seat's
public information and its own hand** (no opponent hand, no stock order, no
future cards). Exact offsets are in [docs/obs.md](docs/obs.md) and
`python/briscola_vec/obs.py` (`LAYOUT`, `describe_layout()`):

| Offset | Size | Feature |
|---:|---:|---|
| 0 | 40 | own hand one-hot |
| 40 | 40 | table card one-hot (zeros when leading) |
| 80 | 40 | publicly seen cards one-hot (exposed briscola + all played cards) |
| 120 | 4 | briscola (trump) suit one-hot |
| 124 | 40 | exposed briscola card one-hot while still in stock, zeros after it is drawn |
| 164 | 1 | own points / 120 |
| 165 | 1 | opponent points / 120 |
| 166 | 1 | stock cards remaining / 34 |
| 167 | 1 | current trick number (1..20) / 20 |
| 168 | 1 | is-leader flag (acting seat leads this trick) |
| 169 | 1 | own hand size / 3 |
| 170 | 1 | opponent hand size / 3 |

Cards are ids `suit * 10 + s` with `s = 0` the strongest (`A, 3, K, Q, J, 7, 6,
5, 4, 2`) and `points = [11, 10, 4, 3, 2, 0, 0, 0, 0, 0]`. A leakage test
constructs states with identical public information but different opponent
hands and stock orders and asserts byte-identical observations
(`tests/test_obs.py`). `privileged()` and `full_state()` are clearly separate
from policy observations. For the formal state-vs-observation (POMDP) picture
and what each API call exposes, see [docs/pomdp.md](docs/pomdp.md).

## Rules summary

Short version (the authoritative spec, including the exact RNG stream and the
sample policies, is [docs/rules.md](docs/rules.md)):

- 40 cards, 4 suits × 10 ranks; total 120 points. Deal 3 cards to seat 0, 3 to
  seat 1; flip the next card as the **briscola** (trump suit for the game).
  The stock is the other 33 undealt cards above the briscola, which sits at
  the bottom and is drawn last (34 cards in stock).
- The starting leader is chosen 50/50 from the RNG. Leader plays any card,
  follower plays any card — **no obligation to follow suit or trump**. If
  either card is trump the higher trump wins; otherwise if the follower
  matched the led suit the higher card wins; otherwise the leader wins. "Higher"
  means smaller strength index.
- The winner collects both cards' points and leads the next trick. If the
  stock is non-empty the winner draws first, then the loser. Draws happen
  after each of the first 17 tricks; tricks 18–20 are played without drawing.
- After 20 tricks the higher point total wins; **60–60 is a tie** (reported as
  `result = 2`, reward `0`, reward zero in both modes). 20 tricks × 2 plays =
  40 decisions per game.

## Using it outside RL: the `Game` facade

The core is a simulator, so the same engine can back bots, analysis, hot-seat
play, replays or a web backend through a thin imperative facade with rich card
objects, an event log, plain-text rendering and JSON round-trips. Details:
[docs/game.md](docs/game.md).

```python
from briscola_vec import Game

game = Game(seed=42)
print(game.render())            # plain-text board: briscola, table, hands, score, stock, ...

event = game.play("Q of Denari")     # Card, card id, or name ("A of Spade", "asso di spade", ...)
print(event.seat, event.card, event.trick_winner, event.drawn, event.points)

while not game.is_over:
    game.play(game.legal_moves[0])   # your bot / UI chooses from game.legal_moves

print(game.scores, game.winner)      # e.g. (61, 59) 0     winner: 0, 1, or 2 for a 60-60 tie

snapshot = game.to_dict()            # JSON-serializable: position, history, seed stream
restored = Game.from_dict(snapshot)  # exact continuation, same events and scores
```

- `Game.position` → immutable `Position` with `hands`, `stock`, `briscola`,
  `table_card`, `leader`, `to_act`, `points`, `tricks_done`, `seen`, `done`,
  `result`, `legal_moves`. `Game.history` is the list of `Event`s.
- `Game` is full-information by design (it is a simulator). For a real player
  or UI, expose only the public fields (`table_card`, `briscola`, own hand,
  `points`, `stock_count`, `legal_moves`, `history`, `render()`).
- It is not a network server or session manager, and `render()` is plain text
  only — no graphics/UI is included.

## Benchmarks

Reproduce with (single-threaded):

```bash
python benchmarks/bench.py --seconds 1.0           # Python API + sample_games, markdown + JSON output
cargo run --release -p briscola-core --example bench_core -- --seconds 1.0   # pure Rust core
```

Methodology: each measured call is timed with `perf_counter_ns` and the loop
runs until >= 1 s of timed calls elapsed, on an otherwise idle machine. For
`step` / `step_engine` rows the legal-card selection (`greedy_actions()`)
happens outside the timer, so those rows measure the environment call itself;
the `step+greedy` column times policy + step together. `games/s =
decisions/s / 40` (every game has exactly 40 decisions); the `step` games/s is
computed from observed auto-reset events and matches. Raw outputs are in
[`benchmarks/results/`](benchmarks/results/).

### Measured environment

| | |
|---|---|
| CPU | 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz (16 logical CPUs, WSL2) |
| Platform | Linux 6.18.58.1-microsoft-standard-WSL2 x86_64, 7.61 GiB RAM |
| Python | CPython 3.12.16, NumPy 2.5.5 |
| Rust | rustc 1.101.0 (release: `opt-level=3`, `lto="fat"`, `codegen-units=1`, `panic="abort"`) |
| Package | briscola-vec 1.0.0, single thread |

### Python `step()` API (full outputs = obs + mask + all info arrays)

| batch | step (full) decisions/s | step (full) games/s | step (full) ns/decision | engine-only decisions/s | engine-only games/s | engine-only ns/decision | step+greedy decisions/s | greedy_actions ns/call |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 343,789 | 8,595 | 2908.8 | 415,856 | 10,396 | 2404.7 | 276,002 | 879 |
| 16 | 4,454,542 | 111,360 | 224.5 | 6,200,663 | 155,024 | 161.3 | 3,013,967 | 980 |
| 64 | 9,082,517 | 227,071 | 110.1 | 18,894,114 | 472,319 | 52.9 | 5,670,813 | 1451 |
| 256 | 15,377,582 | 384,254 | 65.0 | 42,823,322 | 1,070,589 | 23.4 | 9,180,883 | 2825 |
| 1024 | 13,047,526 | 325,625 | 76.6 | 64,199,209 | 1,604,596 | 15.6 | 8,764,024 | 10193 |
| 4096 | 11,438,618 | 286,682 | 87.4 | 68,874,069 | 1,720,316 | 14.5 | 9,024,870 | 80908 |

At batch 1 the call is dominated by fixed Python/NumPy call overhead (~2.9 µs
per `step`). Throughput rises steeply with batch size and is limited by
memory bandwidth at 1024–4096 (writing `n × 171` float32 observations plus the
mask and info arrays every step). In repeated runs on this WSL2 laptop, batch
1024 full `step` measured between ~7.9M and ~14.6M decisions/s; the table
above is one complete saved run, not a best-of.

### GPU environment benchmark

`TorchBriscola` (CUDA, RTX 3050 Ti Laptop 4 GB, sm_86, torch 2.2.2+cu121,
nvcc 12.4, WSL2) vs the CPU Rust `VecBriscola` on the same machine. Full env
stepping only (obs + mask + info), precomputed legal actions, GPU actions and
outputs staying on device. Reproduce with:

```bash
.venv311/bin/python benchmarks/bench_cuda.py \
    --sizes 1024,4096,8192,16384,32768,65536 --seconds 1.0 --steps 80
```

A separate training run was active on the machine during this measurement, so
absolute CPU numbers are lower than the idle-machine table above; treat the
ratio as the useful number.

| n | CPU µs/step | CPU M decisions/s | GPU µs/step | GPU M decisions/s | GPU speedup |
|---:|---:|---:|---:|---:|---:|
| 1024 | 154.9 | 6.61 | 67.9 | 15.07 | 2.28x |
| 4096 | 578.0 | 7.09 | 178.6 | 22.94 | 3.24x |
| 8192 | 1380.6 | 5.93 | 226.8 | 36.12 | 6.09x |
| 16384 | 3139.6 | 5.22 | 613.0 | 26.73 | 5.12x |
| 32768 | 6798.5 | 4.82 | 926.9 | 35.35 | 7.33x |
| 65536 | 31966.4 | 2.05 | 1934.9 | 33.87 | 16.52x |

The CUDA path plateaus around ~35M decisions/s on this 4 GB laptop GPU
(memory-bound on the 684-byte observation write per decision plus kernel
launch overhead). Details and full-GPU PPO training numbers are in
[`benchmarks/results/bench_cuda.md`](benchmarks/results/bench_cuda.md).

### Pure Rust core (`bench_core`, random-legal loop, no Python)

| batch | engine-only decisions/s | engine-only games/s | engine-only ns/decision | full (obs+mask) decisions/s | full games/s | full ns/decision |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32,259,272 | 806,481 | 31.0 | 17,084,883 | 427,122 | 58.5 |
| 16 | 36,563,981 | 914,087 | 27.3 | 18,212,130 | 455,294 | 54.9 |
| 64 | 37,338,846 | 933,433 | 26.8 | 15,595,291 | 389,831 | 64.1 |
| 256 | 43,581,604 | 1,089,387 | 22.9 | 17,068,050 | 426,497 | 58.6 |
| 1024 | 36,632,106 | 915,803 | 27.3 | 17,904,084 | 447,194 | 55.9 |
| 4096 | 40,518,354 | 1,012,959 | 24.7 | 14,016,919 | 348,801 | 71.3 |

The engine-only loop includes choosing a random legal card for every env;
observation/mask encoding roughly doubles the cost per decision (it is the
main bottleneck of the full path, dominated by scattering one-hot bits and
zero-filling 684 bytes per env).

### `sample_games()` fast path (one Rust call, no Python loop)

| policy | games/s | decisions/s | ns/decision |
|---|---:|---:|---:|
| random | 1,372,436 | 54,897,445 | 18.2 |
| greedy | 808,712 | 32,348,495 | 30.9 |

"greedy" is a more complex policy (bit iteration + trick lookups), which
explains the lower numbers than "random".

### Targets

| Target | Measured | Status |
|---|---|---|
| Python `step()` with full obs/mask/info at batch 1024: >= 2,000,000 decisions/s (>= 50,000 games/s) | 13.05M decisions/s, 325.6k games/s (run table) | **met** |
| Engine-only (no observation encoding) in Rust: >= 10,000,000 decisions/s | 32–44M decisions/s (pure Rust) | **met** |
| Batch sizes 1, 16, 64, 256, 1024, 4096 scale well | 0.34M → 15.4M → 11.4M decisions/s; ns/decision 2909 → 65 → 87 | see tables |

Run-to-run numbers vary by roughly ±30% on this shared WSL2 host; the
ordering and the margin over the targets are consistent across runs.

## Tests and correctness

The rule-conformance testing infrastructure is described in detail in
[docs/testing.md](docs/testing.md). One-command entry points:

```bash
cargo test --release -p briscola-core     # 25 Rust rule/invariant tests
pytest -q                                 # 96 CPU tests (+16 CUDA tests when a GPU/torch is available)
pytest tests/test_cuda.py -q              # CUDA parity tests (16; skipped without CUDA)
python scripts/verify_rules.py            # standalone rule audit: 42 checks, ~7 s
python scripts/verify_rules.py --quick    # shorter audit for CI, ~2 s
python scripts/smoke.py                   # quick end-to-end script
make test verify smoke bench              # shortcuts, see `make help`
```

**CUDA tests** (`tests/test_cuda.py`, run with a CUDA-enabled torch, e.g.
`.venv311/bin/python -m pytest tests/test_cuda.py -q`) check parity with the
CPU Rust engine step-by-step and on the full internal state over random
trajectories for all four reward modes × auto-reset on/off, explicit seeds
(including `2**64-1`), determinism, slot independence, greedy/privileged
outputs, debug-mode `ValueError` atomicity, input validation, and `observe()`.
They are skipped automatically when torch or CUDA is unavailable.

The audit (`scripts/verify_rules.py [--games N] [--json out.json]`) re-checks
the rules independently of pytest and prints a `[PASS]`/`[FAIL]` line with
evidence for each check: exhaustive trick resolution against an independent
rule, rule probes through the real engine, deal equality with the oracle,
chi-square shuffle uniformity, differential simulation of random-legal games
against the oracle, randomized hidden-information leakage fuzzing, batch
determinism/slot independence/auto-reset streams, and the `Game` facade's JSON
round-trips.

What the test suite covers:

- **`tests/test_reference_vs_rust.py`** — 50,000 full games (2,000,000
  decisions) played through both the pure-Python reference and the Rust
  engine with identical seeds and identical recorded action sequences. After
  every decision it compares the complete 171-float observation **byte-exact**,
  the legal mask, points, trick winner, done, next seat, rewards, and the final
  result. It also checks `sample_games` ("random" and "greedy") against the
  reference game-by-game.
- **`tests/test_rules.py`** — each trick-resolution branch (both trumps,
  leader-trump, follower-trump, follow-suit stronger/weaker, off-suit,
  equal-strength off-suit, seat-1 leading), no follow-suit obligation, winner
  draws first then loser, exposed briscola drawn last after trick 17, no draws
  in tricks 18–20, 60–60 tie via a crafted final trick and via a real random
  game, exhaustive trick-table check, card/point conservation over full games.
  The crafted scenarios run on the reference *and* on the real Rust engine via
  `set_state`.
- **`tests/test_batch.py`** — Step contract (shapes/dtypes/values), same-seed
  reproducibility (all four reward modes incl. dense per-trick payouts vs
  point deltas, auto-reset on/off), reset with explicit
  seeds, slot independence from other slots' actions and from batch size
  (300-step traces across multiple auto-resets), auto-reset terminal/fresh-game
  semantics checked against the reference deal, `auto_reset=False` terminal
  behavior, invalid-action errors naming the env index with no state change,
  rewards zero-sum and nonzero only on done, mask == hand, privileged view
  consistency, greedy policy agreement, `step_engine` == `step`.
- **`tests/test_obs.py`** — layout constants, observation equality against the
  reference at every offset and step, byte-identical observations for states
  with identical public information but different opponent hands/stock orders,
  exposed-briscola block before/after the briscola is drawn.
- **`tests/test_fuzz.py`** — 1500 steps × 64 envs (96,000 decisions) of random
  legal play checking obs/mask/state invariants every step and bit-level card
  conservation every 10 steps, plus 20,000-game `sample_games` runs for both
  policies.
- **`tests/test_verify.py`** — chi-square shuffle-uniformity test over 10,240
  deals (briscola position, first-drawn card, opening-hand membership, 50/50
  starting leader), randomized hidden-information leakage fuzz over consistent
  public states with different hidden completions, and random single-trick
  positions through the real engine compared with an independent rule.
- **`tests/test_wrappers.py`** — `SelfPlayEnv` trajectories replayed against a
  fresh `VecBriscola`, `BriscolaGymEnv` full episodes (both opponents, all four
  reward modes), seed determinism, callable opponents, illegal actions, render,
  `gym.make("BriscolaVec-v0")` registration with a dense reward;
  PettingZoo AEC wrapper including `pettingzoo.test.api_test`, a rollout
  compared step-by-step to the reference and dense reward totals; `Game` facade
  compared to the reference over full games, JSON round-trips (mid-game and
  terminal), all reward modes, rendering, card parsing, and a real 60–60 tie.

The Rust core additionally has unit tests for the same rule branches and
batch invariants (`crates/briscola-core/tests/rules.rs`).

## Repository layout

```
crates/
  briscola-core/          pure Rust: cards.rs, rng.rs, env.rs, vec.rs, sample.rs, render.rs
    examples/bench_core.rs
    tests/rules.rs
  briscola-py/            PyO3 + numpy bindings (crate _briscolavec)
python/briscola_vec/      Python package
  __init__.py  obs.py  vec_env.py  policies.py  selfplay.py  gym_env.py
  pettingzoo_env.py  game.py  cards.py  cuda_env.py
  _cuda_src/briscola_cuda.cu   CUDA kernel + torch C++ extension source
tests/                    pytest suite + reference.py (pure-Python oracle) + helpers.py
  test_cuda.py            CUDA-backend parity tests (skipped without CUDA)
benchmarks/bench.py       throughput benchmark; results/ holds saved runs
benchmarks/bench_cuda.py  CPU vs CUDA environment throughput benchmark
examples/random_selfplay.py
scripts/train_ppo.py      self-play/league PPO trainer (CPU or GPU env)
scripts/smoke.py          quick end-to-end smoke script
scripts/verify_rules.py   standalone rule audit (42 checks, JSON export)
arena/                    optional FastAPI web UI/API to play against checkpoints
docs/                     rules.md, obs.md, pomdp.md, api.md, game.md,
                          testing.md, showcase_prompt.md
TRAINING.md               training guide (CPU and fully-GPU PPO paths)
Makefile                  install / build / test / verify / smoke / bench shortcuts
```

## Limitations and scope

- **2-player Briscola only** in v1. 4-player partnership Briscola and Briscola
  Chiamata are out of scope. The core is structured to allow them later:
  `EnvState` is a fixed-size `Copy` struct, trick resolution is a data table
  (`cards.rs`), and the batch layer only assumes per-slot state and an
  `encode_obs` function.
- **Observation encoding v1 is fixed** at 171 floats. Changing it requires
  bumping `OBS_VERSION` and updating `crates/briscola-core/src/vec.rs`,
  `python/briscola_vec/obs.py` and `docs/obs.md`.
- **Training code**: `scripts/train_ppo.py` (documented in
  [TRAINING.md](TRAINING.md)) trains a masked actor-critic with self-play/league
  PPO on either the CPU Rust env or the CUDA env (`--env-device cuda`).
  `privileged()` exists for critics/debugging; it is not a policy input.
- **GPU backend scope**: `TorchBriscola` covers `reset`, `step`, `observe`,
  `greedy_actions`, `privileged` and `full_state`; it does not implement
  `set_state`/`render` (use CPU `VecBriscola`), returns `points` as `int16`,
  requires torch + CUDA toolkit at first use, and its fast path does not
  report illegal actions (use `debug=True`). GPU trajectories match CPU
  step-for-step for the same seeds/actions, but stochastic policy sampling and
  random-opponent draws use the torch CUDA RNG, so full training runs are not
  bit-identical between the CPU and GPU env paths.
- **GPU performance caveat**: with small MLPs the eager PyTorch rollout is
  dominated by kernel launch/dispatch overhead (more so on WSL2), so the
  end-to-end training speedup at small batches is modest; the GPU env pays off
  at batch sizes of several thousand and beyond, or when using CUDA graphs /
  larger `--minibatch`.
- **Versioning**: package semver is `1.0.0`; the observation layout is
  `OBS_VERSION = 1` (unchanged since 0.1.0); Gymnasium id is `BriscolaVec-v0`.
  See [docs/api.md](docs/api.md#versioning).
- **`Game` facade**: single game per object, plain-text render, full-information
  positions, no networking/session layer, no graphics.
- **Verification is empirical, not a machine-checked proof**: the oracle and
  the engine could in principle share a misreading of the rules, which is why
  the rule probes assert hand-computed outcomes and the trick rule is
  implemented independently in the audit script as well (see
  [docs/testing.md](docs/testing.md#what-this-does-not-prove)).
- **Benchmark machine**: numbers are from one WSL2 laptop; absolute numbers
  will differ on other hardware, but the API and scaling behavior carry over.
- **Gymnasium's generic `check_env`** is not applicable to `BriscolaGymEnv`
  because it samples unmasked actions, while the env rejects illegal actions
  with `ValueError` by design (use `action_mask()` / `info["mask"]`).

## License

MIT — see [LICENSE](LICENSE).
