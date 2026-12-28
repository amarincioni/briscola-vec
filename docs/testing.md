# Testing infrastructure

The project treats "the simulator follows the rules of Briscola" as a claim
that must be demonstrated at several independent levels. Nothing here relies
on the Rust engine agreeing with itself: the oracle is a separate, deliberately
naive Python implementation of the rules (`tests/reference.py`), and the audit
script re-implements the trick rule a third time.

## How to run everything

| Command | What it runs | Typical time |
|---|---|---|
| `pytest -q` (or `make test`) | 96 pytest tests, including the 50,000-game oracle cross-check | ~25–30 s |
| `cargo test --release -p briscola-core` (or `make rust-test`) | 25 Rust rule/invariant tests on the core | ~5 s (+ build) |
| `python scripts/verify_rules.py` (or `make verify`) | standalone rule audit, 42 checks | ~7 s |
| `python scripts/verify_rules.py --quick` (or `make verify-quick`) | shorter audit for CI | ~2 s |
| `python scripts/smoke.py` | no-pytest end-to-end smoke script | ~1 s |
| `python examples/random_selfplay.py` | tiny self-play example | <1 s |

CI (`.github/workflows/ci.yml`) runs `cargo test --release -p briscola-core`,
installs the package on Python 3.10 and 3.12, runs the full pytest suite
(including the 50,000-game cross-check), `scripts/verify_rules.py --quick`,
`scripts/smoke.py` and the example.

### CUDA backend tests

`tests/test_cuda.py` (run with `.venv311/bin/python -m pytest tests/test_cuda.py -q`;
auto-skipped when torch/CUDA is unavailable) cross-checks `TorchBriscola`
against the Rust engine: step outputs and full internal state over random
trajectories for all four reward modes × auto-reset on/off, explicit seeds up
to `2**64-1`, determinism and slot independence, `greedy_actions` /
`privileged` / `observe` parity, input validation, and debug-mode `ValueError`
atomicity (no slot mutated on error). The CUDA distribution and training
script parity helpers are covered by the manual checks recorded in
`benchmarks/results/bench_cuda.md`.

## The layers

### 1. Pure-Python oracle (`tests/reference.py`)

A ~330-line implementation written for obviousness: plain lists, plain loops,
no bit tricks, no NumPy. It re-implements the same SplitMix64 stream and
Lemire bounded sampling as the Rust engine (documented in
[rules.md](rules.md#rng-shared-by-the-rust-engine-and-the-python-oracle)) so
that both implementations produce the same shuffle, deal, briscola and
starting leader from a seed. It exposes `new_game(seed, env_index,
game_counter)`, `step(state, card, reward_mode)`, `trick_winner_seat`,
`greedy_action`, `make_custom_state` (for crafted positions) and helpers.
It is also exercised directly by the rule tests, so a bug in it would show up
as a disagreement with the Rust engine.

### 2. Targeted rule tests (`tests/test_rules.py`, `crates/briscola-core/tests/rules.rs`)

Every rule branch is checked in isolation on a crafted position, driven
through the **real Rust engine** (via `VecBriscola.set_state`) and through the
reference, with all intermediate states compared:

- Trick resolution: both trumps (follower stronger / leader stronger), leader
  trump vs non-trump, follower trump vs non-trump, follower trump vs a led
  ace, follower matching suit with a stronger / weaker card, follower
  off-suit with an ace, off-suit equal strength, seat 1 leading.
- Exhaustive table check: all 4 × 40 × 40 × 2 = 12,800 `(trump, led, follow,
  leader)` cases for `trick_winner` and the NumPy `TRICK_TABLE`.
- No follow-suit or trump obligation (discard off-suit while holding the led
  suit; ruff while holding the led suit; follow suit while holding a trump).
- Winner draws first, then the loser — for both a leader win and a follower
  win — and the winner leads the next trick.
- The exposed briscola is visible in the observation while in stock, drawn
  last by the loser of trick 17, then behaves as a normal trump; the
  exposed-briscola block becomes zero while `seen` keeps the card.
- No draws in tricks 18, 19, 20; hand sizes 3 → 2 → 1 → 0; game ends exactly
  after trick 20.
- 60–60 tie: crafted final trick, a real random-legal game ending 60–60, and
  batched reporting (`result == 2`, zero reward in both `"win"` and `"margin"`
  modes, fresh game after auto-reset). Rust unit tests and pytest also check
  that the dense reward modes (`"trick_points"`, `"trick_margin"`) pay exactly
  the completed trick's points on the completing step and sum over a game to
  own points / 120 or the final margin respectively.
- Card and point conservation over full games (every card played exactly once,
  120 points total, 40 decisions, 20 tricks).

### 3. Differential simulation (`tests/test_reference_vs_rust.py`)

50,000 full games = 2,000,000 decisions are played through both the oracle and
the Rust batch engine with identical seeds and identical action sequences
(chosen by the reference). After **every** decision the test compares, exactly:

- the complete 171-float policy observation (byte-exact `float32`),
- the legal mask,
- acting seat / next seat, points, trick winner, done, terminal rewards,
- the final result.

The oracle's expected observation is rebuilt from its public fields only, so
this simultaneously validates every offset of the observation layout. It also
checks `sample_games` for both built-in policies game-by-game against the
reference.

### 4. Invariants and fuzz (`tests/test_fuzz.py`, `tests/test_batch.py`)

- 1,500 steps × 64 envs (96,000 decisions) of random-legal play checking
  observation/mask/point/reward invariants on every step and bit-level card
  conservation (hands, stock, played/seen, briscola) every 10 steps.
- 20,000-game `sample_games` runs for both policies.
- Batch semantics: constructor/argument validation, exact reproducibility
  (all four reward modes, including dense per-trick payouts checked against
  `Step.points` deltas, auto-reset on/off), slot independence from other slots'
  actions and from batch size over traces spanning several auto-resets,
  auto-reset seed stream checked against the oracle's fresh deal, terminal
  handling with `auto_reset=False`, `ValueError` for illegal actions naming the
  env index with the batch left unchanged (including wrong shapes/dtypes and
  non-contiguous/list/int32 inputs), rewards zero-sum and nonzero only on
  `done`, mask == hand, `privileged()` consistency, `step_engine` == `step`.

### 5. Statistical and randomized checks (`tests/test_verify.py`, `scripts/verify_rules.py`)

- **Shuffle uniformity**: chi-square goodness-of-fit over 10,240 deals
  (deterministic seeds) for the briscola position, the first-drawn card,
  opening-hand membership of each card and the 50/50 starting leader;
  structural checks (34-card stock, briscola last, never first drawn, every
  deal a 40-card permutation). Fixed seeds mean the test is deterministic;
  thresholds are ~7σ (chi-square p ≈ 1e-7).
- **Leakage fuzz**: random *consistent* mid-game public states (any completed
  tricks 0..16, either seat acting, open or closed trick, random points) each
  completed with two different hidden splits (opponent hand and stock order
  both differ). Asserts byte-identical observations/masks, and that the
  observation equals the reference's public-fields encoding. The fixed example
  in `tests/test_obs.py` covers the same property in a hand-checked case.
- **Random single-trick positions** through the real engine compared with a
  third, independent implementation of the trick rule (winner, points,
  rewards, result, turn order).

### 6. Wrappers and facade (`tests/test_wrappers.py`)

`SelfPlayEnv` trajectories replayed against a fresh `VecBriscola`;
`BriscolaGymEnv` complete episodes for both built-in opponents and all four
reward modes, seed determinism, callable opponents, illegal actions, render,
and the versioned `gym.make("BriscolaVec-v0")` registration; PettingZoo AEC
wrapper (including `pettingzoo.test.api_test`, a rollout compared step by step
to the oracle and dense-reward totals); `Game` facade compared to the oracle
over full games, event log checks (17 draw events, 20 tricks), JSON round
trips mid-game and at game end, reward modes, card parsing/formatting, render
smoke, real tie reporting.

## The standalone rule audit (`scripts/verify_rules.py`)

`pytest` is for development and CI; the audit script is a human-readable
report that can be run against any build (for example after rebuilding the
extension) without pytest installed:

```
briscola_vec rule audit
== Deck, points and rank ordering ==
[PASS] deck: 40 cards (4 suits x 10 ranks), 30 points per suit, 120 total
...
== Trick resolution (exhaustive table + full engine state machine) ==
[PASS] trick: exhaustive 6400 cases ... (mismatches=0)
[PASS] trick: engine state machine resolves 240 random single-trick positions ...
== Rule probes on the real Rust engine ==
...
== Deal, RNG stream and shuffle quality ==
[PASS] deal: shuffle uniformity over 20480 deals: briscola card counts chi2=40.2 ...
[PASS] deal: starting leader is uniform 50/50: seat0=10177, seat1=10303, chi2=0.78 ...
== Differential simulation: 3000 random-legal games vs pure-Python reference ==
[PASS] differential: 3000 games (120000 decisions): full 171-float obs, ... identical on every step
== Hidden-information leakage fuzz (250 random public states x 2 completions) ==
[PASS] leakage: 250 random public states: two completions ... byte-identical obs and masks
== Batch semantics: determinism, independence, auto-reset, errors, fuzz ==
...
== Non-RL Game facade: rules, history and JSON round-trip ==
...
RULE AUDIT SUMMARY: 42 passed, 0 failed, 42 checks, 6.9s
```

Options: `--games N` (differential games, default 3000; the pytest suite runs
50,000), `--seed`, `--leak-trials`, `--quick` (CI), `--json out.json`.

The audit groups its checks by the sections above; each `[PASS]` line includes
the concrete evidence (counts, chi-square values, branch coverage). It exits
non-zero if anything fails and is a good template for adding a new check: add
an `a.check(section, name, condition, detail)` call.

## Adding a new rule or feature

1. Write the rule down in [rules.md](rules.md) first if it is a rule change.
2. Add or update the oracle in `tests/reference.py` (keep it obvious).
3. Add a crafted probe in `tests/test_rules.py` (and/or
   `scripts/verify_rules.py`) that drives the real engine through `set_state`
   and asserts the expected winner / points / hands / observation.
4. If you changed the observation layout, bump `OBS_VERSION`, update
   `docs/obs.md`, `crates/briscola-core/src/vec.rs` and
   `python/briscola_vec/obs.py`; the cross-check rebuilds the observation from
   the oracle's public fields and will catch any disagreement immediately.

## What this does *not* prove

This is empirical verification, not a machine-checked proof. The statistical
tests use fixed seeds and very loose thresholds; they would catch gross
shuffle bias but are not a substitute for a cryptographic analysis of
SplitMix64. The differential cross-check is only as good as the oracle: if
both implementations shared the same misreading of the rules, it would not
catch it — which is why the rule probes assert hand-computed outcomes and the
trick rule is implemented independently in three places (Rust table, Python
oracle, audit script).
