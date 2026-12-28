# Showcase prompt (copy & paste into another chat)

Paste the block below into a fresh chat with a coding-capable assistant (one
that can run shell commands). It asks the assistant to install the repository,
verify the rules with the shipped testing infrastructure, run the examples and
benchmark, explain the POMDP/observation design, and run a small experiment of
its own. A shorter static-only variant follows.

````markdown
You are going to showcase and verify a small open-source project for me by actually running it, not just describing it. Be concrete, report real command output, and do not modify repository files.

Repository: https://github.com/amarincioni/briscola-vec
What it is: a fast, vectorized, self-contained 2-player Briscola simulator for reinforcement learning. Pure-Rust core (fixed-size Copy state, u64 bitmasks, precomputed trick lookup table, per-slot SplitMix64 streams), PyO3 + NumPy bindings (batched stepping with the GIL released, no Python loop over environments), Python wrappers (VecBriscola, SelfPlayEnv, BriscolaGymEnv, optional PettingZoo AEC wrapper), a non-RL single-game facade (Game), and a pure-Python reference oracle used to cross-check the Rust engine over 50,000 games.

Environment needed: Python >= 3.10 with pip, and a Rust toolchain (stable; cargo and rustc on PATH).

Step 1 - install in a fresh directory:
  git clone https://github.com/amarincioni/briscola-vec.git
  cd briscola-vec
  python -m venv .venv
  source .venv/bin/activate          # Windows: .venv\Scripts\activate
  pip install maturin numpy pytest gymnasium pettingzoo
  maturin develop --release
(If maturin develop complains about a missing virtualenv, the venv is not activated.)

Step 2 - verify the rules with the shipped testing infrastructure and report the summary lines:
  cargo test --release -p briscola-core
  pytest -q
  python scripts/verify_rules.py
  python scripts/smoke.py
Expected: 25 Rust tests pass; 96 pytest tests pass (includes a 50,000-game / 2,000,000-decision step-by-step comparison against tests/reference.py); the rule audit prints "42 passed, 0 failed"; smoke prints "smoke OK". If anything fails, stop, report the exact error, and include your OS, Python and Rust versions.

Step 3 - run these snippets and show the actual outputs:
(a) Batched engine: VecBriscola(num_envs=4, seed=0); reset(); loop 40 times with actions = step.mask.argmax(axis=1).astype(np.int64); print step.done, step.points, step.rewards, step.obs.shape and step.mask.shape.
(b) Self-play: SelfPlayEnv(num_envs=64, seed=0); collect(GreedyPolicy(), RandomPolicy(seed=0), steps=40); print trajectory shapes, the number of finished games, and the win/draw/loss split between seat 0 (greedy) and seat 1 (random).
(c) Non-RL facade: g = Game(seed=42); print g.render(); play "Q of Denari"; finish the game with g.legal_moves[0]; print g.scores and g.winner; do g2 = Game.from_dict(json.loads(json.dumps(g.to_dict()))) and show g2.position == g.position.

Step 4 - benchmark on this machine and report the actual numbers (the README numbers come from an i7-11800H WSL2 laptop and will differ):
  python benchmarks/bench.py --seconds 0.5
Report the rows for batch 1024 and 4096: step (full) decisions/s, games/s and ns/decision, engine-only decisions/s, and sample_games games/s.

Step 5 - inspect the code and explain briefly, citing file paths:
  - Where the rules live (docs/rules.md; crates/briscola-core/src/cards.rs for the trick lookup table and env.rs for the state machine) and how each rule branch is tested (tests/test_rules.py, tests/reference.py, scripts/verify_rules.py).
  - The 171-float observation layout (docs/obs.md, python/briscola_vec/obs.py) and why it cannot leak hidden information (tests/test_obs.py, tests/test_verify.py, the leakage section of scripts/verify_rules.py).
  - Why this is a POMDP from one seat's perspective even though full_state() and privileged() exist: state vs observation (docs/pomdp.md). Say clearly which fields are state and which are the policy observation.
  - The four reward modes (win, margin, trick_points, trick_margin): when each is paid, whether it is zero-sum, and what a seat's total return over a game equals (docs/rules.md). Then run a 4-env VecBriscola for 40 steps with random legal actions for each mode and check that the summed rewards match the final points (e.g. trick_margin sum == margin).

Step 6 - run one small experiment of your own: estimate the win/draw/loss percentages of GreedyPolicy (as both seats, i.e. greedy vs greedy) and of greedy (seat 0) versus random (seat 1) over at least 10,000 games using the library (e.g. SelfPlayEnv with auto-reset, or sample_games), and report the percentages, the method you used, and how long it took.

Finish with a structured summary: one section per step, the actual measured numbers, anything that looked surprising or off, and whether you would use this in an RL project. Do not edit the repository; scratch scripts outside the repo are fine.
````

## Static-only variant (no code execution)

````markdown
Review the repository https://github.com/amarincioni/briscola-vec as a senior RL/systems engineer, without running code. Read README.md, docs/rules.md, docs/obs.md, docs/api.md, docs/pomdp.md, docs/testing.md, the Rust core in crates/briscola-core/src, the PyO3 bindings in crates/briscola-py/src/lib.rs, the pure-Python oracle in tests/reference.py, and the tests. Then explain concisely:
1. How each Briscola rule (trick resolution, draws, exposed briscola drawn last, 60-60 tie, rewards) is implemented and where it is tested; note any rule you cannot find evidence for.
2. The 171-float observation layout and why it cannot leak the opponent hand or stock order; name the hidden fields and where the policy observation is built.
3. Why the game is a POMDP from one seat's perspective, and what the difference is between full_state(), privileged() and Step.obs.
4. How the 50,000-game reference cross-check works and what it would and would not catch.
5. Any bugs, edge cases or misleading claims you can find, with file and line references. Be specific and critical.
````
