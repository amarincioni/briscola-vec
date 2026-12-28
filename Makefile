# Developer shortcuts for briscola-vec. Run `make help` for the list.
PYTHON ?= python

.PHONY: help install build rust-test test test-cuda verify verify-quick smoke bench bench-cuda clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-13s %s\n", $$1, $$2}'

install: ## build & install the extension in editable mode (needs maturin + a virtualenv)
	maturin develop --release

build: ## build a release wheel into dist/
	maturin build --release --out dist

rust-test: ## Rust core rule/invariant tests (cargo test, release profile)
	cargo test --release -p briscola-core

test: ## full pytest suite (includes the 50,000-game reference cross-check)
	$(PYTHON) -m pytest -q

test-cuda: ## CUDA backend parity tests (needs a CUDA-enabled torch; skipped otherwise)
	$(PYTHON) -m pytest tests/test_cuda.py -q

verify: ## standalone rule audit: 42 checks over rules, deals, leakage, batches (~7 s)
	$(PYTHON) scripts/verify_rules.py

verify-quick: ## shorter rule audit (CI / pre-commit, ~2 s)
	$(PYTHON) scripts/verify_rules.py --quick

smoke: ## smoke script + tiny self-play example
	$(PYTHON) scripts/smoke.py
	$(PYTHON) examples/random_selfplay.py

bench: ## throughput benchmark (Python API + pure Rust core)
	$(PYTHON) benchmarks/bench.py --seconds 1.0
	cargo run --release -p briscola-core --example bench_core -- --seconds 1.0

bench-cuda: ## CPU vs CUDA environment throughput benchmark (needs torch CUDA)
	$(PYTHON) benchmarks/bench_cuda.py --seconds 1.0

clean:
	rm -rf target dist build
