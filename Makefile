# Developer shortcuts for briscola-vec. Run `make help` for the list.
PYTHON ?= python

.PHONY: help install build rust-test test verify verify-quick smoke bench clean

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

verify: ## standalone rule audit: 41 checks over rules, deals, leakage, batches (~7 s)
	$(PYTHON) scripts/verify_rules.py

verify-quick: ## shorter rule audit (CI / pre-commit, ~2 s)
	$(PYTHON) scripts/verify_rules.py --quick

smoke: ## smoke script + tiny self-play example
	$(PYTHON) scripts/smoke.py
	$(PYTHON) examples/random_selfplay.py

bench: ## throughput benchmark (Python API + pure Rust core)
	$(PYTHON) benchmarks/bench.py --seconds 1.0
	cargo run --release -p briscola-core --example bench_core -- --seconds 1.0

clean:
	rm -rf target dist build
