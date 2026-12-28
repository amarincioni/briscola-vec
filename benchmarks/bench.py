#!/usr/bin/env python3
"""Throughput benchmark for briscola_vec.

Measures, for each batch size, single-threaded on the current core:

* ``step``           -- full Python API: obs (171 f32/env), mask, and all info arrays
* ``step_engine``    -- Python API without observation / mask encoding
* ``step+greedy``    -- full ``step`` plus the ``greedy_actions()`` policy call (untimed otherwise)
* ``greedy_actions`` -- cost of the greedy policy call itself
* ``sample_games``   -- one-shot Rust fast path ("random" and "greedy" policies)

Notes on methodology
--------------------
* The measured call is timed per invocation with ``time.perf_counter_ns``
  and the loop runs until at least ``--seconds`` of measured time elapsed.
  The policy used to choose legal actions (``greedy_actions()``) runs outside
  the timed region for the ``step`` / ``step_engine`` rows, so those rows
  measure the environment call itself. The ``step+greedy`` row includes both.
* Decisions/s x 1/40 = games/s, because every Briscola game has exactly 40
  decisions (20 tricks x 2 plays). For ``step`` the games/s column is computed
  from the auto-reset events actually observed, which also validates it.
* Single-threaded Python process. No torch, no threads.

Usage::

    python benchmarks/bench.py
    python benchmarks/bench.py --sizes 1,64,1024 --seconds 0.3 --json out.json --md out.md
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import briscola_vec  # noqa: E402
from briscola_vec import VecBriscola, sample_games  # noqa: E402

DECISIONS_PER_GAME = 40
DEFAULT_SIZES = "1,16,64,256,1024,4096"


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def rust_version() -> str:
    import shutil

    rustc = shutil.which("rustc")
    if rustc is None:
        candidate = Path.home() / ".cargo" / "bin" / "rustc"
        if candidate.exists():
            rustc = str(candidate)
    if rustc is None:
        return "not found"
    try:
        out = subprocess.run(
            [rustc, "--version"], capture_output=True, text=True, timeout=10, check=False
        )
        return out.stdout.strip() if out.returncode == 0 else "not found"
    except (OSError, subprocess.SubprocessError):
        return "not found"


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def environment_info() -> dict:
    mem_gib = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    mem_gib = round(int(line.split()[1]) / (1024 * 1024), 2)
                    break
    except OSError:
        pass
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "memory_gib": mem_gib,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy_version": np.__version__,
        "briscola_vec_version": briscola_vec.__version__,
        "rustc_version": rust_version(),
        "git_commit": git_commit(),
    }


def _timed(fn, seconds: float, warmup: int = 20):
    """Time ``fn()`` per invocation until ``seconds`` of measured time elapsed."""
    for _ in range(warmup):
        fn()
    total_ns = 0
    calls = 0
    target = seconds * 1e9
    perf = time.perf_counter_ns
    while total_ns < target:
        t0 = perf()
        fn()
        t1 = perf()
        total_ns += t1 - t0
        calls += 1
    return calls, total_ns


def _row(calls: int, total_ns: float, decisions_per_call: int, games: int | None = None) -> dict:
    seconds = total_ns / 1e9
    decisions = calls * decisions_per_call
    dec_per_s = decisions / seconds
    if games is None:
        games_per_s = dec_per_s / DECISIONS_PER_GAME
    else:
        games_per_s = games / seconds
    return {
        "calls": calls,
        "seconds": seconds,
        "decisions": decisions,
        "decisions_per_s": dec_per_s,
        "games_per_s": games_per_s,
        "ns_per_decision": total_ns / decisions,
    }


def bench_batch(n: int, seconds: float) -> dict:
    vec = VecBriscola(n, seed=0xC0FFEE, reward="win", auto_reset=True)
    vec.reset()
    vec.greedy_actions()  # touch the lazy Python paths once

    # 1) Policy call alone.
    calls, ns = _timed(vec.greedy_actions, seconds)
    out = {"greedy_actions": {"calls": calls, "seconds": ns / 1e9, "ns_per_call": ns / calls, "ns_per_env": ns / (calls * n)}}

    # 2) Full step (obs + mask + info arrays).
    for _ in range(10):
        acts = vec.greedy_actions()
        vec.step(acts)
    total_ns = 0
    calls = 0
    dones = 0
    target = seconds * 1e9
    perf = time.perf_counter_ns
    while total_ns < target:
        acts = vec.greedy_actions()
        t0 = perf()
        st = vec.step(acts)
        t1 = perf()
        total_ns += t1 - t0
        calls += 1
        dones += int(st.done.sum())
    out["step_full"] = _row(calls, total_ns, n, games=dones)
    out["step_full"]["games_per_s_from_400"] = out["step_full"]["decisions_per_s"] / DECISIONS_PER_GAME

    # 3) Engine-only step (no obs / mask encoding).
    for _ in range(10):
        acts = vec.greedy_actions()
        vec.step_engine(acts)
    total_ns = 0
    calls = 0
    dones = 0
    while total_ns < target:
        acts = vec.greedy_actions()
        t0 = perf()
        st = vec.step_engine(acts)
        t1 = perf()
        total_ns += t1 - t0
        calls += 1
        dones += int(st.done.sum())
    out["step_engine"] = _row(calls, total_ns, n, games=dones)

    # 4) End-to-end: policy call + full step, both inside the timer.
    for _ in range(10):
        acts = vec.greedy_actions()
        vec.step(acts)
    total_ns = 0
    calls = 0
    dones = 0
    while total_ns < target:
        t0 = perf()
        acts = vec.greedy_actions()
        st = vec.step(acts)
        t1 = perf()
        total_ns += t1 - t0
        calls += 1
        dones += int(st.done.sum())
    out["step_plus_policy"] = _row(calls, total_ns, n, games=dones)
    return out


def bench_sample_games(seconds: float, policy: str, n_games: int = 262_144) -> dict:
    sample_games(16, 0, policy)  # warmup
    total = 0.0
    reps = 0
    games = 0
    perf = time.perf_counter
    while total < seconds:
        t0 = perf()
        sample_games(n_games, 1000 + reps, policy)
        t1 = perf()
        total += t1 - t0
        reps += 1
        games += n_games
    games_per_s = games / total
    return {
        "policy": policy,
        "games": games,
        "seconds": total,
        "games_per_s": games_per_s,
        "decisions_per_s": games_per_s * DECISIONS_PER_GAME,
        "ns_per_decision": total * 1e9 / (games * DECISIONS_PER_GAME),
    }


def fmt_int(x: float) -> str:
    return f"{x:,.0f}"


def fmt_si(x: float) -> str:
    for unit, scale in (("M", 1e6), ("K", 1e3)):
        if x >= scale:
            return f"{x / scale:.2f}{unit}"
    return f"{x:.0f}"


def print_report(info: dict, batches: dict, sample: list, args) -> str:
    lines: list[str] = []
    lines.append("briscola_vec benchmark")
    lines.append("=" * 78)
    lines.append(f"timestamp      : {info['timestamp_utc']}  (commit {info['git_commit'] or 'n/a'})")
    lines.append(f"cpu            : {info['cpu_model']} ({info['logical_cpus']} logical CPUs)")
    lines.append(f"platform       : {info['platform']}")
    lines.append(f"memory         : {info['memory_gib']} GiB")
    lines.append(f"python         : {info['python_implementation']} {info['python_version']}, numpy {info['numpy_version']}")
    lines.append(f"briscola_vec   : {info['briscola_vec_version']}")
    lines.append(f"rustc          : {info['rustc_version']}")
    lines.append(f"method         : single thread, >= {args.seconds:g}s timed per measurement, perf_counter_ns per call")
    lines.append("")

    lines.append("Table 1 - Python step() API (decisions/s and ns/decision; games/s = decisions/s / 40)")
    lines.append(
        "| batch | step (full) dec/s | step (full) games/s | step (full) ns/dec | engine-only dec/s | engine-only games/s | engine-only ns/dec | step+greedy dec/s | greedy_actions ns/call |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in sorted(batches):
        b = batches[n]
        sf, se, sp, gp = b["step_full"], b["step_engine"], b["step_plus_policy"], b["greedy_actions"]
        lines.append(
            f"| {n} | {fmt_int(sf['decisions_per_s'])} | {fmt_int(sf['games_per_s'])} | {sf['ns_per_decision']:.1f} "
            f"| {fmt_int(se['decisions_per_s'])} | {fmt_int(se['games_per_s'])} | {se['ns_per_decision']:.1f} "
            f"| {fmt_int(sp['decisions_per_s'])} | {gp['ns_per_call']:.0f} |"
        )
    lines.append("")
    lines.append("Table 2 - Rust sample_games() fast path (one call plays complete games, no Python loop)")
    lines.append("| policy | games/s | decisions/s | ns/decision |")
    lines.append("|---|---:|---:|---:|")
    for s in sample:
        lines.append(
            f"| {s['policy']} | {fmt_int(s['games_per_s'])} | {fmt_int(s['decisions_per_s'])} | {s['ns_per_decision']:.1f} |"
        )
    lines.append("")
    # Targets
    best_full = batches[max(batches)]["step_full"]["decisions_per_s"]
    best_engine = batches[max(batches)]["step_engine"]["decisions_per_s"]
    lines.append("Checks against targets (largest batch measured):")
    lines.append(
        f"  step() full outputs >= 2,000,000 decisions/s : {fmt_int(best_full)} -> {'PASS' if best_full >= 2_000_000 else 'MISS'}"
    )
    lines.append(
        f"  engine-only via Python >= 2,000,000 decisions/s (sanity) : {fmt_int(best_engine)} -> {'PASS' if best_engine >= 2_000_000 else 'MISS'}"
    )
    text = "\n".join(lines)
    print(text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", default=DEFAULT_SIZES, help="comma-separated batch sizes")
    parser.add_argument("--seconds", type=float, default=0.5, help="measured time per benchmark point")
    parser.add_argument("--json", default=None, help="write all results as JSON to this path")
    parser.add_argument("--md", default=None, help="write the markdown report to this path")
    parser.add_argument("--skip-sample", action="store_true", help="skip the sample_games() benchmark")
    args = parser.parse_args()
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    if not sizes or any(n < 1 for n in sizes):
        parser.error("--sizes must be positive integers")

    info = environment_info()
    batches = {}
    for n in sizes:
        print(f"[bench] batch size {n} ...", file=sys.stderr, flush=True)
        batches[n] = bench_batch(n, args.seconds)
    sample = []
    if not args.skip_sample:
        for policy in ("random", "greedy"):
            print(f"[bench] sample_games policy={policy} ...", file=sys.stderr, flush=True)
            sample.append(bench_sample_games(args.seconds, policy))

    report = print_report(info, batches, sample, args)
    if args.md:
        Path(args.md).write_text(report + "\n", encoding="utf-8")
    if args.json:
        Path(args.json).write_text(
            json.dumps({"environment": info, "batches": batches, "sample_games": sample}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
