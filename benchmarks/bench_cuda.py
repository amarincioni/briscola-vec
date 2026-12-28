#!/usr/bin/env python3
"""CPU (Rust) vs CUDA (TorchBriscola) environment throughput benchmark.

Measures pure env stepping (obs + mask encoding included) with a precomputed
legal action stream so no policy or policy sampling is timed. For the CUDA
path the action tensor lives on the GPU and nothing is copied back to the
host during the timed loop.

Usage::

    .venv311/bin/python benchmarks/bench_cuda.py
    .venv311/bin/python benchmarks/bench_cuda.py --sizes 1024,8192,65536 --seconds 0.5
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from briscola_vec import VecBriscola


def make_action_stream(n: int, steps: int = 80, seed: int = 123) -> np.ndarray:
    """Legal actions for `steps` aligned decisions (2 games, auto-reset on)."""
    vec = VecBriscola(n, seed=seed, reward="win", auto_reset=True)
    step = vec.reset()
    out = np.empty((steps, n), dtype=np.int64)
    for t in range(steps):
        out[t] = vec.greedy_actions()
        step = vec.step(out[t])
    return out


def bench_cpu(n: int, actions: np.ndarray, seconds: float) -> dict:
    vec = VecBriscola(n, seed=123, reward="win", auto_reset=True)
    steps = actions.shape[0]
    reps = 0
    elapsed = 0.0
    wall0 = time.perf_counter()
    while elapsed < seconds:
        vec.reset()
        t1 = time.perf_counter()
        for t in range(steps):
            step = vec.step(actions[t])
        elapsed += time.perf_counter() - t1
        reps += steps
    dt = elapsed
    return {
        "path": "cpu_rust",
        "n": n,
        "steps": reps,
        "seconds": dt,
        "us_per_step": dt / reps * 1e6,
        "decisions_per_sec": reps * n / dt,
    }


def bench_gpu(
    n: int,
    actions_np: np.ndarray,
    seconds: float,
    words: bool = False,
) -> dict:
    import torch

    from briscola_vec.cuda_env import TorchBriscola

    gpu = TorchBriscola(n, seed=123, reward="win", auto_reset=True)
    _ = gpu.reset()
    actions = torch.from_numpy(actions_np).cuda()  # [T, n]
    steps = actions.shape[0]
    torch.cuda.synchronize()
    # warm up
    for t in range(steps):
        _ = gpu.step(actions[t])
    torch.cuda.synchronize()

    reps = 0
    elapsed = 0.0
    wall0 = time.perf_counter()
    while elapsed < seconds:
        gpu.reset()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for t in range(steps):
            step = gpu.step(actions[t])
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - t1
        reps += steps
    dt = elapsed
    return {
        "path": "cuda",
        "n": n,
        "steps": reps,
        "seconds": dt,
        "us_per_step": dt / reps * 1e6,
        "decisions_per_sec": reps * n / dt,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", default="1024,4096,8192,16384,32768,65536")
    p.add_argument("--seconds", type=float, default=0.5)
    p.add_argument("--steps", type=int, default=80)
    args = p.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    max_n = max(sizes)
    print(f"precomputing {args.steps} legal greedy action steps for n={max_n} ...", flush=True)
    actions_full = make_action_stream(max_n, steps=args.steps, seed=123)

    print(f"{'n':>7} | {'cpu us/step':>11} {'cpu Mdec/s':>11} | "
          f"{'gpu us/step':>11} {'gpu Mdec/s':>11} | {'speedup':>7}")
    print("-" * 78)
    for n in sizes:
        a = actions_full[:, :n]
        rc = bench_cpu(n, a, args.seconds)
        rg = bench_gpu(n, a, args.seconds)
        print(
            f"{n:7d} | {rc['us_per_step']:11.1f} {rc['decisions_per_sec']/1e6:11.2f} | "
            f"{rg['us_per_step']:11.1f} {rg['decisions_per_sec']/1e6:11.2f} | "
            f"{rg['decisions_per_sec']/rc['decisions_per_sec']:6.2f}x",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
