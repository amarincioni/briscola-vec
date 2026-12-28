# CUDA environment benchmark (`benchmarks/bench_cuda.py`)

Command:

```bash
.venv311/bin/python benchmarks/bench_cuda.py \
    --sizes 1024,4096,8192,16384,32768,65536 --seconds 1.0 --steps 80
```

Measured on: 11th Gen Intel Core i7-11800H (WSL2), NVIDIA GeForce RTX 3050 Ti
Laptop (4 GB, sm_86), torch 2.2.2+cu121, nvcc 12.4, briscola-vec 1.0.0.
A separate training run was active on the same machine during this
measurement, so both CPU and GPU numbers are contended (CPU here is slower
than the idle-machine numbers in `bench_api.md`; treat the speedup column as
the useful quantity).

Pure environment stepping only: full `obs [n,171]` + `mask [n,40]` + info
outputs, precomputed legal greedy actions, no policy inference. GPU actions
and outputs stay on the device (no PCIe traffic or host sync inside the timed
loop).

| n | CPU µs/step | CPU M decisions/s | GPU µs/step | GPU M decisions/s | GPU speedup |
|---:|---:|---:|---:|---:|---:|
| 1024 | 154.9 | 6.61 | 67.9 | 15.07 | 2.28x |
| 4096 | 578.0 | 7.09 | 178.6 | 22.94 | 3.24x |
| 8192 | 1380.6 | 5.93 | 226.8 | 36.12 | 6.09x |
| 16384 | 3139.6 | 5.22 | 613.0 | 26.73 | 5.12x |
| 32768 | 6798.5 | 4.82 | 926.9 | 35.35 | 7.33x |
| 65536 | 31966.4 | 2.05 | 1934.9 | 33.87 | 16.52x |

The CUDA path plateaus around ~35 M decisions/s on this 4 GB laptop GPU
(memory-bound on writing the 684-byte observation per decision plus
step/encode kernel launch overhead), ~6x the single-thread CPU Rust engine at
mid/large batches and >15x at 65536 envs.

## Fully-GPU PPO training (`--env-device cuda`)

Measured with `scripts/train_ppo.py --tracker none --eval-every 0
--save-every 0 --tf32` on the same machine (also contended by the separate
training run). `roll`/`upd` are the rollout and PPO-update seconds per
iteration (`perf` prints them on the progress line). Each iteration is 2
games × 40 decisions × `num_envs` decisions.

Default 2×256 MLP, minibatch 16384, epochs 2:

| env | n | roll s/iter | upd s/iter | total decisions/s |
|---|---:|---:|---:|---:|
| CPU Rust | 1024 | 0.250 | 0.182 | 0.19 M |
| CUDA | 1024 | 0.101 | 0.116 | 0.35 M |
| CUDA | 8192 | 0.169 | 0.986 | 0.57 M |

Full league config (residual trunk width 256 / 2 blocks, privileged critic,
suit canonicalization, 70/20/7/3 self-play/snapshot/greedy/random, snapshot
every iter, minibatch 16384, epochs 2):

| env | n | roll s/iter | upd s/iter | total decisions/s |
|---|---:|---:|---:|---:|
| CPU Rust | 1024 | 0.676 | 0.541 | 0.06 M |
| CUDA | 1024 | 0.644 | 0.404 | 0.07 M |
| CUDA | 4096 | 0.717 | 1.566 | 0.14 M |

Interpretation: the GPU environment removes host round-trips and scales to
8k–16k envs on the 4 GB GPU, but with these tiny MLPs eager PyTorch op
dispatch (many small kernels per step, amplified on WSL2 and under GPU
contention) dominates rollout time; PPO update time dominates at larger
batches and is fixed by larger `--minibatch` / fewer `--epochs`. Further
speedups would require CUDA-graph capture of the rollout or fusing the
policy/canonicalization/privileged ops into the extension kernels.
