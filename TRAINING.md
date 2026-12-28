# Training (self-play PPO)

`scripts/train_ppo.py` trains a masked actor-critic with self-play/league PPO.
Both seats share one network; observations are always from the acting seat's
perspective. The environment can run on the CPU Rust engine (default) or on
the GPU CUDA backend (`--env-device cuda`, see
[Fully-GPU training](#fully-gpu-training-env-device-cuda)).

## Quick start

Environment note (this WSL machine): use `.venv311/bin/python`, a Python 3.11
venv with `--system-site-packages` over miniconda (working `torch 2.2.2+cu121`
on the RTX 3050 Ti) plus `trackio` and `numpy==1.26.4`. The `.venv` Python 3.12
environment's `torch 2.16.0+cu132` segfaults during CUDA init on this driver;
`.venv311` also has a `sitecustomize.py` blocking `ml_dtypes` so torch 2.2
skips the incompatible miniconda ONNX stack.

```bash
# from the repo root
TRACKIO_DIR=$PWD/runs/trackio .venv311/bin/python scripts/train_ppo.py \
    --run-name ppo-win --reward win --seed 1 --num-envs 1024

# other reward variants / architectures / seeds
TRACKIO_DIR=$PWD/runs/trackio .venv311/bin/python scripts/train_ppo.py --run-name ppo-margin --reward margin --seed 2 --lr 2e-4
TRACKIO_DIR=$PWD/runs/trackio .venv311/bin/python scripts/train_ppo.py --run-name ppo-tricktmargin --reward trick_margin --seed 3 --hidden 512 256
TRACKIO_DIR=$PWD/runs/trackio .venv311/bin/python scripts/train_ppo.py --run-name ppo-resume --seed 4 --resume runs/<run>/checkpoints/latest.pt
```

Defaults: 1024 parallel games, 2 games per env per iteration (81,920
decisions/iter), 4 PPO epochs, minibatch 4096, Adam lr 3e-4, entropy 0.01,
gamma 1.0, 5000 iterations (use `--num-iters 0` to run forever).

Checkpoints go to `runs/<run-name>/checkpoints/latest.pt` plus periodic
`it_XXXXXX.pt` (3 most recent kept).

## Fully-GPU training (`--env-device cuda`)

Add `--env-device cuda` to keep the environment, policies, opponents, rollout
buffers, returns/GAE and PPO minibatches on the GPU. No per-step host copies
or syncs happen: `TorchBriscola` returns CUDA tensors, actions are sampled on
device (Gumbel-max masked sampling instead of the slower
`Categorical.sample`/`multinomial`), snapshot/league/greedy/random opponents
act on device, rollout buffers are device tensors, and PPO loss statistics are
accumulated on device and copied to the host once per iteration. Supported
options are the same as the CPU path (`--arch residual`, `--layernorm`,
`--critic-privileged`, `--canonicalize-suits`, league
`--selfplay-frac/--snapshot-frac/--greedy-frac/--random-frac`, eval, resume,
Trackio). The only host copies are terminal points per 40-decision game block
(for the rollout league stats) and eval/checkpoint/logging results.

Requirements: the `.venv311` setup above plus `ninja` (already installed in
`.venv311`). The CUDA env extension is JIT-compiled on first run (~1 minute)
into `~/.cache/briscola_vec_cuda`; set `BRISCOLA_CUDA_BUILD_DIR` to relocate
it, `BRISCOLA_CUDA_VERBOSE=1` to see the build log. If torch cannot see the
GPU or `nvcc` is missing, `--env-device cuda` fails at startup.

```bash
# simple self-play, GPU env
TRACKIO_DIR=$PWD/runs/trackio .venv311/bin/python scripts/train_ppo.py \
    --run-name ppo-win-gpu --reward win --seed 1 \
    --device cuda --env-device cuda --num-envs 8192 --minibatch 16384 --epochs 2

# full league + privileged critic + suit canonicalization, all on GPU
TRACKIO_DIR=$PWD/runs/trackio .venv311/bin/python scripts/train_ppo.py \
    --run-name ppo-league-gpu --reward margin --seed 1 \
    --device cuda --env-device cuda --num-envs 4096 \
    --arch residual --width 512 --res-blocks 3 --layernorm \
    --critic-privileged --canonicalize-suits \
    --selfplay-frac 0.70 --snapshot-frac 0.20 --greedy-frac 0.07 --random-frac 0.03 \
    --snapshot-every 50 --pool-size 6 --epochs 2 --minibatch 16384 --tf32
```

GPU memory budget on the 4 GB RTX 3050 Ti (per PPO iteration, 2 games/env):
plain rollout buffers cost `n × 80 × (171×4 + 40 + …) ≈ 55 KB/env`
(`8192 envs ≈ 0.45 GB`); with `--critic-privileged` add ~43 KB/env
(`8192 envs ≈ 0.35 GB` more). `4096–8192 envs` with `--games-per-iter 2` fits;
use `--games-per-iter 1` or fewer envs if you also keep large networks or hit
OOM. `--num-envs` has no upper bound in the kernel itself; scale until VRAM.

`--env-device cuda` also changes the Python progress line to include
`roll=<seconds>` and `upd=<seconds>` per iteration. Measured on this WSL2
laptop (RTX 3050 Ti 4 GB + i7-11800H, a separate training run was active on
the machine so numbers are contended; see
[`benchmarks/results/bench_cuda.md`](benchmarks/results/bench_cuda.md)):

- Default 2×256 MLP, minibatch 16384, epochs 2, 2 games/env:
  CPU env at 1024 envs: `roll 0.250 s`, `upd 0.182 s` (0.19M decisions/s);
  GPU env at 1024 envs: `roll 0.101 s`, `upd 0.116 s` (0.35M decisions/s);
  GPU env at 8192 envs: `roll 0.169 s`, `upd 0.986 s` (0.57M decisions/s).
- Full league config (residual width 256/2 blocks, privileged critic,
  canonicalize, 70/20/7/3, minibatch 16384, epochs 2):
  CPU env at 1024: `roll 0.676 s`, `upd 0.541 s`;
  GPU env at 1024: `roll 0.644 s`, `upd 0.404 s`;
  GPU env at 4096: `roll 0.717 s`, `upd 1.566 s` (0.14M decisions/s).
- Pure env stepping (`TorchBriscola` vs `VecBriscola`, no policy): GPU is
  2.3x–16.5x faster (15–36M decisions/s on the 3050 Ti, see README).

With tiny MLPs, eager PyTorch op dispatch (many small kernels per step,
amplified on WSL2 and GPU contention) dominates rollout time; PPO update time
grows with transition count / minibatch count, so use a larger `--minibatch`
(16384–32768) and fewer epochs before raising `--num-envs`. Further speedups
need CUDA-graph capture of the 40-step rollout or fusing
canonicalization/privileged/MLP ops into the extension kernel.

## Tracking (Trackio)

Training logs to [Trackio](https://github.com/gradio-app/trackio), a
local-first, W&B-style experiment tracker. Runs are stored under
`runs/<run-name>/trackio/` unless `TRACKIO_DIR` is set.

```bash
# dashboard (all runs in the project)
trackio show --project briscola-vec --host 0.0.0.0 --port 7860

# remote / tailnet access (Tailscale Serve on the Windows host):
#   tailscale serve --bg --https=8443 http://<wsl-ip>:7860
```

Logged metrics:

- `train/policy_loss`, `train/value_loss`, `train/entropy`, `train/approx_kl`,
  `train/clipfrac`, `train/grad_norm`, `train/explained_variance`, `train/lr`
- `selfplay/win_rate_seat0`, `selfplay/tie_rate`,
  `selfplay/mean_abs_margin`, `selfplay/mean_points_seat0`
- `eval/win_vs_random`, `eval/win_vs_greedy`, `eval/mean_margin_vs_greedy`,
  `eval/tie_vs_*` (deterministic argmax policy, seat 0, every 50 iterations)
- `perf/decisions_per_sec`, `perf/iter_seconds`, `perf/total_decisions`

## Remote training PC -> same dashboard

The dashboard runs on the msi WSL2 host and is published on the tailnet at
`https://msi.anchovy-pumpkinseed.ts.net:8443/`. Other machines join the same
project by logging to the self-hosted Trackio server instead of a local SQLite
file:

```bash
# on the remote PC (values are in runs/remote_client.env on the msi host)
export TRACKIO_SERVER_URL=https://msi.anchovy-pumpkinseed.ts.net:8443
export TRACKIO_WRITE_TOKEN=<token from runs/trackio_write_token on msi>
```

`scripts/train_ppo.py` picks these up automatically (Trackio checks
`TRACKIO_SERVER_URL` / `TRACKIO_WRITE_TOKEN`). Give remote runs unique
`--run-name`s (e.g. `desktop-ppo-win-s5`); every metric, eval and system
metric appears live in the same `briscola-vec` Trackio project. Checkpoints
stay local to the remote machine. No shared filesystem is needed.

Recommended remote setup (desktop `maranc-pc`, Windows + NVIDIA):

1. On the desktop, install WSL2 Ubuntu (`wsl --install -d Ubuntu`) so the
   Linux abi3 wheel and CUDA passthrough work; verify `nvidia-smi` inside WSL.
2. Copy `runs/desktop_bundle/` from msi (wheel + `train_ppo.py`), then:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install numpy==1.26.4
   pip install torch==2.6.0            # or a CUDA wheel matching the GPU/driver
   pip install briscola_vec-1.0.0-*.whl trackio
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
3. Run with the remote env exports above:
   ```bash
   python train_ppo.py --run-name desktop-ppo-win-s5 --reward win --seed 5 \
       --num-envs 2048 --games-per-iter 2 --hidden 512 256 --num-iters 1200
   ```
4. To let msi SSH into the desktop, enable/allow OpenSSH Server on Windows
   (it is already listening on port 22 at `100.118.249.65`) and add msi's
   public key (`C:\Users\maran\.ssh\id_ed25519.pub`) to the desktop user's
   `authorized_keys` (or `C:\ProgramData\ssh\administrators_authorized_keys`
   for an Administrator account).

## Notes

- Episodes are 40 decisions; reward modes `win`, `margin`, `trick_points` and
  `trick_margin` are all supported via Monte-Carlo returns-to-go.
- `--eval-every`, `--eval-games`, `--save-every`, `--log-every` control
  overhead. Set `--tracker none` to disable tracking.
- On the CPU env path the rollout is ~0.4 s/iter and the PPO minibatch update
  ~1.6 s/iter (tiny MLP on 4 GB RTX 3050 Ti) at defaults; larger
  `--minibatch` (8192-16384) / fewer epochs speeds this up. The GPU env path
  (`--env-device cuda`) removes host round-trips and scales to thousands of
  envs, but with tiny MLPs eager torch dispatch and the PPO update still
  dominate — see the measured numbers above.
