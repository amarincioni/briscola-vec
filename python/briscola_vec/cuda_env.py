"""CUDA (torch.tensor) backend for briscola_vec.

``TorchBriscola`` is a device-resident version of :class:`VecBriscola`: all
environment state, SplitMix64 streams, outputs and returned tensors live in
GPU memory. ``step(actions)`` takes a CUDA tensor of card ids and returns a
:class:`TorchStep` of CUDA tensors; there are no host copies or
synchronisations in the fast path, so a training loop can keep the policy,
opponents, rollout buffers and env on the same device and stream.

The extension is compiled on first use with ``torch.utils.cpp_extension``
(requires a CUDA toolkit / nvcc matching the installed PyTorch, and ninja on
PATH or next to the Python interpreter). Set ``BRISCOLA_CUDA_BUILD_DIR`` to
choose a build directory; the source lives in
``python/briscola_vec/_cuda_src/briscola_cuda.cu``.

Semantics match ``VecBriscola`` exactly (same seeds/deals/trajectories, same
observation layout, same reward modes, same auto-reset). Notes:

* ``points`` is ``int16`` because PyTorch 2.2 has no uint16 dtype (values are
  0..120).
* ``step`` returns views into one of two preallocated output buffers; the
  tensors from the previous ``step``/``reset`` remain valid until the *same*
  slot is reused (two calls later). Copy what you need to keep.
* With ``debug=True``, illegal actions are validated on device and raised as
  ``ValueError`` before any state is mutated (at the cost of a host sync).
  With ``debug=False`` the fast path never syncs; illegal slots are left
  unmodified in memory but errors are not reported to Python.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .obs import NUM_CARDS, OBS_DIM, OBS_VERSION
from .vec_env import REWARD_MODES, _as_u64

_REWARD_TO_INT = {
    "win": 0,
    "margin": 1,
    "trick_points": 2,
    "trick_margin": 3,
}

_EXT = None


def _cuda_source() -> Path:
    return Path(__file__).resolve().parent / "_cuda_src" / "briscola_cuda.cu"


def load_extension(verbose: Optional[bool] = None):
    """Compile (if needed) and import the CUDA extension module."""
    global _EXT
    if _EXT is not None:
        return _EXT

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "TorchBriscola requires CUDA, but torch.cuda.is_available() is False"
        )

    # torch.utils.cpp_extension looks up ``ninja`` on PATH; the pip package may
    # be installed in the venv's bin dir which is not always on PATH.
    bin_dir = str(Path(sys.executable).parent)
    if shutil.which("ninja") is None and (
        Path(bin_dir) / "ninja"
    ).exists():  # pragma: no cover - environment dependent
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    if shutil.which("ninja") is None:
        raise RuntimeError(
            "ninja is required to build the CUDA extension: pip install ninja"
        )

    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    build_dir = os.environ.get("BRISCOLA_CUDA_BUILD_DIR") or str(
        Path.home() / ".cache" / "briscola_vec_cuda"
    )
    Path(build_dir).mkdir(parents=True, exist_ok=True)

    from torch.utils.cpp_extension import load

    if verbose is None:
        verbose = os.environ.get("BRISCOLA_CUDA_VERBOSE", "0") == "1"
    _EXT = load(
        name="_briscola_cuda",
        sources=[str(_cuda_source())],
        build_directory=build_dir,
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=bool(verbose),
    )
    return _EXT


@dataclass
class TorchStep:
    """Result of one batched ``step`` / ``reset`` on the CUDA backend.

    All fields are CUDA tensors. Shapes/dtypes mirror :class:`Step` except
    ``points`` is ``int16`` (no uint16 in PyTorch 2.2).
    """

    obs: "torch.Tensor"          # float32 [n, 171]
    mask: "torch.Tensor"         # bool [n, 40]
    next_seat: "torch.Tensor"    # uint8 [n]
    done: "torch.Tensor"         # bool [n]
    rewards: "torch.Tensor"      # float32 [n, 2]
    points: "torch.Tensor"       # int16 [n, 2]
    trick_winner: "torch.Tensor"  # uint8 [n]

    @property
    def seat(self) -> "torch.Tensor":
        """Alias for :attr:`next_seat`."""
        return self.next_seat


class TorchBriscola:
    """Device-resident batched 2-player Briscola environment.

    Parameters mirror :class:`VecBriscola`, plus ``device`` (default
    ``"cuda"``), ``debug`` (validate actions with a host sync and raise
    ``ValueError``; default ``False``) and ``build_dir`` (CUDA extension build
    cache directory).
    """

    def __init__(
        self,
        num_envs: int,
        seed: int = 0,
        reward: str = "win",
        auto_reset: bool = True,
        device: Any = "cuda",
        debug: bool = False,
        build_dir: Optional[str] = None,
    ) -> None:
        import torch

        if isinstance(num_envs, bool) or not isinstance(num_envs, (int, np.integer)):
            raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}")
        num_envs = int(num_envs)
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if reward not in REWARD_MODES:
            raise ValueError(
                f"reward must be one of {', '.join(map(repr, REWARD_MODES))}, got {reward!r}"
            )
        seed = _as_u64(seed, "seed")

        if build_dir is not None:
            os.environ["BRISCOLA_CUDA_BUILD_DIR"] = str(build_dir)
        ext = load_extension()

        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError(f"TorchBriscola requires a CUDA device, got {device!r}")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())

        self._num_envs = num_envs
        self._seed = seed
        self._reward = reward
        self._auto_reset = bool(auto_reset)
        self._device = dev
        self._debug = bool(debug)
        self._c = ext.BriscolaCuda(
            num_envs, seed, _REWARD_TO_INT[reward], bool(auto_reset), bool(debug), str(dev)
        )

    # -- properties -----------------------------------------------------------
    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def obs_dim(self) -> int:
        return OBS_DIM

    @property
    def obs_version(self) -> int:
        return OBS_VERSION

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def reward(self) -> str:
        return self._reward

    @property
    def auto_reset(self) -> bool:
        return self._auto_reset

    @property
    def device(self) -> "torch.device":
        return self._device

    @property
    def debug(self) -> bool:
        return self._debug

    def __repr__(self) -> str:
        return (
            f"TorchBriscola(num_envs={self._num_envs}, seed={self._seed}, "
            f"reward={self._reward!r}, auto_reset={self._auto_reset}, "
            f"device={str(self._device)!r}, debug={self._debug})"
        )

    @staticmethod
    def _wrap(out: Tuple[Any, ...]) -> TorchStep:
        return TorchStep(*out)

    # -- core API -------------------------------------------------------------
    def reset(self, seeds: Optional[Sequence[int]] = None) -> TorchStep:
        import torch

        seed_t = None
        if seeds is not None:
            if isinstance(seeds, (str, bytes)):
                raise ValueError("seeds must be a sequence of integers or None")
            try:
                items = list(seeds)
            except TypeError:
                raise ValueError("seeds must be a sequence of integers or None") from None
            if len(items) != self._num_envs:
                raise ValueError(
                    f"seeds must have length {self._num_envs} (got {len(items)})"
                )
            vals = [_as_u64(s, f"seeds[{i}]") for i, s in enumerate(items)]
            # bit-cast uint64 -> int64 so full [0, 2**64) range survives torch
            seed_t = torch.from_numpy(
                np.array(vals, dtype=np.uint64).view(np.int64).copy()
            )
        return self._wrap(self._c.reset(seed_t))

    def _prepare_actions(self, actions: Any) -> "torch.Tensor":
        import torch

        if not isinstance(actions, torch.Tensor):
            arr = np.asarray(actions)
            if arr.ndim != 1 or arr.shape[0] != self._num_envs:
                raise ValueError(
                    f"actions must have shape ({self._num_envs},), got {arr.shape}"
                )
            if arr.dtype.kind not in "iu":
                raise ValueError(
                    f"actions must be an integer array, got dtype {arr.dtype}"
                )
            actions = torch.as_tensor(arr.astype(np.int64, copy=False))
        if actions.dim() != 1 or actions.shape[0] != self._num_envs:
            raise ValueError(
                f"actions must have shape ({self._num_envs},), got {tuple(actions.shape)}"
            )
        if actions.dtype not in (
            torch.int64,
            torch.int32,
            torch.int16,
            torch.int8,
            torch.uint8,
        ):
            raise ValueError(
                f"actions must be an integer array, got dtype {actions.dtype}"
            )
        if actions.dtype != torch.int64:
            actions = actions.to(torch.int64)
        if actions.device != self._device:
            actions = actions.to(self._device)
        if not actions.is_contiguous():
            actions = actions.contiguous()
        return actions

    def step(self, actions: Any) -> TorchStep:
        """Advance every slot by one decision; returns device tensors."""
        return self._wrap(self._c.step(self._prepare_actions(actions)))

    def observe(self) -> Tuple[Any, Any, Any]:
        return self._c.observe()

    def greedy_actions(self) -> Any:
        """CUDA int64 [n] greedy card id for every slot (255 if no seat acts)."""
        return self._c.greedy_actions()

    def privileged(self) -> Dict[str, Any]:
        """Privileged view as CUDA tensors (same keys/semantics as CPU)."""
        opp_hand, stock_order, stock_len, next_seat = self._c.privileged()
        return {
            "opp_hand": opp_hand,
            "stock_order": stock_order,
            "stock_len": stock_len,
            "next_seat": next_seat,
        }

    def full_state(self) -> Dict[str, np.ndarray]:
        """Full internal state as NumPy arrays (host sync; debug / parity)."""
        raw = self._c.full_state()
        out: Dict[str, np.ndarray] = {}
        for k, v in raw.items():
            arr = v.numpy()
            if k == "points":
                arr = arr.astype(np.uint16)
            elif k in ("seen_mask", "stock_mask", "game_counter", "rng_state"):
                arr = arr.view(np.uint64)
            out[k] = arr
        return out
