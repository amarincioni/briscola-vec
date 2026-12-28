"""Observation encoding, agents and checkpoint loading for the Briscola arena.

The arena reuses the exact 171-float policy observation from ``briscola_vec``
(docs/obs.md). ``encode_obs`` is pure NumPy and is tested against the Rust
engine; checkpoints saved by ``scripts/train_ppo.py`` (old MLP or new
residual/privileged-critic/suit-canonicalized runs) can be loaded with
``load_checkpoint_agent``.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Make the repo importable even without the editable-install .pth.
for _p in (ROOT / "python", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from briscola_vec import GreedyPolicy, RandomPolicy, greedy_from_obs  # noqa: E402
from briscola_vec.cards import Card  # noqa: E402
from briscola_vec.obs import NUM_CARDS, OBS_DIM  # noqa: E402

_TRAIN_MODULE = None


def _train_module():
    """Lazily import scripts/train_ppo.py to share its model architecture code."""
    global _TRAIN_MODULE
    if _TRAIN_MODULE is None:
        path = ROOT / "scripts" / "train_ppo.py"
        spec = importlib.util.spec_from_file_location("_briscola_train_ppo", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _TRAIN_MODULE = mod
    return _TRAIN_MODULE


# --------------------------------------------------------------------------- #
# Observation / state helpers
# --------------------------------------------------------------------------- #
def encode_obs(position: Any, seat: int) -> np.ndarray:
    """Encode a ``briscola_vec.Position`` into the exact 171-float obsevation
    from ``seat``'s perspective (matches docs/obs.md / VecBriscola.observe)."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    # 0..39 own hand one-hot
    for c in position.hands[seat]:
        obs[c.id] = 1.0
    # 40..79 table card one-hot (zeros when leading)
    if position.table_card is not None:
        obs[40 + position.table_card.id] = 1.0
    # 80..119 publicly seen cards
    for c in position.seen:
        obs[80 + c.id] = 1.0
    # 120..123 briscola suit one-hot
    obs[120 + position.briscola.suit_index] = 1.0
    # 124..163 exposed briscola card while still in stock; zeros after drawn
    if position.stock_count > 0:
        obs[124 + position.briscola.id] = 1.0
    # 164..170 scalar features, computed in float32 exactly like the engine
    f32 = np.float32
    obs[164] = f32(position.points[seat]) / f32(120.0)
    obs[165] = f32(position.points[1 - seat]) / f32(120.0)
    obs[166] = f32(position.stock_count) / f32(34.0)
    obs[167] = f32(position.trick_number) / f32(20.0)
    obs[168] = f32(1.0) if position.table_card is None else f32(0.0)
    obs[169] = f32(len(position.hands[seat])) / f32(3.0)
    obs[170] = f32(len(position.hands[1 - seat])) / f32(3.0)
    return obs


def legal_mask(position: Any) -> np.ndarray:
    """bool[40] legal-card mask for the side to move (all False when done)."""
    mask = np.zeros(NUM_CARDS, dtype=bool)
    if position.to_act is None or position.done:
        return mask
    for c in position.legal_moves:
        mask[c.id] = True
    return mask


def card_dict(card: Card) -> dict[str, Any]:
    return {
        "id": int(card.id),
        "name": card.name,
        "rank": card.rank,
        "suit": card.suit,
        "suit_index": int(card.suit_index),
        "strength": int(card.strength),
        "points": int(card.points),
    }


def card_dict_or_none(card: Card | None) -> dict[str, Any] | None:
    return None if card is None else card_dict(card)


# --------------------------------------------------------------------------- #
# Agents
# --------------------------------------------------------------------------- #
class GreedyAgent:
    """Built-in vectorized greedy baseline from briscola_vec."""

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        return int(greedy_from_obs(obs, mask))


class RandomAgent:
    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        legal = np.flatnonzero(mask)
        if legal.size == 0:
            raise ValueError("no legal actions")
        return int(self.rng.choice(legal))


class ModelAgent:
    """Inference wrapper around a trained MaskedActorCritic checkpoint."""

    def __init__(self, net, canonicalize: bool, device: str = "cpu",
                 sampling: bool = False, temperature: float = 1.0):
        self.net = net
        self.canonicalize = canonicalize
        self.device = device
        self.sampling = sampling
        self.temperature = float(temperature)
        self.train_mod = _train_module()
        self.lock = __import__("threading").Lock()

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        with self.lock:
            return self._act_unlocked(obs, mask)

    def _act_unlocked(self, obs: np.ndarray, mask: np.ndarray) -> int:
        import torch

        if self.canonicalize:
            obs_c, mask_c, order = self.train_mod.canonicalize_obs_mask(
                obs[None, :], mask[None, :]
            )
        else:
            obs_c, mask_c, order = obs[None, :], mask[None, :], None
        obs_t = torch.from_numpy(np.ascontiguousarray(obs_c, dtype=np.float32)).to(self.device)
        mask_t = torch.from_numpy(np.ascontiguousarray(mask_c, dtype=bool)).to(self.device)
        with torch.no_grad():
            logits = self.net.actor_logits(obs_t)
            masked = self.net.masked_logits(logits, mask_t)
            if self.sampling:
                probs = torch.softmax(masked / max(self.temperature, 1e-6), dim=-1)
                act_c = torch.multinomial(probs, 1).cpu().numpy().astype(np.int64)
            else:
                act_c = masked.argmax(dim=-1).cpu().numpy().astype(np.int64)
        if self.canonicalize:
            act = self.train_mod.canonical_to_original(act_c, order)[0]
            return int(act)
        return int(act_c[0])


def load_checkpoint_agent(path: str | Path, device: str = "cpu") -> ModelAgent:
    """Load a checkpoint produced by scripts/train_ppo.py (any architecture)."""
    import torch

    path = Path(path)
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt.get("config") or {}
    mod = _train_module()

    hidden = tuple(cfg.get("hidden") or ckpt.get("hidden") or (256, 256))
    arch = str(cfg.get("arch", ckpt.get("arch", "mlp")))
    width = int(cfg.get("width", ckpt.get("width", 512)))
    res_blocks = int(cfg.get("res_blocks", ckpt.get("res_blocks", 3)))
    activation = str(cfg.get("activation", ckpt.get("activation", "tanh")))
    layernorm = bool(cfg.get("layernorm", ckpt.get("layernorm", False)))
    critic_privileged = bool(cfg.get("critic_privileged", False))
    critic_hidden = tuple(cfg.get("critic_hidden") or (256, 256))
    critic_width = int(cfg.get("critic_width", 0))
    critic_blocks = int(cfg.get("critic_blocks", 0))
    canonicalize = bool(cfg.get("canonicalize_suits", False))

    net = mod.MaskedActorCritic(
        OBS_DIM,
        NUM_CARDS,
        hidden=hidden,
        layernorm=layernorm,
        arch=arch,
        width=width,
        res_blocks=res_blocks,
        activation=activation,
        critic_privileged=critic_privileged,
        critic_priv_dim=mod.PRIV_DIM,
        critic_hidden=critic_hidden,
        critic_width=critic_width,
        critic_blocks=critic_blocks,
    )
    net.load_state_dict(ckpt["model"])
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return ModelAgent(net, canonicalize=canonicalize, device=device)


def read_checkpoint_meta(path: str | Path) -> dict[str, Any]:
    """Lightweight metadata for model listing (loads the checkpoint once)."""
    import torch

    ckpt = torch.load(Path(path), map_location="cpu")
    cfg = ckpt.get("config") or {}
    meta = {
        "iteration": ckpt.get("iteration"),
        "reward": cfg.get("reward"),
        "arch": cfg.get("arch", ckpt.get("arch", "mlp")),
        "width": cfg.get("width", ckpt.get("width")),
        "res_blocks": cfg.get("res_blocks", ckpt.get("res_blocks")),
        "hidden": cfg.get("hidden") or ckpt.get("hidden"),
        "critic_privileged": bool(cfg.get("critic_privileged", False)),
        "canonicalize_suits": bool(cfg.get("canonicalize_suits", False)),
    }
    return meta


def discover_checkpoints(models_dir: str | Path) -> list[dict[str, Any]]:
    """Find runs/<name>/checkpoints/latest.pt under models_dir."""
    models_dir = Path(models_dir)
    out: list[dict[str, Any]] = []
    if not models_dir.exists():
        return out
    for latest in sorted(models_dir.glob("*/checkpoints/latest.pt")):
        name = latest.parent.parent.name
        try:
            st = latest.stat()
            meta = read_checkpoint_meta(latest)
        except Exception:
            continue
        out.append(
            {
                "name": name,
                "type": "checkpoint",
                "path": str(latest),
                "mtime": st.st_mtime,
                "size_bytes": st.st_size,
                "iteration": meta.get("iteration"),
                "reward": meta.get("reward"),
                "arch": meta.get("arch"),
                "critic_privileged": meta.get("critic_privileged"),
                "canonicalize_suits": meta.get("canonicalize_suits"),
            }
        )
    # Newest checkpoints first (most recently trained default)
    out.sort(key=lambda m: m["mtime"], reverse=True)
    return out
