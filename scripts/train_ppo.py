#!/usr/bin/env python3
"""Self-play PPO for briscola_vec, with optional league play and privileged critic.

The default configuration is the classic shared masked actor-critic trained by
self-play PPO. Optional "option 1" features (all opt-in, so old checkpoints and
commands keep working):

* ``--arch residual --width 512 --res-blocks 3 --layernorm``: residual MLP.
* ``--canonicalize-suits``: rotate the trump suit to index 0 and canonically
  sort the three non-trump suits per observation (symmetry reduction).
* ``--critic-privileged``: the actor only sees the 171-float public/own-hand
  observation; the critic additionally sees the opponent hand, full stock
  order (as per-card draw positions) and stock length.
* ``--selfplay-frac / --snapshot-frac / --greedy-frac / --random-frac``:
  league mixture. Self-play envs train both seats with the current policy;
  other envs train one learner seat against a frozen snapshot / greedy / random
  opponent. Frozen snapshots are added every ``--snapshot-every`` iterations
  and a pool of the most recent ``--pool-size`` is kept.
* ``--ent-coef-final``: optional linear entropy-coefficient annealing.

Training logs rich league diagnostics to Trackio under ``league/`` and
``eval/`` prefixes, including per-opponent win rates from the rollout, the
snapshot pool composition/age, PPO transition fraction, and a pool table.

Returns are Monte-Carlo returns-to-go over the 40-decision episode (games are
aligned because every game has exactly 40 decisions and auto-reset is on).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from briscola_vec import GreedyPolicy, RandomPolicy, VecBriscola
from briscola_vec.obs import NUM_CARDS, OBS_DIM

PRIV_DIM = OBS_DIM + 40 + 40 + 1  # actor obs + opp hand + stock positions + stock len


# --------------------------------------------------------------------------- #
# Suit canonicalization (trump -> suit 0, sorted non-trump suits)
# --------------------------------------------------------------------------- #
def canonicalize_obs_mask(obs: np.ndarray, mask: np.ndarray):
    """Return canonical (obs, mask, order).

    ``order[i, s]`` is the original suit index placed at canonical suit slot
    ``s`` for environment row ``i``. Canonical card ``s * 10 + r`` maps to
    original card ``order[i, s] * 10 + r``. The ordering uses only public
    information in ``obs`` (own hand, table, seen cards, exposed briscola,
    trump suit), so it does not leak hidden cards.
    """
    obs = np.asarray(obs, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    N = obs.shape[0]
    trump = obs[:, 120:124].argmax(axis=1).astype(np.uint64)
    weights = (np.uint64(1) << np.arange(10, dtype=np.uint64))[None, None, :]
    own = obs[:, 0:40].reshape(N, 4, 10)
    table = obs[:, 40:80].reshape(N, 4, 10)
    seen = obs[:, 80:120].reshape(N, 4, 10)
    exposed = obs[:, 124:164].reshape(N, 4, 10)

    def bits(block):
        return np.sum((block > 0.5).astype(np.uint64) * weights, axis=2, dtype=np.uint64)

    sig = (
        bits(own)
        | (bits(table) << np.uint64(10))
        | (bits(seen) << np.uint64(20))
        | (bits(exposed) << np.uint64(30))
    )
    suit_idx = np.broadcast_to(np.arange(4, dtype=np.uint64), (N, 4))
    is_not_trump = (
        np.arange(4, dtype=np.uint64)[None, :] != trump[:, None]
    ).astype(np.uint64)
    # lexsort: last key is primary. is_not_trump -> trump first; then sig;
    # then original suit index as deterministic tie-break.
    order = np.lexsort((suit_idx, sig, is_not_trump), axis=1).astype(np.int8)

    obs_c = obs.copy()
    rows = np.arange(N)[:, None]
    for a, b in ((0, 40), (40, 80), (80, 120), (124, 164)):
        blk = obs[:, a:b].reshape(N, 4, 10)
        obs_c[:, a:b] = blk[rows, order].reshape(N, 40)
    obs_c[:, 120:124] = 0.0
    obs_c[:, 120] = 1.0
    mask_c = mask.reshape(N, 4, 10)[rows, order].reshape(N, 40)
    return obs_c, mask_c, order


def canonical_to_original(action_c: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Map canonical card ids [N] back to original card ids using order [N,4]."""
    a = np.asarray(action_c, dtype=np.int64)
    rows = np.arange(a.shape[0])
    return order[rows, a // 10].astype(np.int64) * 10 + (a % 10)


def build_priv_features(
    priv: dict,
    obs_c: np.ndarray,
    order: np.ndarray | None,
    canonicalize: bool,
) -> np.ndarray:
    """Build privileged critic features aligned with (canonical) obs_c."""
    N = obs_c.shape[0]
    opp = np.asarray(priv["opp_hand"], dtype=np.float32)  # [N,40]
    stock_order = np.asarray(priv["stock_order"], dtype=np.int64)  # [N,34]
    stock_len = np.asarray(priv["stock_len"], dtype=np.int64)  # [N]
    stock_feat = np.zeros((N, NUM_CARDS), dtype=np.float32)
    positions = np.arange(stock_order.shape[1])[None, :]
    valid = positions < stock_len[:, None]
    env_idx, pos_idx = np.nonzero(valid)
    if env_idx.size:
        cards = stock_order[env_idx, pos_idx]
        # Next drawn card is 1/34; briscola (last drawn) is 34/34 = 1.
        stock_feat[env_idx, cards] = (pos_idx.astype(np.float32) + 1.0) / float(
            stock_order.shape[1]
        )
    if canonicalize and order is not None:
        rows = np.arange(N)[:, None]
        opp = opp.reshape(N, 4, 10)[rows, order].reshape(N, 40)
        stock_feat = stock_feat.reshape(N, 4, 10)[rows, order].reshape(N, 40)
    stock_frac = (stock_len.astype(np.float32) / float(stock_order.shape[1]))[:, None]
    return np.concatenate([obs_c.astype(np.float32), opp, stock_feat, stock_frac], axis=1)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def _orthogonal_init(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)


def _get_activation(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    return nn.Tanh()


def _build_mlp_trunk(in_dim: int, hidden: tuple[int, ...], layernorm: bool,
                     activation: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layernorm:
            layers.append(nn.LayerNorm(h))
        layers.append(_get_activation(activation))
        d = h
    return nn.Sequential(*layers)


class ResidualBlock(nn.Module):
    def __init__(self, width: int, layernorm: bool, activation: str):
        super().__init__()
        self.norm = nn.LayerNorm(width) if layernorm else nn.Identity()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.act = _get_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.norm(x)))
        return x + self.fc2(h)


class ResidualTrunk(nn.Module):
    def __init__(self, in_dim: int, width: int, blocks: int, layernorm: bool,
                 activation: str):
        super().__init__()
        self.inp = nn.Linear(in_dim, width)
        self.inp_norm = nn.LayerNorm(width) if layernorm else nn.Identity()
        self.act = _get_activation(activation)
        self.blocks = nn.ModuleList(
            [ResidualBlock(width, layernorm, activation) for _ in range(blocks)]
        )
        self.out_norm = nn.LayerNorm(width) if layernorm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.inp_norm(self.inp(x)))
        for blk in self.blocks:
            x = blk(x)
        return self.act(self.out_norm(x))


class MaskedActorCritic(nn.Module):
    """Masked actor-critic supporting MLP / residual trunks and a privileged critic."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        n_actions: int = NUM_CARDS,
        hidden: tuple[int, ...] = (256, 256),
        layernorm: bool = False,
        arch: str = "mlp",
        width: int = 512,
        res_blocks: int = 3,
        activation: str = "tanh",
        critic_privileged: bool = False,
        critic_priv_dim: int = PRIV_DIM,
        critic_hidden: tuple[int, ...] = (256, 256),
        critic_width: int = 0,
        critic_blocks: int = 0,
    ):
        super().__init__()
        self.arch = arch
        self.critic_privileged = critic_privileged
        if arch == "residual":
            self.trunk = ResidualTrunk(obs_dim, width, res_blocks, layernorm, activation)
            actor_out = width
        else:
            self.trunk = _build_mlp_trunk(obs_dim, hidden, layernorm, activation)
            actor_out = hidden[-1]

        self.critic_trunk: nn.Module | None = None
        if critic_privileged:
            if arch == "residual":
                cw = critic_width if critic_width > 0 else width
                cb = critic_blocks if critic_blocks > 0 else res_blocks
                self.critic_trunk = ResidualTrunk(
                    critic_priv_dim, cw, cb, layernorm, activation
                )
                critic_out = cw
            else:
                ch = tuple(critic_hidden) if critic_hidden else hidden
                self.critic_trunk = _build_mlp_trunk(
                    critic_priv_dim, ch, layernorm, activation
                )
                critic_out = ch[-1]
        else:
            critic_out = actor_out

        self.actor = nn.Linear(actor_out, n_actions)
        self.critic = nn.Linear(critic_out, 1)

        for m in self.trunk.modules():
            if isinstance(m, nn.Linear):
                _orthogonal_init(m, math.sqrt(2.0))
        if self.critic_trunk is not None:
            for m in self.critic_trunk.modules():
                if isinstance(m, nn.Linear):
                    _orthogonal_init(m, math.sqrt(2.0))
        _orthogonal_init(self.actor, 0.01)
        _orthogonal_init(self.critic, 1.0)

    def actor_logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.trunk(obs))

    def forward(
        self, obs: torch.Tensor, priv: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        logits = self.actor(h)
        if self.critic_trunk is not None:
            if priv is None:
                raise ValueError("privileged critic requires priv features")
            value = self.critic(self.critic_trunk(priv)).squeeze(-1)
        else:
            value = self.critic(h).squeeze(-1)
        return logits, value

    @staticmethod
    def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return logits.masked_fill(~mask, -1e9)

    def dist_and_value(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        priv: torch.Tensor | None = None,
    ):
        logits, value = self.forward(obs, priv)
        dist = torch.distributions.Categorical(logits=self.masked_logits(logits, mask))
        return dist, value


# --------------------------------------------------------------------------- #
# Rollout / evaluation helpers
# --------------------------------------------------------------------------- #
def compute_returns(rewards: np.ndarray, gamma: float, episode_len: int = 40) -> np.ndarray:
    """rewards [T, N, 2] -> returns-to-go [T, N, 2] (zero after each episode end)."""
    T, N, _ = rewards.shape
    ret = np.empty_like(rewards)
    for start in range(0, T, episode_len):
        end = start + episode_len
        running = np.zeros((N, 2), dtype=np.float32)
        for t in range(end - 1, start - 1, -1):
            running = rewards[t] + gamma * running
            ret[t] = running
    return ret


@torch.no_grad()
def _actor_actions(
    net: MaskedActorCritic,
    obs: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
    canonicalize: bool,
) -> np.ndarray:
    """Deterministic argmax actions in the ORIGINAL card-id space."""
    if canonicalize:
        obs_c, mask_c, order = canonicalize_obs_mask(obs, mask)
    else:
        obs_c, mask_c, order = obs, mask, None
    obs_t = torch.from_numpy(np.ascontiguousarray(obs_c)).to(device)
    mask_t = torch.from_numpy(np.ascontiguousarray(mask_c)).to(device)
    logits = net.actor_logits(obs_t)
    act_c = MaskedActorCritic.masked_logits(logits, mask_t).argmax(dim=-1).cpu().numpy()
    act_c = act_c.astype(np.int64)
    if canonicalize:
        return canonical_to_original(act_c, order)
    return act_c


@torch.no_grad()
def evaluate_against(
    net: MaskedActorCritic,
    opponent: str,
    n_games: int,
    seed: int,
    device: torch.device,
    canonicalize: bool = False,
) -> dict[str, float]:
    """Deterministic argmax net (seat 0) vs greedy/random opponent (seat 1)."""
    vec = VecBriscola(num_envs=n_games, seed=seed, reward="win", auto_reset=True)
    step = vec.reset()
    opp = GreedyPolicy() if opponent == "greedy" else RandomPolicy(seed=seed + 17)
    was_training = net.training
    net.eval()
    for _ in range(40):
        our = _actor_actions(net, step.obs, step.mask, device, canonicalize)
        theirs = opp(step.obs, step.mask, step.next_seat)
        actions = np.where(step.next_seat == 0, our, theirs).astype(np.int64)
        step = vec.step(actions)
    if was_training:
        net.train()
    rewards = step.rewards[:, 0]
    points = step.points.astype(np.float64)
    return {
        "win": float((rewards > 0).mean()),
        "loss": float((rewards < 0).mean()),
        "tie": float((rewards == 0).mean()),
        "mean_margin": float(((points[:, 0] - points[:, 1]) / 120.0).mean()),
    }


@torch.no_grad()
def evaluate_vs_net(
    net: MaskedActorCritic,
    opp_net: MaskedActorCritic,
    n_games: int,
    seed: int,
    device: torch.device,
    canonicalize: bool = False,
) -> dict[str, float]:
    """Deterministic argmax net (seat 0) vs frozen snapshot net (seat 1)."""
    vec = VecBriscola(num_envs=n_games, seed=seed, reward="win", auto_reset=True)
    step = vec.reset()
    was_training = net.training
    net.eval()
    opp_net.eval()
    for _ in range(40):
        our = _actor_actions(net, step.obs, step.mask, device, canonicalize)
        theirs = _actor_actions(opp_net, step.obs, step.mask, device, canonicalize)
        actions = np.where(step.next_seat == 0, our, theirs).astype(np.int64)
        step = vec.step(actions)
    if was_training:
        net.train()
    rewards = step.rewards[:, 0]
    points = step.points.astype(np.float64)
    return {
        "win": float((rewards > 0).mean()),
        "loss": float((rewards < 0).mean()),
        "tie": float((rewards == 0).mean()),
        "mean_margin": float(((points[:, 0] - points[:, 1]) / 120.0).mean()),
    }


# --------------------------------------------------------------------------- #
# GPU (torch) rollout helpers — everything stays on the CUDA device
# --------------------------------------------------------------------------- #
def canonicalize_obs_mask_torch(obs: torch.Tensor, mask: torch.Tensor):
    """Torch/GPU equivalent of :func:`canonicalize_obs_mask` (no host sync)."""
    N = obs.shape[0]
    dev = obs.device
    trump = obs[:, 120:124].argmax(dim=1)  # [N] int64
    weights = (torch.ones(10, dtype=torch.int64, device=dev)
               << torch.arange(10, dtype=torch.int64, device=dev))  # [10]

    def bits(block: torch.Tensor) -> torch.Tensor:
        b = (block.view(N, 4, 10) > 0.5).to(torch.int64)
        return (b * weights).sum(dim=2)

    sig = (
        bits(obs[:, 0:40])
        | (bits(obs[:, 40:80]) << 10)
        | (bits(obs[:, 80:120]) << 20)
        | (bits(obs[:, 124:164]) << 30)
    )
    suit_idx = torch.arange(4, device=dev, dtype=torch.int64).unsqueeze(0).expand(N, 4)
    is_not_trump = (
        torch.arange(4, device=dev, dtype=torch.int64).unsqueeze(0) != trump.unsqueeze(1)
    ).to(torch.int64)
    # numpy lexsort((suit_idx, sig, is_not_trump)) == composite ascending key
    key = (((is_not_trump << 40) | sig) << 2) | suit_idx
    order = torch.sort(key, dim=1, stable=True).indices  # [N,4] int64
    rows = torch.arange(N, device=dev).unsqueeze(1)
    obs_c = obs.clone()
    for a, b in ((0, 40), (40, 80), (80, 120), (124, 164)):
        blk = obs[:, a:b].view(N, 4, 10)
        obs_c[:, a:b] = blk[rows, order].reshape(N, 40)
    obs_c[:, 120:124] = 0.0
    obs_c[:, 120] = 1.0
    mask_c = mask.view(N, 4, 10)[rows, order].reshape(N, 40)
    return obs_c, mask_c, order


def canonical_to_original_torch(action_c: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Map canonical card ids [N] back to original card ids (gather, no sync)."""
    rows = torch.arange(action_c.shape[0], device=action_c.device)
    return order[rows, action_c // 10] * 10 + (action_c % 10)


def build_priv_features_torch(
    priv: dict,
    obs_c: torch.Tensor,
    order: torch.Tensor | None,
    canonicalize: bool,
) -> torch.Tensor:
    """Torch/GPU equivalent of :func:`build_priv_features` (no host sync)."""
    N = obs_c.shape[0]
    dev = obs_c.device
    opp = priv["opp_hand"].to(torch.float32)  # [N,40]
    stock_order = priv["stock_order"].to(torch.int64)  # [N,34]
    stock_len = priv["stock_len"].to(torch.int64)  # [N]
    positions = torch.arange(stock_order.shape[1], device=dev).unsqueeze(0)
    valid = positions < stock_len.unsqueeze(1)
    vals = ((positions.to(torch.float32) + 1.0) / float(stock_order.shape[1])) * valid.to(
        torch.float32
    )
    # scatter into a [N, 41] buffer: padded slots go to dummy column 40 so they
    # never collide with a real card (0) in scatter_.
    feat = torch.zeros((N, NUM_CARDS + 1), dtype=torch.float32, device=dev)
    cards_safe = torch.where(valid, stock_order, torch.full_like(stock_order, NUM_CARDS))
    feat.scatter_(1, cards_safe, vals)
    stock_feat = feat[:, :NUM_CARDS]
    if canonicalize and order is not None:
        rows = torch.arange(N, device=dev).unsqueeze(1)
        opp = opp.view(N, 4, 10)[rows, order].reshape(N, 40)
        stock_feat = stock_feat.view(N, 4, 10)[rows, order].reshape(N, 40)
    stock_frac = (stock_len.to(torch.float32) / float(stock_order.shape[1])).unsqueeze(1)
    return torch.cat([obs_c.to(torch.float32), opp, stock_feat, stock_frac], dim=1)


@torch.no_grad()
def _actor_actions_torch(
    net: MaskedActorCritic,
    obs: torch.Tensor,
    mask: torch.Tensor,
    canonicalize: bool,
) -> torch.Tensor:
    """Deterministic argmax actions on device in the ORIGINAL card-id space."""
    if canonicalize:
        obs_c, mask_c, order = canonicalize_obs_mask_torch(obs, mask)
    else:
        obs_c, mask_c, order = obs, mask, None
    logits = net.actor_logits(obs_c)
    act_c = MaskedActorCritic.masked_logits(logits, mask_c).argmax(dim=-1)
    if order is not None:
        return canonical_to_original_torch(act_c, order)
    return act_c


def _random_masked_actions_torch(
    mask: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    scores = torch.rand(mask.shape, device=mask.device, generator=generator)
    scores.masked_fill_(~mask, -1.0)
    return scores.argmax(dim=1)


def _masked_sample_and_logp(logits: torch.Tensor, mask: torch.Tensor):
    """Fast masked categorical sample + log-prob on device.

    Gumbel-max sampling avoids ``torch.distributions.Categorical.sample`` ->
    ``torch.multinomial``, which is several times slower on small rows.
    """
    masked = MaskedActorCritic.masked_logits(logits, mask)
    u = torch.rand(masked.shape, device=masked.device).clamp_min_(1e-7)
    gumbel = -torch.log(-torch.log(u))
    action = (masked + gumbel).argmax(dim=-1)
    logp = torch.log_softmax(masked, dim=-1).gather(1, action.unsqueeze(1)).squeeze(1)
    return action, logp


def _masked_sample(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = MaskedActorCritic.masked_logits(logits, mask)
    u = torch.rand(masked.shape, device=masked.device).clamp_min_(1e-7)
    gumbel = -torch.log(-torch.log(u))
    return (masked + gumbel).argmax(dim=-1)


@torch.no_grad()
def evaluate_against_gpu(
    net: MaskedActorCritic,
    opponent: str,
    n_games: int,
    seed: int,
    device: torch.device,
    canonicalize: bool = False,
) -> dict[str, float]:
    """GPU twin of :func:`evaluate_against` (TorchBriscola, no host copies per step)."""
    from briscola_vec.cuda_env import TorchBriscola

    vec = TorchBriscola(
        num_envs=n_games, seed=seed, reward="win", auto_reset=True, device=device
    )
    step = vec.reset()
    gen = torch.Generator(device=device).manual_seed(seed + 17)
    was_training = net.training
    net.eval()
    for _ in range(40):
        our = _actor_actions_torch(net, step.obs, step.mask, canonicalize)
        if opponent == "greedy":
            theirs = vec.greedy_actions()
        else:
            theirs = _random_masked_actions_torch(step.mask, gen)
        actions = torch.where(step.next_seat == 0, our, theirs)
        step = vec.step(actions)
    if was_training:
        net.train()
    rewards = step.rewards[:, 0].cpu().numpy()
    points = step.points.to(torch.float32).cpu().numpy().astype(np.float64)
    return {
        "win": float((rewards > 0).mean()),
        "loss": float((rewards < 0).mean()),
        "tie": float((rewards == 0).mean()),
        "mean_margin": float(((points[:, 0] - points[:, 1]) / 120.0).mean()),
    }


@torch.no_grad()
def evaluate_vs_net_gpu(
    net: MaskedActorCritic,
    opp_net: MaskedActorCritic,
    n_games: int,
    seed: int,
    device: torch.device,
    canonicalize: bool = False,
) -> dict[str, float]:
    """GPU twin of :func:`evaluate_vs_net`."""
    from briscola_vec.cuda_env import TorchBriscola

    vec = TorchBriscola(
        num_envs=n_games, seed=seed, reward="win", auto_reset=True, device=device
    )
    step = vec.reset()
    was_training = net.training
    net.eval()
    opp_net.eval()
    for _ in range(40):
        our = _actor_actions_torch(net, step.obs, step.mask, canonicalize)
        theirs = _actor_actions_torch(opp_net, step.obs, step.mask, canonicalize)
        actions = torch.where(step.next_seat == 0, our, theirs)
        step = vec.step(actions)
    if was_training:
        net.train()
    rewards = step.rewards[:, 0].cpu().numpy()
    points = step.points.to(torch.float32).cpu().numpy().astype(np.float64)
    return {
        "win": float((rewards > 0).mean()),
        "loss": float((rewards < 0).mean()),
        "tie": float((rewards == 0).mean()),
        "mean_margin": float(((points[:, 0] - points[:, 1]) / 120.0).mean()),
    }


# --------------------------------------------------------------------------- #
# Main training loop
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", default=None, help="run name (default: ppo-<reward>-s<seed>)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--games-per-iter", type=int, default=2,
                   help="games collected per env slot per PPO iteration (each game = 40 decisions)")
    p.add_argument("--num-iters", type=int, default=5000, help="0 = run forever")
    p.add_argument("--reward", choices=["win", "margin", "trick_points", "trick_margin"], default="win")
    # Model architecture
    p.add_argument("--arch", choices=["mlp", "residual"], default="mlp")
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    p.add_argument("--layernorm", action="store_true")
    p.add_argument("--width", type=int, default=512, help="residual trunk width")
    p.add_argument("--res-blocks", type=int, default=3, help="number of residual blocks")
    p.add_argument("--activation", choices=["tanh", "silu", "relu"], default="tanh")
    p.add_argument("--critic-privileged", action="store_true",
                   help="critic sees opponent hand + stock order; actor still sees obs only")
    p.add_argument("--critic-hidden", type=int, nargs="+", default=[256, 256])
    p.add_argument("--critic-width", type=int, default=0,
                   help="critic residual width (0 = same as --width)")
    p.add_argument("--critic-blocks", type=int, default=0,
                   help="critic residual blocks (0 = same as --res-blocks)")
    p.add_argument("--canonicalize-suits", action="store_true",
                   help="rotate trump to suit 0 and sort non-trump suits per obs")
    # Optimisation
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-decay", action="store_true", help="linearly decay lr to 0 over num-iters")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--ent-coef-final", type=float, default=None,
                   help="if set, linearly anneal ent-coef -> ent-coef-final over num-iters")
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.0,
                   help="early-stop PPO epochs if approx_kl exceeds this (0 = disabled)")
    # League
    p.add_argument("--selfplay-frac", type=float, default=1.0)
    p.add_argument("--snapshot-frac", type=float, default=0.0)
    p.add_argument("--greedy-frac", type=float, default=0.0)
    p.add_argument("--random-frac", type=float, default=0.0)
    p.add_argument("--snapshot-every", type=int, default=50,
                   help="add a frozen copy of the current net to the pool every N iters")
    p.add_argument("--pool-size", type=int, default=6,
                   help="number of most recent frozen snapshots kept in the pool")
    # Eval / logging / checkpointing
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-games", type=int, default=512)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--checkpoint-dir", default="runs")
    p.add_argument("--device", default="auto")
    p.add_argument("--env-device", choices=["cpu", "cuda"], default="cpu",
                   help="run the environment on the CPU Rust engine (default) or on GPU "
                        "(TorchBriscola + CUDA kernel, with GPU rollout buffers and opponents)")
    p.add_argument("--tf32", action="store_true",
                   help="enable TF32 matmuls on CUDA (faster on Ampere+ GPUs)")
    p.add_argument("--tracker", choices=["trackio", "none"], default="trackio")
    p.add_argument("--project", default="briscola-vec")
    p.add_argument("--resume", default=None, help="checkpoint path to resume from")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.run_name is None:
        args.run_name = f"ppo-{args.reward}-s{args.seed}"
    hidden = tuple(args.hidden)
    critic_hidden = tuple(args.critic_hidden)

    fracs = np.array(
        [args.selfplay_frac, args.snapshot_frac, args.greedy_frac, args.random_frac],
        dtype=np.float64,
    )
    if np.any(fracs < 0) or fracs.sum() <= 0:
        raise ValueError("league fractions must be non-negative and sum to > 0")
    fracs = fracs / fracs.sum()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if args.tf32 and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_gpu_env = args.env_device == "cuda"
    if use_gpu_env and device.type != "cuda":
        raise ValueError("--env-device cuda requires a CUDA device (use --device cuda or auto)")
    eval_against = evaluate_against_gpu if use_gpu_env else evaluate_against
    eval_vs_net = evaluate_vs_net_gpu if use_gpu_env else evaluate_vs_net

    out_dir = Path(args.checkpoint_dir) / args.run_name
    ckpt_dir = out_dir / "checkpoints"
    snap_dir = out_dir / "snapshots"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if fracs[1] > 0:
        snap_dir.mkdir(parents=True, exist_ok=True)

    # Tracker -----------------------------------------------------------------
    tracker = None
    if args.tracker == "trackio":
        import trackio

        trackio.init(
            project=args.project,
            name=args.run_name,
            config={**vars(args), "device_used": str(device), "torch": torch.__version__},
            resume="allow" if args.resume else "never",
        )
        tracker = trackio

    # Environment / model ------------------------------------------------------
    episodes_per_iter = args.games_per_iter
    T = 40 * episodes_per_iter
    N = args.num_envs

    if use_gpu_env:
        from briscola_vec.cuda_env import TorchBriscola

        vec = TorchBriscola(
            num_envs=N, seed=args.seed, reward=args.reward, auto_reset=True, device=device
        )
    else:
        vec = VecBriscola(num_envs=N, seed=args.seed, reward=args.reward, auto_reset=True)
    net = MaskedActorCritic(
        OBS_DIM,
        NUM_CARDS,
        hidden=hidden,
        layernorm=args.layernorm,
        arch=args.arch,
        width=args.width,
        res_blocks=args.res_blocks,
        activation=args.activation,
        critic_privileged=args.critic_privileged,
        critic_priv_dim=PRIV_DIM,
        critic_hidden=critic_hidden,
        critic_width=args.critic_width,
        critic_blocks=args.critic_blocks,
    ).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)

    start_iter = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        net.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_iter = int(ckpt.get("iteration", 0)) + 1
        print(f"resumed from {args.resume} at iter {start_iter}", flush=True)

    n_params = sum(p.numel() for p in net.parameters())
    print(
        f"run={args.run_name} device={device} params={n_params} arch={args.arch} "
        f"hidden={hidden} width={args.width} blocks={args.res_blocks} "
        f"critic_privileged={args.critic_privileged} canonicalize={args.canonicalize_suits} "
        f"envs={N} T={T} reward={args.reward} env_device={args.env_device} "
        f"league={fracs.round(3).tolist()}",
        flush=True,
    )

    step = vec.reset()
    greedy_policy = GreedyPolicy()
    rollout_random = RandomPolicy(seed=args.seed + 9001)
    league_rng = np.random.default_rng(args.seed + 9002)

    # Preallocated buffers -----------------------------------------------------
    priv_dim = PRIV_DIM if args.critic_privileged else 0
    if use_gpu_env:
        # Device-resident rollout buffers: no host copies during rollout/update.
        _f32 = dict(dtype=torch.float32, device=device)
        obs_buf = torch.empty((T, N, OBS_DIM), **_f32)
        mask_buf = torch.empty((T, N, NUM_CARDS), dtype=torch.bool, device=device)
        act_buf = torch.empty((T, N), dtype=torch.int64, device=device)
        logp_buf = torch.empty((T, N), dtype=torch.float32, device=device)
        val_buf = torch.empty((T, N), dtype=torch.float32, device=device)
        seat_buf = torch.empty((T, N), dtype=torch.uint8, device=device)
        rew_buf = torch.empty((T, N, 2), **_f32)
        rec_buf = torch.empty((T, N), dtype=torch.bool, device=device)
        priv_buf = (
            torch.empty((T, N, priv_dim), dtype=torch.float32, device=device)
            if priv_dim else None
        )
    else:
        obs_buf = np.empty((T, N, OBS_DIM), dtype=np.float32)
        mask_buf = np.empty((T, N, NUM_CARDS), dtype=bool)
        act_buf = np.empty((T, N), dtype=np.int64)
        logp_buf = np.empty((T, N), dtype=np.float32)
        val_buf = np.empty((T, N), dtype=np.float32)
        seat_buf = np.empty((T, N), dtype=np.uint8)
        rew_buf = np.empty((T, N, 2), dtype=np.float32)
        rec_buf = np.empty((T, N), dtype=bool)
        priv_buf = np.empty((T, N, priv_dim), dtype=np.float32) if priv_dim else None

    # League snapshot pool (frozen full actor-critic copies, eval mode) ------
    pool: list[MaskedActorCritic] = []
    pool_meta: list[dict] = []

    def snapshot_payload(it_num: int) -> dict:
        return {
            "model": net.state_dict(),
            "config": {**vars(args), "hidden": list(hidden)},
            "iteration": int(it_num),
            "obs_dim": OBS_DIM,
            "n_actions": NUM_CARDS,
            "hidden": list(hidden),
            "layernorm": args.layernorm,
            "arch": args.arch,
            "width": args.width,
            "res_blocks": args.res_blocks,
            "activation": args.activation,
            "critic_privileged": args.critic_privileged,
            "critic_hidden": list(critic_hidden),
            "critic_width": args.critic_width,
            "critic_blocks": args.critic_blocks,
            "canonicalize_suits": args.canonicalize_suits,
        }

    def add_snapshot(it_num: int) -> dict:
        snap = copy.deepcopy(net).to(device)
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        ev = eval_against(
            snap,
            "greedy",
            max(64, min(256, args.eval_games)),
            seed=424242 + it_num,
            device=device,
            canonicalize=args.canonicalize_suits,
        )
        meta = {
            "iter": int(it_num),
            "win_vs_greedy": float(ev["win"]),
            "margin_vs_greedy": float(ev["mean_margin"]),
        }
        pool.append(snap)
        pool_meta.append(meta)
        while len(pool) > args.pool_size:
            pool.pop(0)
            pool_meta.pop(0)
        torch.save(snapshot_payload(it_num), snap_dir / f"snap_{it_num:06d}.pt")
        valid_iters = {m["iter"] for m in pool_meta}
        for f in snap_dir.glob("snap_*.pt"):
            try:
                f_iter = int(f.stem.split("_")[1])
            except (ValueError, IndexError):
                continue
            if f_iter not in valid_iters:
                try:
                    f.unlink()
                except OSError:
                    pass
        (out_dir / "league_pool.json").write_text(json.dumps(pool_meta, indent=2))
        return meta

    def log_metrics(metrics: dict, it_num: int) -> None:
        if tracker is not None:
            tracker.log(metrics, step=it_num)

    # Initial eval -------------------------------------------------------------
    total_decisions = 0
    init_metrics: dict[str, float] = {"iteration": 0.0}
    if start_iter == 0:
        for opp in ("random", "greedy"):
            r = eval_against(
                net, opp, args.eval_games, seed=12345, device=device,
                canonicalize=args.canonicalize_suits,
            )
            for k, v in r.items():
                init_metrics[f"eval/{k}_vs_{opp}"] = v
        print(f"init eval: {init_metrics}", flush=True)
        log_metrics(init_metrics, 0)

    it = start_iter
    num_iters = args.num_iters
    last_log_time = time.perf_counter()
    last_log_decisions = 0

    # Graceful stop on SIGINT/SIGTERM: finish the current iteration, save the
    # final checkpoint and flush Trackio.
    stop_requested = {"flag": False}

    def _request_stop(signum, frame):  # noqa: ARG001
        stop_requested["flag"] = True

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    while (num_iters == 0 or it < num_iters) and not stop_requested["flag"]:
        it_start = time.perf_counter()

        # Schedules ------------------------------------------------------------
        if args.lr_decay and num_iters > 0:
            frac = max(0.0, 1.0 - it / max(1, num_iters))
            lr_now = args.lr * frac
            for g in optimizer.param_groups:
                g["lr"] = lr_now
        else:
            lr_now = args.lr
        if args.ent_coef_final is not None and num_iters > 0:
            frac = min(1.0, it / max(1, num_iters))
            ent_coef_now = args.ent_coef + (args.ent_coef_final - args.ent_coef) * frac
        else:
            ent_coef_now = args.ent_coef

        # Assign league modes per env slot for this iteration ------------------
        # modes: 0=selfplay, 1=frozen snapshot, 2=greedy, 3=random
        n_snap = int(round(fracs[1] * N)) if len(pool) > 0 else 0
        n_greedy = int(round(fracs[2] * N))
        n_random = int(round(fracs[3] * N))
        remaining = max(0, N - n_snap - n_greedy - n_random)
        n_self = remaining
        perm = league_rng.permutation(N)
        modes = np.zeros(N, dtype=np.int8)
        cursor = 0
        if n_snap:
            modes[perm[cursor:cursor + n_snap]] = 1
            cursor += n_snap
        if n_greedy:
            modes[perm[cursor:cursor + n_greedy]] = 2
            cursor += n_greedy
        if n_random:
            modes[perm[cursor:cursor + n_random]] = 3
            cursor += n_random
        # any leftover envs stay 0 (self-play)
        selfplay_mask = modes == 0
        n_self = int(selfplay_mask.sum())
        n_snap_actual = int((modes == 1).sum())
        n_greedy_actual = int((modes == 2).sum())
        n_random_actual = int((modes == 3).sum())
        learner_seat = league_rng.integers(0, 2, size=N).astype(np.uint8)

        snap_net = None
        snap_selected_meta = None
        if n_snap_actual > 0:
            snap_idx = int(league_rng.integers(0, len(pool)))
            snap_net = pool[snap_idx]
            snap_selected_meta = pool_meta[snap_idx]

        # Rollout --------------------------------------------------------------
        net.eval()
        game_points: list[np.ndarray] = []
        opp_names = {1: "snapshot", 2: "greedy", 3: "random"}
        league_acc = {
            name: {"w": 0, "l": 0, "t": 0, "margin": 0.0, "games": 0}
            for name in ("snapshot", "greedy", "random")
        }
        sp_acc = {"w": 0, "t": 0, "margin": 0.0, "games": 0, "p0": 0.0}

        def _record_block_stats(pts: np.ndarray) -> None:
            game_points.append(pts.astype(np.float32))
            sp_envs = np.flatnonzero(selfplay_mask)
            if sp_envs.size:
                p0 = pts[sp_envs, 0].astype(np.float64)
                p1 = pts[sp_envs, 1].astype(np.float64)
                sp_acc["w"] += int((p0 > p1).sum())
                sp_acc["t"] += int((p0 == p1).sum())
                sp_acc["margin"] += float(np.abs(p0 - p1).sum() / 120.0)
                sp_acc["games"] += int(sp_envs.size)
                sp_acc["p0"] += float(p0.sum())
            for mode_id, name in opp_names.items():
                envs = np.flatnonzero(modes == mode_id)
                if envs.size == 0:
                    continue
                ls = learner_seat[envs].astype(np.int64)
                lp = pts[envs, ls].astype(np.float64)
                op = pts[envs, 1 - ls].astype(np.float64)
                league_acc[name]["w"] += int((lp > op).sum())
                league_acc[name]["l"] += int((lp < op).sum())
                league_acc[name]["t"] += int((lp == op).sum())
                league_acc[name]["margin"] += float(((lp - op) / 120.0).sum())
                league_acc[name]["games"] += int(envs.size)

        if use_gpu_env:
            modes_t = torch.from_numpy(modes).to(device)
            learner_seat_t = torch.from_numpy(learner_seat).to(device)
            is_self_t = modes_t == 0
            with torch.no_grad():
                for t in range(T):
                    obs_t = step.obs
                    mask_t = step.mask
                    seat_t = step.next_seat
                    if args.canonicalize_suits:
                        obs_c, mask_c, order = canonicalize_obs_mask_torch(obs_t, mask_t)
                    else:
                        obs_c, mask_c, order = obs_t, mask_t, None

                    if priv_dim:
                        priv_t = build_priv_features_torch(
                            vec.privileged(), obs_c, order, args.canonicalize_suits
                        )
                        priv_buf[t].copy_(priv_t)
                    else:
                        priv_t = None

                    logits, value = net.forward(obs_c, priv_t)
                    action_c, logp_t = _masked_sample_and_logp(logits, mask_c)

                    # Opponent actions (computed for all rows; used by league envs)
                    if n_snap_actual > 0 and snap_net is not None:
                        snap_logits = snap_net.actor_logits(obs_c)
                        snap_act_c = _masked_sample(snap_logits, mask_c)
                        snap_act_orig = (
                            canonical_to_original_torch(snap_act_c, order)
                            if order is not None else snap_act_c
                        )
                    else:
                        snap_act_orig = action_c
                    greedy_act_orig = (
                        vec.greedy_actions() if n_greedy_actual > 0 else action_c
                    )
                    if n_random_actual > 0:
                        scores = torch.rand((N, NUM_CARDS), device=device)
                        scores.masked_fill_(~mask_t, -1.0)
                        random_act_orig = scores.argmax(dim=1)
                    else:
                        random_act_orig = action_c
                    opp_act = torch.where(
                        modes_t == 1,
                        snap_act_orig,
                        torch.where(modes_t == 2, greedy_act_orig, random_act_orig),
                    )
                    cur_act_orig = (
                        canonical_to_original_torch(action_c, order)
                        if order is not None else action_c
                    )
                    use_current = is_self_t | (seat_t == learner_seat_t)
                    actions_orig = torch.where(use_current, cur_act_orig, opp_act)

                    obs_buf[t] = obs_c
                    mask_buf[t] = mask_c
                    seat_buf[t] = seat_t
                    act_buf[t] = action_c  # canonical action; used only where rec=True
                    logp_buf[t] = logp_t
                    val_buf[t] = value
                    rec_buf[t] = use_current

                    step = vec.step(actions_orig)
                    rew_buf[t] = step.rewards
                    if (t + 1) % 40 == 0:
                        assert bool(step.done.all().item()), "all games must end at 40 decisions"
                        pts = step.points.to(torch.float32).cpu().numpy()
                        _record_block_stats(pts)

            roll_time = time.perf_counter() - it_start
            total_decisions += T * N

            # Returns / advantages: everything stays on device.
            n_blocks = T // 40
            idx40 = torch.arange(40, device=device, dtype=torch.float32)
            delta = idx40.unsqueeze(0) - idx40.unsqueeze(1)  # [i,j] = j - i
            W = torch.where(
                delta >= 0,
                torch.pow(
                    torch.tensor(float(args.gamma), device=device),
                    delta.clamp(min=0),
                ),
                torch.zeros((), device=device),
            )  # [40,40] W[i,j] = gamma**(j-i) for j >= i else 0
            rew_blocks = rew_buf.view(n_blocks, 40, N, 2)
            ret_buf = torch.einsum("ij,ejnc->einc", W, rew_blocks).reshape(T, N, 2)
            returns_all = (
                ret_buf.gather(2, seat_buf.to(torch.int64).unsqueeze(-1))
                .squeeze(-1)
                .reshape(-1)
            )
            values_all = val_buf.reshape(-1)
            old_logp_all = logp_buf.reshape(-1)
            actions_all = act_buf.reshape(-1)
            recorded_mask = rec_buf.reshape(-1)
            rec_idx = recorded_mask.nonzero(as_tuple=False).squeeze(1)
            B = int(rec_idx.shape[0])
            ppo_transition_fraction = float(B) / float(T * N)

            returns = returns_all[rec_idx]
            values = values_all[rec_idx]
            old_logp = old_logp_all[rec_idx]
            actions = actions_all[rec_idx]
            advantages = returns - values
            adv_std = advantages.std(unbiased=False)
            if float(adv_std) > 1e-8:
                advantages = (advantages - advantages.mean()) / (adv_std + 1e-8)

            flat_obs = obs_buf.reshape(-1, OBS_DIM)[rec_idx]
            flat_mask = mask_buf.reshape(-1, NUM_CARDS)[rec_idx]
            flat_priv = (
                priv_buf.reshape(-1, priv_dim)[rec_idx] if priv_dim else None
            )
            flat_act = actions
            flat_old_logp = old_logp
            flat_adv = advantages
            flat_ret = returns

            # PPO update on device: no host sync inside the minibatch loop.
            net.train()
            mb = min(args.minibatch, B)
            policy_losses, value_losses, entropies, kls, clipfracs, grad_norms = (
                [], [], [], [], [], []
            )
            early_stopped = False
            for epoch in range(args.epochs):
                perm = torch.randperm(B, device=device)
                for start in range(0, B, mb):
                    idx = perm[start:start + mb]
                    b_obs = flat_obs[idx]
                    b_mask = flat_mask[idx]
                    b_priv = flat_priv[idx] if flat_priv is not None else None
                    b_act = flat_act[idx]
                    b_old_logp = flat_old_logp[idx]
                    b_adv = flat_adv[idx]
                    b_ret = flat_ret[idx]

                    dist, new_value = net.dist_and_value(b_obs, b_mask, b_priv)
                    new_logp = dist.log_prob(b_act)
                    entropy = dist.entropy().mean()

                    log_ratio = new_logp - b_old_logp
                    ratio = log_ratio.exp()
                    surr1 = ratio * b_adv
                    surr2 = ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * b_adv
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = 0.5 * ((new_value - b_ret) ** 2).mean()
                    loss = policy_loss + args.vf_coef * value_loss - ent_coef_now * entropy

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gn = nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
                    optimizer.step()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        clipfrac = ((ratio - 1.0).abs() > args.clip).float().mean()

                    policy_losses.append(policy_loss.detach())
                    value_losses.append(value_loss.detach())
                    entropies.append(entropy.detach())
                    kls.append(approx_kl.detach())
                    clipfracs.append(clipfrac.detach())
                    grad_norms.append(
                        gn.detach()
                        if torch.is_tensor(gn)
                        else torch.tensor(float(gn), device=device)
                    )

                if args.target_kl > 0:
                    if float(torch.stack(kls).mean().item()) > args.target_kl:
                        early_stopped = True
                        break

            stats = torch.stack(
                [
                    torch.stack(policy_losses).mean(),
                    torch.stack(value_losses).mean(),
                    torch.stack(entropies).mean(),
                    torch.stack(kls).mean(),
                    torch.stack(clipfracs).mean(),
                    torch.stack(grad_norms).mean(),
                    returns.var(unbiased=False),
                    (returns - values).var(unbiased=False),
                ]
            ).cpu().tolist()
            (
                policy_loss_mean,
                value_loss_mean,
                entropy_mean,
                kl_mean,
                clipfrac_mean,
                grad_norm_mean,
                var_ret,
                res_var,
            ) = stats
            ev = float(1.0 - res_var / var_ret) if var_ret > 1e-8 else 0.0
        else:
            with torch.no_grad():
                for t in range(T):
                    if t % 40 == 0 and t > 0:
                        assert step.done.all(), "episodes misaligned"
                    obs_np = step.obs
                    mask_np = step.mask
                    seat_np = step.next_seat
                    if args.canonicalize_suits:
                        obs_c, mask_c, order = canonicalize_obs_mask(obs_np, mask_np)
                    else:
                        obs_c, mask_c, order = obs_np, mask_np, None

                    if priv_dim:
                        priv_feat = build_priv_features(
                            vec.privileged(), obs_c, order, args.canonicalize_suits
                        )
                        priv_buf[t] = priv_feat
                        priv_t = torch.from_numpy(priv_feat).to(device, non_blocking=True)
                    else:
                        priv_t = None

                    obs_t = torch.from_numpy(obs_c).to(device, non_blocking=True)
                    mask_t = torch.from_numpy(mask_c).to(device, non_blocking=True)
                    logits_t, value_t = net.forward(obs_t, priv_t)
                    action_t, logp_t = _masked_sample_and_logp(logits_t, mask_t)
                    value = value_t
                    cur_act_c = action_t.cpu().numpy().astype(np.int64)
                    cur_act_orig = (
                        canonical_to_original(cur_act_c, order)
                        if order is not None else cur_act_c
                    )

                    # Opponent actions (computed for all rows; only used by league envs)
                    if n_snap_actual > 0 and snap_net is not None:
                        snap_logits = snap_net.actor_logits(obs_t)
                        snap_act_c = _masked_sample(snap_logits, mask_t).cpu().numpy().astype(np.int64)
                        snap_act_orig = (
                            canonical_to_original(snap_act_c, order)
                            if order is not None else snap_act_c
                        )
                    else:
                        snap_act_orig = cur_act_orig
                    greedy_act = greedy_policy(obs_np, mask_np, seat_np)
                    random_act = rollout_random(obs_np, mask_np, seat_np)
                    opp_act = np.where(
                        modes == 1, snap_act_orig,
                        np.where(modes == 2, greedy_act, random_act),
                    )
                    is_self = modes == 0
                    is_learner = seat_np == learner_seat
                    use_current = is_self | is_learner
                    actions_orig = np.where(use_current, cur_act_orig, opp_act).astype(np.int64)

                    obs_buf[t] = obs_c
                    mask_buf[t] = mask_c
                    seat_buf[t] = seat_np
                    act_buf[t] = cur_act_c  # canonical action; used only where rec=True
                    logp_buf[t] = logp_t.cpu().numpy()
                    val_buf[t] = value.cpu().numpy()
                    rec_buf[t] = use_current

                    step = vec.step(actions_orig)
                    rew_buf[t] = step.rewards
                    if (t + 1) % 40 == 0:
                        assert step.done.all(), "all games must end at 40 decisions"
                        pts = step.points
                        _record_block_stats(pts)

            roll_time = time.perf_counter() - it_start
            total_decisions += T * N

            # Returns / advantages -------------------------------------------------
            ret_all = compute_returns(rew_buf, args.gamma, episode_len=40)  # [T,N,2]
            t_idx = np.arange(T)[:, None]
            n_idx = np.arange(N)[None, :]
            returns_all = ret_all[t_idx, n_idx, seat_buf].reshape(-1).astype(np.float32)
            values_all = val_buf.reshape(-1)
            old_logp_all = logp_buf.reshape(-1)
            actions_all = act_buf.reshape(-1)
            recorded = rec_buf.reshape(-1)
            rec_idx = np.flatnonzero(recorded)

            returns = returns_all[rec_idx]
            values = values_all[rec_idx]
            old_logp = old_logp_all[rec_idx]
            actions = actions_all[rec_idx]
            advantages = returns - values
            adv_std = advantages.std()
            if adv_std > 1e-8:
                advantages = (advantages - advantages.mean()) / (adv_std + 1e-8)

            # Concatenate recorded transitions into flat CPU tensors ---------------
            flat_obs = torch.from_numpy(obs_buf.reshape(-1, OBS_DIM)[rec_idx])
            flat_mask = torch.from_numpy(mask_buf.reshape(-1, NUM_CARDS)[rec_idx])
            flat_priv = (
                torch.from_numpy(priv_buf.reshape(-1, priv_dim)[rec_idx])
                if priv_dim else None
            )
            flat_act = torch.from_numpy(actions)
            flat_old_logp = torch.from_numpy(old_logp)
            flat_adv = torch.from_numpy(advantages)
            flat_ret = torch.from_numpy(returns)

            # PPO update -----------------------------------------------------------
            net.train()
            B = len(rec_idx)
            ppo_transition_fraction = float(recorded.mean())
            mb = min(args.minibatch, B)
            policy_losses, value_losses, entropies, kls, clipfracs, grad_norms = [], [], [], [], [], []
            early_stopped = False
            for epoch in range(args.epochs):
                perm = torch.randperm(B)
                for start in range(0, B, mb):
                    idx = perm[start:start + mb]
                    b_obs = flat_obs[idx].to(device, non_blocking=True)
                    b_mask = flat_mask[idx].to(device, non_blocking=True)
                    b_priv = (
                        flat_priv[idx].to(device, non_blocking=True)
                        if flat_priv is not None else None
                    )
                    b_act = flat_act[idx].to(device, non_blocking=True)
                    b_old_logp = flat_old_logp[idx].to(device, non_blocking=True)
                    b_adv = flat_adv[idx].to(device, non_blocking=True)
                    b_ret = flat_ret[idx].to(device, non_blocking=True)

                    dist, new_value = net.dist_and_value(b_obs, b_mask, b_priv)
                    new_logp = dist.log_prob(b_act)
                    entropy = dist.entropy().mean()

                    log_ratio = new_logp - b_old_logp
                    ratio = log_ratio.exp()
                    surr1 = ratio * b_adv
                    surr2 = ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * b_adv
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = 0.5 * ((new_value - b_ret) ** 2).mean()
                    loss = policy_loss + args.vf_coef * value_loss - ent_coef_now * entropy

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gn = nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
                    optimizer.step()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        clipfrac = ((ratio - 1.0).abs() > args.clip).float().mean().item()

                    policy_losses.append(policy_loss.item())
                    value_losses.append(value_loss.item())
                    entropies.append(entropy.item())
                    kls.append(approx_kl)
                    clipfracs.append(clipfrac)
                    grad_norms.append(float(gn))

                if args.target_kl > 0 and np.mean(kls) > args.target_kl:
                    early_stopped = True
                    break

            var_ret = float(np.var(returns))
            ev = float(1.0 - np.var(returns - values) / var_ret) if var_ret > 1e-8 else 0.0
            policy_loss_mean = float(np.mean(policy_losses))
            value_loss_mean = float(np.mean(value_losses))
            entropy_mean = float(np.mean(entropies))
            kl_mean = float(np.mean(kls))
            clipfrac_mean = float(np.mean(clipfracs))
            grad_norm_mean = float(np.mean(grad_norms))

        it_time = time.perf_counter() - it_start

        # Metrics --------------------------------------------------------------
        metrics: dict = {
            "iteration": float(it),
            "train/policy_loss": policy_loss_mean,
            "train/value_loss": value_loss_mean,
            "train/entropy": entropy_mean,
            "train/approx_kl": kl_mean,
            "train/clipfrac": clipfrac_mean,
            "train/grad_norm": grad_norm_mean,
            "train/explained_variance": ev,
            "train/lr": lr_now,
            "train/ent_coef": ent_coef_now,
            "train/epochs_run": float(epoch + 1),
            "perf/iter_seconds": it_time,
            "perf/rollout_seconds": roll_time,
            "perf/decisions_per_sec": (T * N) / max(it_time, 1e-9),
            "perf/total_decisions": float(total_decisions),
            "perf/env_steps_per_sec": (T * N) / max(it_time, 1e-9),
            "perf/recorded_transitions": float(B),
        }

        # Self-play metrics (only self-play envs)
        if sp_acc["games"] > 0:
            g = sp_acc["games"]
            metrics["selfplay/win_rate_seat0"] = sp_acc["w"] / g
            metrics["selfplay/tie_rate"] = sp_acc["t"] / g
            metrics["selfplay/mean_abs_margin"] = sp_acc["margin"] / g
            metrics["selfplay/mean_points_seat0"] = sp_acc["p0"] / g
            metrics["selfplay/games"] = float(g)

        # League metrics (rollout, learner seat vs each opponent type)
        for name, acc in league_acc.items():
            g = acc["games"]
            if g > 0:
                metrics[f"league/winrate_vs_{name}"] = acc["w"] / g
                metrics[f"league/lossrate_vs_{name}"] = acc["l"] / g
                metrics[f"league/tierate_vs_{name}"] = acc["t"] / g
                metrics[f"league/mean_margin_vs_{name}"] = acc["margin"] / g
                metrics[f"league/games_vs_{name}"] = float(g)
        metrics["league/ppo_transition_fraction"] = ppo_transition_fraction
        metrics["league/frac_selfplay_envs"] = n_self / N
        metrics["league/frac_snapshot_envs"] = n_snap_actual / N
        metrics["league/frac_greedy_envs"] = n_greedy_actual / N
        metrics["league/frac_random_envs"] = n_random_actual / N
        metrics["league/pool_size"] = float(len(pool))
        if snap_selected_meta is not None:
            metrics["league/snapshot_sampled_iter"] = float(snap_selected_meta["iter"])
            metrics["league/snapshot_sampled_age"] = float(
                max(0, it - snap_selected_meta["iter"])
            )
        non_self = ~selfplay_mask
        if non_self.any():
            metrics["league/learner_seat0_fraction"] = float(
                (learner_seat[non_self] == 0).mean()
            )

        # Evaluation -----------------------------------------------------------
        do_eval = args.eval_every > 0 and ((it + 1) % args.eval_every == 0)
        if do_eval:
            net.eval()
            seed_eval = 12345 + it
            for opp in ("random", "greedy"):
                r = eval_against(
                    net, opp, args.eval_games, seed=seed_eval, device=device,
                    canonicalize=args.canonicalize_suits,
                )
                for k, v in r.items():
                    metrics[f"eval/{k}_vs_{opp}"] = v
            if pool:
                r = eval_vs_net(
                    net, pool[-1], args.eval_games, seed=seed_eval + 999,
                    device=device, canonicalize=args.canonicalize_suits,
                )
                for k, v in r.items():
                    metrics[f"eval/{k}_vs_latest_snapshot"] = v

        # Snapshot pool update (after eval so eval sees the previous snapshot) --
        snapshot_created = False
        if (
            args.snapshot_frac > 0
            and args.snapshot_every > 0
            and (it + 1) % args.snapshot_every == 0
        ):
            meta = add_snapshot(it + 1)
            snapshot_created = True
            metrics["league/new_snapshot_iter"] = float(meta["iter"])
            metrics["league/new_snapshot_win_vs_greedy"] = meta["win_vs_greedy"]
            metrics["league/new_snapshot_margin_vs_greedy"] = meta["margin_vs_greedy"]
            metrics["league/pool_size"] = float(len(pool))
            print(
                f"[league] snapshot iter={meta['iter']} pool={len(pool)} "
                f"greedy_win={meta['win_vs_greedy']:.3f} "
                f"margin={meta['margin_vs_greedy']:+.3f}",
                flush=True,
            )

        # Pool table display in Trackio (media tab / table metric)
        if tracker is not None and pool_meta and (do_eval or snapshot_created):
            rows = [
                [m["iter"], round(m["win_vs_greedy"], 4), round(m["margin_vs_greedy"], 4)]
                for m in pool_meta
            ]
            metrics["league/pool_table"] = tracker.Table(
                columns=["snapshot_iter", "greedy_win", "greedy_margin"],
                data=rows,
            )

        if args.log_every > 0 and ((it + 1) % args.log_every == 0 or do_eval):
            log_metrics(metrics, it + 1)

        if (it % 10 == 0) or do_eval or (num_iters > 0 and it == num_iters - 1) or snapshot_created:
            now = time.perf_counter()
            dt = now - last_log_time
            dd = total_decisions - last_log_decisions
            if dt > 0:
                global_sps = dd / dt
                last_log_time, last_log_decisions = now, total_decisions
            else:
                global_sps = 0.0
            line = (
                f"it={it:5d} dec={total_decisions/1e6:7.1f}M sps={global_sps/1e6:5.2f}M "
                f"roll={metrics['perf/rollout_seconds']:.3f}s "
                f"upd={it_time - metrics['perf/rollout_seconds']:.3f}s "
                f"pl={metrics['train/policy_loss']:+.3f} vl={metrics['train/value_loss']:.3f} "
                f"ent={metrics['train/entropy']:.3f} kl={metrics['train/approx_kl']:.4f}"
            )
            if sp_acc["games"]:
                line += f" spM={sp_acc['margin']/sp_acc['games']:.3f}"
            for name in ("snapshot", "greedy", "random"):
                acc = league_acc[name]
                if acc["games"]:
                    line += f" {name[0]}W={acc['w']/acc['games']:.3f}"
            if do_eval:
                line += (
                    f" | vsR={metrics['eval/win_vs_random']:.3f}"
                    f" vsG={metrics['eval/win_vs_greedy']:.3f}"
                    f" mgG={metrics['eval/mean_margin_vs_greedy']:+.3f}"
                )
                if "eval/win_vs_latest_snapshot" in metrics:
                    line += f" vsS={metrics['eval/win_vs_latest_snapshot']:.3f}"
            print(line, flush=True)

        # Checkpointing --------------------------------------------------------
        if args.save_every > 0 and ((it + 1) % args.save_every == 0 or (num_iters > 0 and it == num_iters - 1)):
            payload = snapshot_payload(it)
            payload["optimizer"] = optimizer.state_dict()
            torch.save(payload, ckpt_dir / "latest.pt")
            torch.save(payload, ckpt_dir / f"it_{it + 1:06d}.pt")
            cks = sorted(ckpt_dir.glob("it_*.pt"))
            for old in cks[:-3]:
                try:
                    old.unlink()
                except OSError:
                    pass

        it += 1

    if stop_requested["flag"]:
        print(f"stop requested: saving checkpoint at iteration {it - 1}", flush=True)
    payload = snapshot_payload(max(0, it - 1))
    payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, ckpt_dir / "latest.pt")
    if tracker is not None:
        tracker.finish()
    print(f"done: {it} iterations, {total_decisions} decisions", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
