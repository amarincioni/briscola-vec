"""Optional PettingZoo AEC wrapper around a one-slot ``VecBriscola``.

Requires the ``pettingzoo`` extra (``pip install 'briscola-vec[pettingzoo]'``).
Two agents, ``"seat_0"`` and ``"seat_1"``. ``observe(agent)`` returns the
policy observation from that agent's perspective when it is that agent's turn
to act, and an all-zero vector otherwise (no hidden-information leakage).
The legal-action mask is in ``infos[agent]["action_mask"]`` for the acting
agent. Rewards follow the configured ``reward`` mode: terminal rewards
(``"win"`` / ``"margin"``) are delivered on the final step only, while the
dense modes (``"trick_points"`` / ``"trick_margin"``) pay out on every step
that completes a trick.
"""

from __future__ import annotations

import operator
from typing import Any, Dict, List, Optional

import numpy as np

from .obs import NUM_CARDS, OBS_DIM
from .vec_env import REWARD_MODES, VecBriscola

try:  # optional dependency
    from pettingzoo import AECEnv

    _AECBase: type = AECEnv
    _HAVE_PETTINGZOO = True
except Exception:  # pragma: no cover - exercised only when pettingzoo is absent
    _AECBase = object
    _HAVE_PETTINGZOO = False

try:  # optional dependency (comes with pettingzoo)
    from gymnasium import spaces as _spaces
except Exception:  # pragma: no cover
    _spaces = None

AGENTS: List[str] = ["seat_0", "seat_1"]


class BriscolaAECEnv(_AECBase):
    """PettingZoo AEC environment for 2-player Briscola (full-state game)."""

    metadata = {
        "render_modes": ["ansi", "human"],
        "name": "briscola_vec_aec_v0",
        "is_parallelizable": False,
        "render_fps": 4,
    }

    def __init__(self, seed: int = 0, reward: str = "win", render_mode: Optional[str] = None) -> None:
        if not _HAVE_PETTINGZOO:
            raise ImportError(
                "BriscolaAECEnv requires pettingzoo; install it with "
                "pip install 'briscola-vec[pettingzoo]'"
            )
        if reward not in REWARD_MODES:
            raise ValueError(
                f"reward must be one of {', '.join(map(repr, REWARD_MODES))}, got {reward!r}"
            )
        if render_mode not in (None, "ansi", "human"):
            raise ValueError(f"render_mode must be None, 'ansi' or 'human', got {render_mode!r}")
        if isinstance(seed, bool):
            raise ValueError("seed must be an integer in [0, 2**64)")
        try:
            s = operator.index(seed)
        except TypeError:
            raise ValueError("seed must be an integer in [0, 2**64)") from None
        if not (0 <= s < (1 << 64)):
            raise ValueError("seed must be an integer in [0, 2**64)")
        super().__init__()
        self.render_mode = render_mode
        self._reward_mode = reward
        self._next_seed = s
        self._seed = s
        self._vec = VecBriscola(1, seed=s, reward=reward, auto_reset=False)
        self._step_state = None
        self._mask = np.zeros(NUM_CARDS, dtype=bool)
        self._one = np.empty(1, dtype=np.int64)

        self.possible_agents = list(AGENTS)
        self.agents = []
        self.agent_selection: Optional[str] = None
        self.rewards: Dict[str, float] = {}
        self._cumulative_rewards: Dict[str, float] = {}
        self.terminations: Dict[str, bool] = {}
        self.truncations: Dict[str, bool] = {}
        self.infos: Dict[str, Dict[str, Any]] = {}

        if _spaces is not None:
            self.observation_spaces = {
                a: _spaces.Box(low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
                for a in self.possible_agents
            }
            self.action_spaces = {
                a: _spaces.Discrete(NUM_CARDS) for a in self.possible_agents
            }
        else:  # pragma: no cover
            self.observation_spaces = {}
            self.action_spaces = {}

    # -- PettingZoo spaces -----------------------------------------------------
    def observation_space(self, agent: str):
        return self.observation_spaces[agent]

    def action_space(self, agent: str):
        return self.action_spaces[agent]

    # -- helpers ---------------------------------------------------------------
    def _current_seat(self) -> int:
        return 0 if self.agent_selection == "seat_0" else 1

    def _action_mask_for_selection(self) -> np.ndarray:
        st = self._step_state
        if (
            st is not None
            and not bool(st.done[0])
            and int(st.next_seat[0]) == self._current_seat()
        ):
            return st.mask[0].copy()
        return np.zeros(NUM_CARDS, dtype=bool)

    # -- PettingZoo AEC API ------------------------------------------------------
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> None:
        if seed is not None:
            if isinstance(seed, bool):
                raise ValueError("seed must be an integer in [0, 2**64)")
            try:
                s = operator.index(seed)
            except TypeError:
                raise ValueError("seed must be an integer in [0, 2**64)") from None
            if not (0 <= s < (1 << 64)):
                raise ValueError("seed must be an integer in [0, 2**64)")
        else:
            s = self._next_seed
        self._seed = s
        self._next_seed = (s + 1) % (1 << 64)

        self.agents = self.possible_agents[:]
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}

        step = self._vec.reset([s])
        self._step_state = step
        self.agent_selection = AGENTS[int(step.next_seat[0])]
        self._mask = self._action_mask_for_selection()
        self.infos[self.agent_selection] = {"action_mask": self._mask.astype(np.int8)}

    def observe(self, agent: str) -> np.ndarray:
        if agent not in self.possible_agents:
            raise ValueError(f"unknown agent {agent!r}")
        st = self._step_state
        if (
            st is not None
            and agent == self.agent_selection
            and not bool(st.done[0])
            and int(st.next_seat[0]) == AGENTS.index(agent)
        ):
            return st.obs[0].copy()
        return np.zeros(OBS_DIM, dtype=np.float32)

    def step(self, action: Any) -> None:
        if not self.agents:
            raise RuntimeError("episode is over; call reset()")
        agent = self.agent_selection
        assert agent is not None
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return
        st = self._step_state
        assert st is not None
        seat = self._current_seat()
        if action is None or isinstance(action, (bool, np.bool_)):
            raise ValueError(f"action must be a card id in 0..39, got {action!r}")
        try:
            a = operator.index(action)
        except TypeError:
            raise ValueError(f"action must be a card id in 0..39, got {action!r}") from None
        if not (0 <= a < NUM_CARDS) or not bool(st.mask[0, a]):
            legal = np.flatnonzero(st.mask[0]).tolist()
            raise ValueError(
                f"illegal action {a} for {agent}: card is not in hand (legal cards: {legal})"
            )
        self._one[0] = a
        step = self._vec.step(self._one)
        self._step_state = step
        self._clear_rewards()
        r0 = float(step.rewards[0, 0])
        r1 = float(step.rewards[0, 1])
        # Terminal modes: zero here unless done. Dense modes: per-trick payout.
        self.rewards[AGENTS[0]] = r0
        self.rewards[AGENTS[1]] = r1
        done = bool(step.done[0])
        if done:
            zero_mask = np.zeros(NUM_CARDS, dtype=np.int8)
            for ag in self.agents:
                self.terminations[ag] = True
                self.infos[ag] = {"action_mask": zero_mask.copy()}
            next_agent = AGENTS[1 - seat]
        else:
            nxt = int(step.next_seat[0])
            next_agent = AGENTS[nxt]
            self._mask = step.mask[0].copy()
            self.infos[next_agent] = {"action_mask": self._mask.astype(np.int8)}
        self._cumulative_rewards[agent] = 0.0
        self.agent_selection = next_agent
        self._accumulate_rewards()
        if self.render_mode == "human":
            self.render()

    def render(self) -> Optional[str]:
        if self._step_state is None:
            return None
        text = self._vec.render(0)
        if self.render_mode == "human":
            print(text)
            return None
        return text

    def close(self) -> None:
        pass


def env(seed: int = 0, reward: str = "win", render_mode: Optional[str] = None) -> BriscolaAECEnv:
    """Factory matching PettingZoo conventions: ``briscola_vec.pettingzoo_env.env()``."""
    return BriscolaAECEnv(seed=seed, reward=reward, render_mode=render_mode)
