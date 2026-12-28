"""Single-agent Gymnasium wrapper: the learning agent is seat 0.

The opponent (seat 1) is configured with ``opponent="random"``,
``opponent="greedy"`` or a callable ``opponent(obs, mask) -> int`` that
receives seat 1's own policy observation (``obs`` float32[obs_dim], ``mask``
bool[40]) and returns a legal card id. The opponent's moves are played inside
``reset`` / ``step`` so the agent only ever sees its own decision points.

``gymnasium`` is an optional dependency: without it the class still works as
a duck-typed environment (the 5-tuple Gymnasium API is used either way).
"""

from __future__ import annotations

import operator
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np

from .obs import NUM_CARDS, OBS_DIM
from .policies import greedy_from_obs
from .vec_env import REWARD_MODES, Step, VecBriscola

try:  # optional dependency
    import gymnasium as _gym
    from gymnasium import spaces as _spaces

    _GymBase: type = _gym.Env
except Exception:  # pragma: no cover - exercised only when gymnasium is absent
    _gym = None
    _spaces = None
    _GymBase = object

Opponent = Union[str, Callable[[np.ndarray, np.ndarray], int]]


class BriscolaGymEnv(_GymBase):
    """Gymnasium-style single-agent Briscola environment (agent = seat 0).

    Parameters
    ----------
    opponent : {"random", "greedy"} or callable
        Seat 1's policy. A callable receives ``(obs, mask)`` from seat 1's
        perspective and returns a card id.
    seed : int
        Seed of the first game. ``reset(seed=s)`` deals the game with seed
        ``s`` (and re-seeds the built-in random opponent deterministically);
        ``reset()`` without a seed advances an internal seed counter.
    reward : {"win", "margin", "trick_points", "trick_margin"}
        Reward mode (same as ``VecBriscola``). With the terminal modes the
        reward of ``step`` is the terminal reward on the final step and zero
        before; with the dense modes it is the sum of the agent's per-trick
        rewards earned during that ``step`` (its own and the opponent's
        auto-played moves). Total episode reward equals ``+1/0/-1`` (win),
        margin (margin), own points/120 (trick_points) or margin (trick_margin).
    render_mode : {None, "ansi", "human"}
        ``"ansi"`` makes ``render()`` return text, ``"human"`` prints it.

    Notes
    -----
    * ``action_mask()`` returns the bool[40] legal-card mask for the agent
      (all False when it is not the agent's turn or the game is over). The
      same mask is in ``info["mask"]`` of ``reset`` / ``step``.
    * The observation is always from the agent's (seat 0) perspective.
    * ``step`` returns ``(obs, reward, terminated, truncated, info)`` with
      ``truncated`` always False. Calling ``step`` after ``terminated`` raises
      ``RuntimeError``; call ``reset()``.
    * Illegal actions raise ``ValueError`` (the game state is left unchanged).
    """

    metadata = {"render_modes": ["ansi", "human"], "name": "BriscolaVec-v0"}

    def __init__(
        self,
        opponent: Opponent = "random",
        seed: int = 0,
        reward: str = "win",
        render_mode: Optional[str] = None,
    ) -> None:
        if reward not in REWARD_MODES:
            raise ValueError(
                f"reward must be one of {', '.join(map(repr, REWARD_MODES))}, got {reward!r}"
            )
        if render_mode not in (None, "ansi", "human"):
            raise ValueError(
                f"render_mode must be None, 'ansi' or 'human', got {render_mode!r}"
            )
        if isinstance(seed, bool):
            raise ValueError("seed must be an integer in [0, 2**64)")
        try:
            s = operator.index(seed)
        except TypeError:
            raise ValueError("seed must be an integer in [0, 2**64)") from None
        if not (0 <= s < (1 << 64)):
            raise ValueError("seed must be an integer in [0, 2**64)")
        if isinstance(opponent, str):
            if opponent not in ("random", "greedy"):
                raise ValueError(
                    f"opponent must be 'random', 'greedy' or a callable, got {opponent!r}"
                )
        elif not callable(opponent):
            raise ValueError(
                f"opponent must be 'random', 'greedy' or a callable, got {opponent!r}"
            )
        super().__init__()
        self.render_mode = render_mode
        self._opponent = opponent
        self._reward_mode = reward
        self._next_seed = s
        self._seed = s
        self._vec = VecBriscola(1, seed=s, reward=reward, auto_reset=False)
        self._opp_rng = np.random.default_rng(s)
        self._state: Optional[Step] = None
        self._game_over = True
        self._action_mask = np.zeros(NUM_CARDS, dtype=bool)
        self._one = np.empty(1, dtype=np.int64)
        if _spaces is not None:
            self.observation_space = _spaces.Box(
                low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
            )
            self.action_space = _spaces.Discrete(NUM_CARDS)

    # -- helpers ---------------------------------------------------------------
    def _opponent_action(self, obs1: np.ndarray, mask1: np.ndarray) -> int:
        opp = self._opponent
        if callable(opp):
            a = int(opp(obs1, mask1))
            if not (0 <= a < NUM_CARDS) or not bool(mask1[a]):
                raise ValueError(
                    f"opponent returned illegal action {a}; legal cards: "
                    f"{np.flatnonzero(mask1).tolist()}"
                )
            return a
        if opp == "greedy":
            return int(greedy_from_obs(obs1, mask1))
        scores = self._opp_rng.random(NUM_CARDS)
        scores[~mask1] = -1.0
        return int(scores.argmax())

    def _advance_opponent(self, step: Step) -> Step:
        while not bool(step.done[0]) and int(step.next_seat[0]) == 1:
            a = self._opponent_action(step.obs[0], step.mask[0])
            self._one[0] = a
            step = self._vec.step(self._one)
        return step

    def _sync_mask(self) -> None:
        st = self._state
        if (
            st is not None
            and not bool(st.done[0])
            and int(st.next_seat[0]) == 0
        ):
            self._action_mask = st.mask[0].copy()
        else:
            self._action_mask = np.zeros(NUM_CARDS, dtype=bool)

    @staticmethod
    def _info_from(step: Step, mask: np.ndarray) -> Dict[str, Any]:
        pts = (int(step.points[0, 0]), int(step.points[0, 1]))
        done = bool(step.done[0])
        if done:
            result: Optional[int] = 0 if pts[0] > pts[1] else (1 if pts[1] > pts[0] else 2)
        else:
            result = None
        return {
            "mask": mask.copy(),
            "next_seat": int(step.next_seat[0]),
            "points": pts,
            "trick_winner": int(step.trick_winner[0]),
            "result": result,
        }

    # -- Gymnasium API ------------------------------------------------------------
    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Deal a new game and return the agent's first observation and info."""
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
        if _gym is not None:
            # Keeps Gymnasium's own np_random bookkeeping (used by check_env) happy.
            super().reset(seed=s)
        self._seed = s
        self._next_seed = (s + 1) % (1 << 64)
        self._opp_rng = np.random.default_rng(s)
        step = self._vec.reset([s])
        step = self._advance_opponent(step)
        self._state = step
        self._game_over = False
        self._sync_mask()
        return step.obs[0].copy(), self._info_from(step, self._action_mask)

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Play the agent's card, auto-play the opponent, return the 5-tuple."""
        if self._state is None:
            raise RuntimeError("call reset() before step()")
        if self._game_over:
            raise RuntimeError("the game is over; call reset() to start a new game")
        if isinstance(action, (bool, np.bool_)):
            raise ValueError(f"action must be a card id in 0..39, got {action!r}")
        try:
            a = operator.index(action)
        except TypeError:
            raise ValueError(f"action must be a card id in 0..39, got {action!r}") from None
        mask = self._state.mask[0]
        if not (0 <= a < NUM_CARDS) or not bool(mask[a]):
            legal = np.flatnonzero(mask).tolist()
            raise ValueError(
                f"illegal action {a} for env 0: card is not in the agent's hand "
                f"(legal cards: {legal})"
            )
        self._one[0] = a
        step = self._vec.step(self._one)
        reward = float(step.rewards[0, 0])
        while not bool(step.done[0]) and int(step.next_seat[0]) == 1:
            a_opp = self._opponent_action(step.obs[0], step.mask[0])
            self._one[0] = a_opp
            step = self._vec.step(self._one)
            reward += float(step.rewards[0, 0])
        terminated = bool(step.done[0])
        self._state = step
        self._game_over = terminated
        self._sync_mask()
        return step.obs[0].copy(), reward, terminated, False, self._info_from(step, self._action_mask)

    def action_mask(self) -> np.ndarray:
        """bool[40] mask of the agent's legal cards (all False if not its turn)."""
        return self._action_mask.copy()

    def render(self) -> Optional[str]:
        """Plain-text board of the underlying game (full information)."""
        if self._state is None:
            return None
        text = self._vec.render(0)
        if self.render_mode == "human":
            print(text)
            return None
        return text

    def close(self) -> None:
        pass


#: Gymnasium environment id under which ``BriscolaGymEnv`` is registered when
#: gymnasium is installed and this package is imported. The version suffix is
#: the Gymnasium convention: bump it (``-v1``, ...) if the environment's
#: observation, action space, reward semantics or episode behaviour change.
GYM_ENV_ID = "BriscolaVec-v0"


def register_gymnasium_envs() -> bool:
    """Register :data:`GYM_ENV_ID` with Gymnasium (no-op without gymnasium)."""
    if _gym is None:
        return False
    try:
        from gymnasium.envs.registration import register, registry

        if GYM_ENV_ID not in registry:
            register(id=GYM_ENV_ID, entry_point="briscola_vec.gym_env:BriscolaGymEnv")
        return True
    except Exception:  # pragma: no cover - defensive against gymnasium changes
        return False


register_gymnasium_envs()
