"""briscola_vec: fast, vectorized 2-player Briscola simulator for RL and beyond.

Main entry points
-----------------
* :class:`VecBriscola` -- batched NumPy environment driven by a Rust CPU core.
* :class:`TorchBriscola` -- CUDA/GPU twin of ``VecBriscola``: device-resident
  state and torch tensor outputs (requires torch and a CUDA toolkit).
* :class:`SelfPlayEnv` -- two-policy batched self-play rollout driver.
* :class:`BriscolaGymEnv` -- single-agent Gymnasium wrapper (seat 0).
* :class:`Game` -- imperative single-game facade for non-RL use (bots, web
  backends, analysis, replays, JSON persistence).
* :func:`sample_games` -- one-shot Rust fast path for bulk random/greedy games.
"""

from .cards import (
    NUM_CARDS,
    NUM_SUITS,
    RANK_NAMES,
    SUITS,
    TOTAL_POINTS,
    Card,
    card_name,
    card_points,
    card_strength,
    card_suit,
    parse_card,
)
from .game import Event, Game, Position
from .gym_env import GYM_ENV_ID, BriscolaGymEnv, register_gymnasium_envs
from .obs import LAYOUT, OBS_DIM, OBS_VERSION, describe_layout, layout_dict
from .pettingzoo_env import BriscolaAECEnv
from .policies import GreedyPolicy, RandomPolicy, greedy_from_obs
from .selfplay import SelfPlayEnv, Trajectory
from .cuda_env import TorchBriscola, TorchStep
from .vec_env import (
    DENSE_REWARD_MODES,
    REWARD_MODES,
    TERMINAL_REWARD_MODES,
    EngineStep,
    Step,
    VecBriscola,
    sample_games,
)

__version__ = "1.0.0"

__all__ = [
    "VecBriscola",
    "TorchBriscola",
    "TorchStep",
    "Step",
    "EngineStep",
    "SelfPlayEnv",
    "Trajectory",
    "BriscolaGymEnv",
    "BriscolaAECEnv",
    "GYM_ENV_ID",
    "register_gymnasium_envs",
    "REWARD_MODES",
    "TERMINAL_REWARD_MODES",
    "DENSE_REWARD_MODES",
    "Game",
    "Position",
    "Event",
    "Card",
    "RandomPolicy",
    "GreedyPolicy",
    "greedy_from_obs",
    "sample_games",
    "OBS_DIM",
    "OBS_VERSION",
    "LAYOUT",
    "describe_layout",
    "layout_dict",
    "NUM_CARDS",
    "NUM_SUITS",
    "SUITS",
    "RANK_NAMES",
    "TOTAL_POINTS",
    "card_name",
    "card_points",
    "card_strength",
    "card_suit",
    "parse_card",
]
