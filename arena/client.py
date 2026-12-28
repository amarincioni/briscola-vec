#!/usr/bin/env python3
"""Python client / reference bot for the Briscola Arena HTTP API.

Uses only the standard library for the HTTP transport. Two ways to use it:

1. Programmatic:
   ```python
   from arena.client import ArenaClient, checkpoint_policy
   c = ArenaClient("http://127.0.0.1:8000")
   state = c.play_game(model="ppo-league-resnet512-s1",
                       policy=checkpoint_policy("runs/my-model/checkpoints/latest.pt"))
   print(state["outcome"])  # win / loss / tie
   ```
   A policy is any callable ``policy(state) -> card_id_or_name``. When it is
   your turn, ``state`` contains ``your_obs`` (the exact 171-float observation)
   and ``legal_ids``/``legal_moves``; any briscola_vec Gymnasium/PettingZoo
   policy can be wrapped trivially.

2. CLI bot match:
   ```
   .venv311/bin/python arena/client.py --url http://127.0.0.1:8000 \
       --model ppo-league-resnet512-s1 --policy greedy --games 100
   .venv311/bin/python arena/client.py --model ppo-league-resnet512-s1 \
       --policy checkpoint --checkpoint runs/other/checkpoints/latest.pt --games 100
   ```
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class ArenaError(RuntimeError):
    def __init__(self, status: int, detail: Any):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class ArenaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, payload: Any = None,
                 query: dict[str, Any] | None = None) -> Any:
        url = self.base_url + path
        if query:
            q = {k: str(v).lower() if isinstance(v, bool) else str(v)
                 for k, v in query.items() if v is not None}
            if q:
                url += "?" + urllib.parse.urlencode(q)
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
                if resp.status == 204 or not raw:
                    return None
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                body = json.loads(exc.read().decode("utf-8"))
                detail = body.get("detail", body)
            except Exception:
                detail = exc.reason
            raise ArenaError(exc.code, detail) from None

    # -- endpoints -----------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/api/health")

    def list_models(self) -> dict[str, Any]:
        return self._request("GET", "/api/models")

    def new_game(self, model: str | None = None, human_seat: int = 0,
                 seed: int | None = None, include_obs: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {"human_seat": human_seat}
        if model is not None:
            payload["model"] = model
        if seed is not None:
            payload["seed"] = seed
        return self._request("POST", "/api/games", payload, {"include_obs": include_obs})

    def get_game(self, game_id: str, include_obs: bool = True) -> dict[str, Any]:
        return self._request("GET", f"/api/games/{game_id}", query={"include_obs": include_obs})

    def move(self, game_id: str, card: int | str, include_obs: bool = True) -> dict[str, Any]:
        return self._request("POST", f"/api/games/{game_id}/move", {"card": card},
                             {"include_obs": include_obs})

    def resign(self, game_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/games/{game_id}/resign")

    def delete_game(self, game_id: str) -> None:
        self._request("DELETE", f"/api/games/{game_id}")

    # -- convenience ---------------------------------------------------------
    def play_game(
        self,
        model: str | None = None,
        human_seat: int = 0,
        seed: int | None = None,
        policy: Callable[[dict[str, Any]], int | str] | None = None,
        delete_after: bool = True,
    ) -> dict[str, Any]:
        """Play one complete game with ``policy(state)`` and return final state."""
        resp = self.new_game(model=model, human_seat=human_seat, seed=seed, include_obs=True)
        game_id = resp["game_id"]
        state = resp["state"]
        try:
            while not state["done"]:
                if not state["your_turn"]:
                    raise RuntimeError("server returned a non-terminal state out of your turn")
                card = policy(state) if policy is not None else random.choice(state["legal_ids"])
                resp = self.move(game_id, card, include_obs=True)
                state = resp["state"]
            return state
        finally:
            if delete_after and game_id:
                try:
                    self.delete_game(game_id)
                except Exception:
                    pass


# --------------------------------------------------------------------------- #
# Example policies
# --------------------------------------------------------------------------- #
def random_policy(seed: int | None = None) -> Callable[[dict[str, Any]], int]:
    rng = random.Random(seed)

    def policy(state: dict[str, Any]) -> int:
        return int(rng.choice(state["legal_ids"]))

    return policy


def greedy_policy() -> Callable[[dict[str, Any]], int]:
    """Greedy briscola_vec baseline using only the returned observation."""

    def policy(state: dict[str, Any]) -> int:
        import numpy as np
        from briscola_vec import greedy_from_obs

        obs = np.asarray(state["your_obs"], dtype=np.float32)
        mask = np.zeros(40, dtype=bool)
        mask[state["legal_ids"]] = True
        return int(greedy_from_obs(obs, mask))

    return policy


def checkpoint_policy(checkpoint: str, device: str = "cpu") -> Callable[[dict[str, Any]], int]:
    """Wrap a local briscola_vec PPO checkpoint as an arena policy.

    Uses the same ``your_obs``/legal mask protocol; your own model never has to
    be uploaded to the server.
    """
    from arena.policies import load_checkpoint_agent

    agent = load_checkpoint_agent(checkpoint, device=device)

    def policy(state: dict[str, Any]) -> int:
        import numpy as np

        obs = np.asarray(state["your_obs"], dtype=np.float32)
        mask = np.zeros(40, dtype=bool)
        mask[state["legal_ids"]] = True
        return int(agent.act(obs, mask))

    return policy


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default=None, help="remote opponent checkpoint name (default: newest)")
    p.add_argument("--policy", choices=["random", "greedy", "checkpoint"], default="greedy")
    p.add_argument("--checkpoint", default=None, help="local checkpoint for --policy checkpoint")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--human-seat", type=int, choices=[0, 1], default=None,
                   help="fixed seat; if omitted, alternates each game")
    args = p.parse_args()

    client = ArenaClient(args.url)
    models = client.list_models()
    print("models:", ", ".join(m["name"] for m in models["models"]))
    print("using opponent:", args.model or models["default"])

    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.policy == "checkpoint":
        if not args.checkpoint:
            raise SystemExit("--policy checkpoint requires --checkpoint")
        policy = checkpoint_policy(args.checkpoint, device=device)
    elif args.policy == "greedy":
        policy = greedy_policy()
    else:
        policy = random_policy(args.seed + 12345)

    wins = losses = ties = 0
    margins: list[int] = []
    for g in range(args.games):
        seat = args.human_seat if args.human_seat is not None else (g % 2)
        seed = args.seed + g if args.seed is not None else None
        state = client.play_game(model=args.model, human_seat=seat, seed=seed, policy=policy)
        outcome = state["outcome"]
        wins += outcome == "win"
        losses += outcome == "loss"
        ties += outcome == "tie"
        margins.append(state["scores"]["you"] - state["scores"]["model"])
    total = max(1, args.games)
    print(f"games={args.games} wins={wins} losses={losses} ties={ties} "
          f"win_rate={wins/total:.3f} mean_margin={sum(margins)/total:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
