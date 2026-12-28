#!/usr/bin/env python3
"""Briscola Arena: HTTP/Web UI server for playing against trained checkpoints.

Features
--------
* REST API (FastAPI, OpenAPI docs at /docs) for creating games, fetching state,
  playing moves, resigning and listing available models.
* Reference mobile-friendly web UI at ``/`` (static HTML/JS, no CDN).
* Per-game sessions held in memory; hidden information is never exposed:
  ``your_hand`` is your hand only, opponent hand is hidden until the game ends,
  opponent draw cards are redacted from history, and ``your_obs`` is the exact
  zero-leakage 171-float policy observation from ``briscola_vec``.
* Programmatic play: every response includes ``your_obs`` + ``legal_ids`` when
  it is your turn, so any briscola_vec policy/checkpoint can play over HTTP.
* Auto-discovers checkpoints under ``runs/<name>/checkpoints/latest.pt`` and
  also offers built-in ``greedy`` / ``random`` baselines.

Run from the repo root with the training venv:

    .venv311/bin/python arena/server.py --host 127.0.0.1 --port 8000
    # then expose on the tailnet like Trackio:
    #   tailscale serve --bg --https=8444 http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import os
import secrets
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from arena.policies import (  # noqa: E402
    GreedyAgent,
    ModelAgent,
    RandomAgent,
    card_dict,
    card_dict_or_none,
    discover_checkpoints,
    encode_obs,
    legal_mask,
    load_checkpoint_agent,
)
from briscola_vec import Game  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"


# --------------------------------------------------------------------------- #
# Runtime / model registry
# --------------------------------------------------------------------------- #
class ArenaRuntime:
    def __init__(self, models_dir: str | Path, device: str = "cpu"):
        self.models_dir = Path(models_dir)
        self.device = device
        self._lock = threading.RLock()
        self._agent_cache: dict[str, tuple[tuple[str, float], Any]] = {}
        self._meta_cache: dict[str, tuple[float, dict]] = {}

    def _checkpoints(self) -> list[dict[str, Any]]:
        # discover_checkpoints reads checkpoint metadata; cache by mtime to keep
        # /api/models cheap.
        out: list[dict[str, Any]] = []
        if not self.models_dir.exists():
            return out
        for latest in sorted(self.models_dir.glob("*/checkpoints/latest.pt")):
            name = latest.parent.parent.name
            try:
                st = latest.stat()
                cached = self._meta_cache.get(name)
                if cached and cached[0] == st.st_mtime:
                    meta = cached[1]
                else:
                    from arena.policies import read_checkpoint_meta

                    meta = read_checkpoint_meta(latest)
                    self._meta_cache[name] = (st.st_mtime, meta)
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
        out.sort(key=lambda m: m["mtime"], reverse=True)
        return out

    def list_models(self) -> dict[str, Any]:
        with self._lock:
            ckpts = self._checkpoints()
        entries = [
            {
                "name": c["name"],
                "type": "checkpoint",
                "iteration": c["iteration"],
                "reward": c["reward"],
                "arch": c["arch"],
                "critic_privileged": c["critic_privileged"],
                "canonicalize_suits": c["canonicalize_suits"],
                "updated": c["mtime"],
            }
            for c in ckpts
        ]
        entries.append({"name": "greedy", "type": "baseline"})
        entries.append({"name": "random", "type": "baseline"})
        default = next((e["name"] for e in entries if e["type"] == "checkpoint"), "greedy")
        return {"models": entries, "default": default}

    def default_model(self) -> str:
        ckpts = self._checkpoints()
        return ckpts[0]["name"] if ckpts else "greedy"

    def get_agent(self, name: str | None, seed: int | None = None):
        if name is None or name == "auto":
            name = self.default_model()
        with self._lock:
            if name == "greedy":
                return GreedyAgent(), "greedy"
            if name == "random":
                return RandomAgent(seed=seed), "random"
            ckpts = {c["name"]: c for c in self._checkpoints()}
            if name not in ckpts:
                raise KeyError(name)
            c = ckpts[name]
            key = (c["path"], c["mtime"])
            cached = self._agent_cache.get(name)
            if cached and cached[0] == key:
                return cached[1], name
            try:
                agent = load_checkpoint_agent(c["path"], device=self.device)
            except Exception as exc:  # retry once in case checkpoint was mid-write
                time.sleep(0.2)
                try:
                    agent = load_checkpoint_agent(c["path"], device=self.device)
                except Exception:
                    raise exc
            self._agent_cache[name] = (key, agent)
            return agent, name


# --------------------------------------------------------------------------- #
# Game sessions
# --------------------------------------------------------------------------- #
@dataclass
class GameSession:
    id: str
    game: Game
    model_name: str
    model_seat: int
    human_seat: int
    agent: Any
    seed: int
    created_at: float
    updated_at: float
    lock: threading.Lock = field(default_factory=threading.Lock)
    resigned: bool = False


def _event_public(ev: Any, human_seat: int) -> dict[str, Any]:
    """Sanitize an Event for the human player (never reveal opponent draws)."""
    your_drawn = ev.drawn[human_seat]
    return {
        "ply": int(ev.ply),
        "seat": int(ev.seat),
        "actor": "you" if int(ev.seat) == human_seat else "model",
        "card": int(ev.card.id),
        "card_name": ev.card.name,
        "trick_winner": None if ev.trick_winner is None else int(ev.trick_winner),
        "trick_cards": None
        if ev.trick_cards is None
        else [int(ev.trick_cards[0].id), int(ev.trick_cards[1].id)],
        "trick_cards_names": None
        if ev.trick_cards is None
        else [ev.trick_cards[0].name, ev.trick_cards[1].name],
        "your_drawn": None
        if your_drawn is None
        else {"id": int(your_drawn.id), "name": your_drawn.name},
        "points": [int(ev.points[0]), int(ev.points[1])],
        "next_seat": None if ev.next_seat is None else int(ev.next_seat),
        "done": bool(ev.done),
        "result": None if ev.result is None else int(ev.result),
    }


def _advance_model(session: GameSession) -> list[Any]:
    """Play model turns until it is the human's turn or the game is over."""
    events: list[Any] = []
    while (
        not session.resigned
        and not session.game.is_over
        and session.game.to_act == session.model_seat
    ):
        pos = session.game.position
        obs = encode_obs(pos, session.model_seat)
        mask = legal_mask(pos)
        action = session.agent.act(obs, mask)
        events.append(session.game.play(action))
    return events


def _state_dict(session: GameSession, include_obs: bool = True) -> dict[str, Any]:
    pos = session.game.position
    done = bool(pos.done or session.resigned)
    if session.resigned and not pos.done:
        winner_seat = session.model_seat
    else:
        winner_seat = pos.result
    if not done:
        outcome = None
    elif winner_seat == 2:
        outcome = "tie"
    elif winner_seat == session.human_seat:
        outcome = "win"
    else:
        outcome = "loss"
    your_turn = (not done) and (pos.to_act == session.human_seat)
    legal_moves = [card_dict(c) for c in pos.legal_moves] if your_turn else []
    obs = None
    if your_turn and include_obs and pos.to_act is not None:
        obs = [float(x) for x in encode_obs(pos, session.human_seat)]
    history = [_event_public(ev, session.human_seat) for ev in session.game.history]
    return {
        "game_id": session.id,
        "model": session.model_name,
        "model_seat": session.model_seat,
        "human_seat": session.human_seat,
        "seed": session.seed,
        "done": done,
        "your_turn": your_turn,
        "to_act": None if done else (None if pos.to_act is None else int(pos.to_act)),
        "outcome": outcome,
        "winner_seat": None if not done else (None if winner_seat is None else int(winner_seat)),
        "resigned": session.resigned,
        "points": [int(pos.points[0]), int(pos.points[1])],
        "scores": {
            "you": int(pos.points[session.human_seat]),
            "model": int(pos.points[session.model_seat]),
        },
        "briscola": card_dict(pos.briscola),
        "briscola_suit": int(pos.briscola.suit_index),
        "table_card": card_dict_or_none(pos.table_card),
        "leader": int(pos.leader),
        "stock_count": int(pos.stock_count),
        "trick_number": int(pos.trick_number),
        "tricks_done": int(pos.tricks_done),
        "your_hand": [card_dict(c) for c in pos.hands[session.human_seat]],
        "opponent_hand_count": int(len(pos.hands[session.model_seat])),
        "model_hand": [card_dict(c) for c in pos.hands[session.model_seat]]
        if done
        else None,
        "legal_moves": legal_moves,
        "legal_ids": [m["id"] for m in legal_moves],
        "seen": [int(c.id) for c in pos.seen],
        "your_obs": obs,
        "obs_version": 1,
        "obs_dim": 171,
        "history": history,
        "created_at": session.created_at,
        "updated_at": session.updated_at,
    }


# --------------------------------------------------------------------------- #
# FastAPI app
# --------------------------------------------------------------------------- #
class NewGameRequest(BaseModel):
    model: str | None = None
    human_seat: int = Field(default=0, ge=0, le=1)
    seed: int | None = None


class MoveRequest(BaseModel):
    card: int | str


def create_app(
    models_dir: str | Path | None = None,
    device: str = "cpu",
) -> FastAPI:
    if models_dir is None:
        models_dir = os.environ.get("ARENA_MODELS_DIR", str(ROOT / "runs"))
    runtime = ArenaRuntime(models_dir, device=device)
    sessions: dict[str, GameSession] = {}
    sessions_lock = threading.RLock()

    app = FastAPI(
        title="Briscola Arena",
        description="Play Briscola against trained checkpoints via REST or the web UI.",
        version="0.1.0",
    )
    app.state.runtime = runtime
    app.state.sessions = sessions
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_session(game_id: str) -> GameSession:
        with sessions_lock:
            s = sessions.get(game_id)
        if s is None:
            raise HTTPException(status_code=404, detail=f"unknown game_id {game_id!r}")
        return s

    def _cleanup(max_age: float = 3600.0) -> None:
        now = time.time()
        with sessions_lock:
            stale = [
                gid
                for gid, s in sessions.items()
                if now - s.updated_at > max_age
            ]
            for gid in stale:
                sessions.pop(gid, None)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": "briscola-arena", "time": time.time()}

    @app.get("/api/models")
    def models() -> dict[str, Any]:
        return runtime.list_models()

    @app.post("/api/games", status_code=201)
    def new_game(
        req: NewGameRequest,
        include_obs: bool = Query(default=True),
    ) -> dict[str, Any]:
        _cleanup()
        if req.seed is not None:
            if req.seed < 0 or req.seed >= (1 << 64):
                raise HTTPException(status_code=400, detail="seed must be in [0, 2**64)")
            seed = int(req.seed)
        else:
            seed = secrets.randbits(63)
        try:
            agent, name = runtime.get_agent(req.model, seed=seed)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown model {req.model!r}")
        game = Game(seed=seed)
        game_id = secrets.token_urlsafe(12)
        now = time.time()
        session = GameSession(
            id=game_id,
            game=game,
            model_name=name,
            model_seat=1 - req.human_seat,
            human_seat=req.human_seat,
            agent=agent,
            seed=seed,
            created_at=now,
            updated_at=now,
        )
        model_events = _advance_model(session)
        with sessions_lock:
            sessions[game_id] = session
        return {
            "game_id": game_id,
            "model_events": [_event_public(ev, session.human_seat) for ev in model_events],
            "state": _state_dict(session, include_obs=include_obs),
        }

    @app.get("/api/games")
    def list_games() -> dict[str, Any]:
        with sessions_lock:
            items = [
                {
                    "game_id": s.id,
                    "model": s.model_name,
                    "done": bool(s.game.is_over or s.resigned),
                    "created_at": s.created_at,
                    "updated_at": s.updated_at,
                }
                for s in sessions.values()
            ]
        return {"games": items}

    @app.get("/api/games/{game_id}")
    def get_game(
        game_id: str,
        include_obs: bool = Query(default=True),
    ) -> dict[str, Any]:
        session = _get_session(game_id)
        with session.lock:
            return {"game_id": game_id, "state": _state_dict(session, include_obs=include_obs)}

    @app.post("/api/games/{game_id}/move")
    def move(
        game_id: str,
        req: MoveRequest,
        include_obs: bool = Query(default=True),
    ) -> dict[str, Any]:
        session = _get_session(game_id)
        with session.lock:
            if session.resigned or session.game.is_over:
                raise HTTPException(status_code=409, detail="game is over")
            if session.game.to_act != session.human_seat:
                raise HTTPException(status_code=409, detail="not your turn")
            try:
                human_event = session.game.play(req.card)
            except (ValueError, TypeError) as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            model_events = _advance_model(session)
            session.updated_at = time.time()
            return {
                "game_id": game_id,
                "human_event": _event_public(human_event, session.human_seat),
                "model_events": [_event_public(ev, session.human_seat) for ev in model_events],
                "state": _state_dict(session, include_obs=include_obs),
            }

    @app.post("/api/games/{game_id}/resign")
    def resign(game_id: str) -> dict[str, Any]:
        session = _get_session(game_id)
        with session.lock:
            if not session.game.is_over and not session.resigned:
                session.resigned = True
                session.updated_at = time.time()
            return {"game_id": game_id, "state": _state_dict(session)}

    @app.delete("/api/games/{game_id}", status_code=204)
    def delete_game(game_id: str) -> None:
        with sessions_lock:
            if game_id not in sessions:
                raise HTTPException(status_code=404, detail=f"unknown game_id {game_id!r}")
            sessions.pop(game_id, None)

    if STATIC_DIR.exists():
        app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
    return app


app = create_app()


def main() -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--models-dir", default=str(ROOT / "runs"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = parser.parse_args()
    device = "cuda" if args.device == "auto" and __import__("torch").cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    application = create_app(args.models_dir, device=device)
    uvicorn.run(application, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
