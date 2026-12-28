"""Single-game facade for non-RL use (bots, analysis, servers, hot-seat, UIs).

``Game`` is a thin, stateful wrapper around a one-slot ``VecBriscola`` with
``auto_reset=False``. It exposes a classic imperative API:

* ``Game(seed=...)`` deals a game; ``reset(seed=None)`` starts a new one.
* ``legal_moves`` / ``legal_ids()`` list the cards the side to move may play.
* ``play(card)`` plays a ``Card``, a card id, or a name like ``"A of Spade"``
  and returns an :class:`Event` describing the play (and the trick it may
  have completed).
* ``position`` is an immutable :class:`Position` snapshot with rich
  :class:`~briscola_vec.cards.Card` objects.
* ``render()`` returns a plain-text board; ``to_dict()`` / ``Game.from_dict()``
  round-trip through JSON for persistence, replays and web backends.

``Game`` is full-information by design (it is a simulator): the position
contains both hands and the stock. Do not hand ``position`` to a player in a
real game; expose only ``legal_moves``, the table, the briscola, the stock
count, the scores and the history.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .cards import (
    Card,
    CardLike,
    cards_from_mask,
    coerce_card,
    validate_card_id,
)
from .vec_env import REWARD_MODES, VecBriscola, _as_u64

STATE_VERSION = 1
_NONE_CARD = 40  # sentinel used by the engine for an empty table
_NONE_SEAT = 2


@dataclass(frozen=True)
class Position:
    """Immutable snapshot of a game (full information)."""

    hands: Tuple[Tuple[Card, ...], Tuple[Card, ...]]
    stock: Tuple[Card, ...]  # draw order: index 0 is drawn next; the last entry is the briscola
    briscola: Card
    table_card: Optional[Card]  # leader's card; None while leading a new trick
    leader: int  # leader of the current (or most recent) trick
    to_act: Optional[int]  # seat to play next; None when the game is over
    points: Tuple[int, int]
    tricks_done: int
    done: bool
    result: Optional[int]  # None while playing; 0/1 = winner seat; 2 = 60-60 tie
    seen: Tuple[Card, ...]  # publicly seen cards (briscola + all cards played)

    @property
    def stock_count(self) -> int:
        return len(self.stock)

    @property
    def trick_number(self) -> int:
        """Current trick number, 1..20 (20 once the game is over)."""
        return min(self.tricks_done, 19) + 1

    @property
    def legal_moves(self) -> Tuple[Card, ...]:
        if self.done or self.to_act is None:
            return ()
        return self.hands[self.to_act]

    @property
    def legal_ids(self) -> List[int]:
        return [c.id for c in self.legal_moves]

    @property
    def winner(self) -> Optional[int]:
        return self.result


@dataclass(frozen=True)
class Event:
    """One card play, as returned by :meth:`Game.play` and stored in history."""

    ply: int  # 1..40
    seat: int  # seat that played the card
    card: Card
    trick_winner: Optional[int]  # set iff this play completed a trick
    trick_cards: Optional[Tuple[Card, Card]]  # (leader's card, follower's card)
    drawn: Tuple[Optional[Card], Optional[Card]]  # cards drawn by seat 0 and seat 1 on this play
    points: Tuple[int, int]  # running totals after this play
    next_seat: Optional[int]  # seat to act next (None when the game ended)
    done: bool
    result: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ply": self.ply,
            "seat": self.seat,
            "card": self.card.id,
            "trick_winner": self.trick_winner,
            "trick_cards": None
            if self.trick_cards is None
            else [self.trick_cards[0].id, self.trick_cards[1].id],
            "drawn": [None if c is None else c.id for c in self.drawn],
            "points": [self.points[0], self.points[1]],
            "next_seat": self.next_seat,
            "done": self.done,
            "result": self.result,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Event":
        tc = data.get("trick_cards")
        dr = data.get("drawn", (None, None))
        return cls(
            ply=int(data["ply"]),
            seat=int(data["seat"]),
            card=Card(validate_card_id(data["card"])),
            trick_winner=None if data.get("trick_winner") is None else int(data["trick_winner"]),
            trick_cards=None
            if tc is None
            else (Card(validate_card_id(tc[0])), Card(validate_card_id(tc[1]))),
            drawn=(
                None if dr[0] is None else Card(validate_card_id(dr[0])),
                None if dr[1] is None else Card(validate_card_id(dr[1])),
            ),
            points=(int(data["points"][0]), int(data["points"][1])),
            next_seat=None if data.get("next_seat") is None else int(data["next_seat"]),
            done=bool(data["done"]),
            result=None if data.get("result") is None else int(data["result"]),
        )


class Game:
    """A single 2-player Briscola game with a simple imperative API.

    Parameters
    ----------
    seed : int
        Seed of the first game. ``reset()`` without arguments deals the next
        game with ``seed + 1``, so a ``Game`` is a deterministic stream of games.
    reward : {"win", "margin", "trick_points", "trick_margin"}
        Reward convention (same meaning as in ``VecBriscola``; stored with the
        game state and validated by the engine).
    """

    def __init__(self, seed: int = 0, reward: str = "win") -> None:
        if reward not in REWARD_MODES:
            raise ValueError(
                f"reward must be one of {', '.join(map(repr, REWARD_MODES))}, got {reward!r}"
            )
        self._seed0 = _as_u64(seed, "seed")
        self._next_seed = self._seed0
        self._reward = reward
        self._seed = self._seed0
        self._vec = VecBriscola(1, seed=self._seed0, reward=reward, auto_reset=False)
        self._history: List[Event] = []
        self._position: Position = self._empty_position()
        self.reset(self._seed0)

    # -- construction helpers ---------------------------------------------------
    @staticmethod
    def _empty_position() -> Position:
        return Position(
            hands=((), ()),
            stock=(),
            briscola=Card(0),
            table_card=None,
            leader=0,
            to_act=None,
            points=(0, 0),
            tricks_done=0,
            done=True,
            result=None,
            seen=(),
        )

    def _refresh(self) -> Position:
        fs = self._vec.full_state()
        hands = tuple(
            tuple(Card(int(c)) for c in np.flatnonzero(fs["hands"][0, seat]))
            for seat in (0, 1)
        )
        stock_len = int(fs["stock_len"][0])
        stock = tuple(Card(int(c)) for c in fs["stock_order"][0, :stock_len])
        table_raw = int(fs["table_card"][0])
        next_raw = int(fs["next_seat"][0])
        res_raw = int(fs["result"][0])
        ltw_raw = int(fs["last_trick_winner"][0])
        return Position(
            hands=(hands[0], hands[1]),
            stock=stock,
            briscola=Card(int(fs["briscola_card"][0])),
            table_card=None if table_raw == _NONE_CARD else Card(table_raw),
            leader=int(fs["leader"][0]),
            to_act=None if next_raw == _NONE_SEAT else next_raw,
            points=(int(fs["points"][0, 0]), int(fs["points"][0, 1])),
            tricks_done=int(fs["tricks_done"][0]),
            done=bool(fs["done"][0]),
            result=None if res_raw == 255 else res_raw,
            seen=cards_from_mask(int(fs["seen_mask"][0])),
        )

    # -- properties -------------------------------------------------------------
    @property
    def position(self) -> Position:
        """Current immutable position snapshot."""
        return self._position

    @property
    def history(self) -> List[Event]:
        """Copy of the events of the current game, in play order."""
        return list(self._history)

    @property
    def seed(self) -> int:
        """Seed of the current game."""
        return self._seed

    @property
    def next_seed(self) -> int:
        """Seed that ``reset()`` without arguments will use next."""
        return self._next_seed

    @property
    def reward_mode(self) -> str:
        return self._reward

    @property
    def is_over(self) -> bool:
        return self._position.done

    @property
    def winner(self) -> Optional[int]:
        """None while playing; 0 or 1 for the winning seat; 2 for a 60-60 tie."""
        return self._position.result

    @property
    def scores(self) -> Tuple[int, int]:
        return self._position.points

    @property
    def to_act(self) -> Optional[int]:
        return self._position.to_act

    @property
    def legal_moves(self) -> Tuple[Card, ...]:
        """Cards the seat to act may legally play (empty if the game is over)."""
        return self._position.legal_moves

    def legal_ids(self) -> List[int]:
        """Card ids the seat to act may legally play (empty if the game is over)."""
        return self._position.legal_ids

    # -- game flow ----------------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> Position:
        """Start a new game. ``seed=None`` uses the next seed of the stream."""
        if seed is None:
            s = self._next_seed
        else:
            s = _as_u64(seed, "seed")
        self._next_seed = (s + 1) % (1 << 64)
        self._seed = s
        self._vec.reset(seeds=[s])
        self._history = []
        self._position = self._refresh()
        return self._position

    def play(self, card: CardLike) -> Event:
        """Play a card for the seat to act and return the resulting event.

        ``card`` may be a :class:`Card`, a card id, or a description such as
        ``"A of Spade"``. Raises ValueError if the game is over or the card is
        not in the acting seat's hand.
        """
        pos = self._position
        if pos.done or pos.to_act is None:
            raise ValueError("the game is over; call reset() to start a new game")
        c = coerce_card(card)
        seat = pos.to_act
        if c.id not in pos.legal_ids:
            legal = ", ".join(str(x) for x in pos.legal_moves)
            raise ValueError(
                f"illegal move for seat {seat}: {c} is not in hand (legal moves: {legal})"
            )
        out = self._vec.step(np.array([c.id], dtype=np.int64))
        new_pos = self._refresh()
        tw_raw = int(out.trick_winner[0])
        trick_winner = None if tw_raw == _NONE_SEAT else tw_raw
        trick_cards: Optional[Tuple[Card, Card]] = None
        drawn: Tuple[Optional[Card], Optional[Card]] = (None, None)
        if trick_winner is not None:
            # This play was the follower's card and completed the trick.
            trick_cards = (pos.table_card, c)
            drawn_cards: List[Optional[Card]] = []
            for s in (0, 1):
                old_ids = {x.id for x in pos.hands[s]}
                fresh = [x for x in new_pos.hands[s] if x.id not in old_ids]
                drawn_cards.append(fresh[0] if fresh else None)
            drawn = (drawn_cards[0], drawn_cards[1])
        event = Event(
            ply=len(self._history) + 1,
            seat=seat,
            card=c,
            trick_winner=trick_winner,
            trick_cards=trick_cards,
            drawn=drawn,
            points=new_pos.points,
            next_seat=new_pos.to_act,
            done=new_pos.done,
            result=new_pos.result if new_pos.done else None,
        )
        self._position = new_pos
        self._history.append(event)
        return event

    # -- rendering and serialization ------------------------------------------------
    def render(self) -> str:
        """Plain-text board for the current position (full information)."""
        pos = self._position
        lines = [
            f"Briscola: {pos.briscola} (trumps: {pos.briscola.suit}) | "
            f"Trick {pos.trick_number}/20 | Stock: {pos.stock_count}",
            f"Score: seat 0 {pos.points[0]} - {pos.points[1]} seat 1",
        ]
        if pos.done:
            if pos.result == 0:
                lines.append("Result: seat 0 wins")
            elif pos.result == 1:
                lines.append("Result: seat 1 wins")
            else:
                lines.append("Result: tie 60-60")
        elif pos.table_card is None:
            lines.append(f"Table: (empty) -> seat {pos.to_act} to lead")
        else:
            lines.append(f"Table: {pos.table_card} -> seat {pos.to_act} to follow")
        for seat in (0, 1):
            tag = "to act" if pos.to_act == seat else "waiting"
            hand = ", ".join(str(c) for c in pos.hands[seat]) or "(empty)"
            lines.append(f"  seat {seat} [{tag}] ({len(pos.hands[seat])} cards): {hand}")
        if self._history:
            ev = self._history[-1]
            if ev.trick_winner is not None and ev.trick_cards is not None:
                led, fol = ev.trick_cards
                lines.append(
                    f"Last trick: {led} / {fol} -> seat {ev.trick_winner} "
                    f"(score {ev.points[0]}-{ev.points[1]})"
                )
            else:
                lines.append(f"Current trick led by seat {ev.seat}: {ev.card}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        pos = self._position
        return (
            f"Game(seed={self._seed}, to_act={pos.to_act}, scores={pos.points}, "
            f"done={pos.done})"
        )

    def to_dict(self) -> Dict[str, Any]:
        """JSON-serializable full snapshot (position, history, seeds)."""
        pos = self._position
        fs = self._vec.full_state()
        return {
            "version": STATE_VERSION,
            "seed": self._seed,
            "next_seed": self._next_seed,
            "reward": self._reward,
            "state": {
                "hands": [[c.id for c in pos.hands[0]], [c.id for c in pos.hands[1]]],
                "stock": [c.id for c in pos.stock],  # draw order (briscola last)
                "briscola_card": pos.briscola.id,
                "table_card": None if pos.table_card is None else pos.table_card.id,
                "leader": pos.leader,
                "points": [pos.points[0], pos.points[1]],
                "tricks_done": pos.tricks_done,
                "seen": int(fs["seen_mask"][0]),
                "last_trick_winner": int(fs["last_trick_winner"][0]),
                "game_counter": int(fs["game_counter"][0]),
            },
            "history": [e.to_dict() for e in self._history],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Game":
        """Rebuild a game (position, history, seed stream) from :meth:`to_dict`."""
        if not isinstance(data, dict):
            raise ValueError("game data must be a dict")
        try:
            if data.get("version") != STATE_VERSION:
                raise ValueError(
                    f"unsupported game state version {data.get('version')!r} "
                    f"(expected {STATE_VERSION})"
                )
            seed = _as_u64(data.get("seed", 0), "seed")
            next_seed = _as_u64(data.get("next_seed", seed), "next_seed")
            reward = data.get("reward", "win")
            if reward not in REWARD_MODES:
                raise ValueError(
                    f"reward must be one of {', '.join(map(repr, REWARD_MODES))}, got {reward!r}"
                )
            st = data["state"]
            if not isinstance(st, dict):
                raise ValueError("game data 'state' must be a dict")
            hands = st["hands"]
            if not isinstance(hands, (list, tuple)) or len(hands) != 2:
                raise ValueError("state 'hands' must be a pair of card lists")
            hand_masks = []
            for h in hands:
                if not isinstance(h, (list, tuple)) or len(h) > 3:
                    raise ValueError("each hand must be a list of at most 3 card ids")
                m = 0
                for c in h:
                    m |= 1 << validate_card_id(c)
                hand_masks.append(m)
            stock = [validate_card_id(c) for c in st["stock"]]
            briscola_card = validate_card_id(st["briscola_card"])
            table_card = st.get("table_card")
            table_raw = _NONE_CARD if table_card is None else validate_card_id(table_card)
            leader = int(st["leader"])
            points = st["points"]
            if len(points) != 2:
                raise ValueError("state 'points' must have two entries")
            points0, points1 = int(points[0]), int(points[1])
            tricks_done = int(st["tricks_done"])
            seen = st.get("seen")
            last_trick_winner = int(st.get("last_trick_winner", _NONE_SEAT))
            game_counter = int(st.get("game_counter", 0))
            history = [Event.from_dict(e) for e in data.get("history", [])]
        except KeyError as exc:
            raise ValueError(f"missing game data field {exc}") from None
        except (TypeError, IndexError) as exc:
            raise ValueError(f"malformed game data: {exc}") from None

        obj = cls(seed=seed, reward=reward)
        obj._vec.set_state(
            0,
            hand_masks[0],
            hand_masks[1],
            list(reversed(stock)),  # draw order -> stack layout (briscola at index 0)
            briscola_card,
            table_raw,
            leader,
            points0,
            points1,
            tricks_done,
            None if seen is None else int(seen),
            last_trick_winner,
            game_counter,
        )
        obj._seed = seed
        obj._next_seed = next_seed
        obj._history = history
        obj._position = obj._refresh()
        return obj
