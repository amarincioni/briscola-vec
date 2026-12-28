# Non-RL usage: the `Game` facade

The core engine is built for batched RL, but the same rules engine is a
perfectly good **single-game simulator** for bots, analysis scripts, hot-seat
play, telemetry/replay tooling, or a web/API backend. `briscola_vec.Game` is a
thin imperative facade over a one-slot `VecBriscola(auto_reset=False)` with
rich `Card` objects, an event log, plain-text rendering and JSON round-trips.
It adds no game logic of its own: every rule, deal and draw comes from the
same validated Rust engine (and is cross-checked against the reference in
`tests/test_wrappers.py`).

## Quick start

```python
from briscola_vec import Game

game = Game(seed=42)            # deals game 42
print(game.render())            # plain-text board (full information)
print(game.legal_moves)         # e.g. (Card('Q of Denari'), Card('5 of Coppe'), Card('Q of Bastoni'))

event = game.play("Q of Denari")   # accepts Card, card id, or names like "Q of Denari"
print(event)
# Event(ply=1, seat=1, card=Card('Q of Denari', id=3), trick_winner=None,
#       trick_cards=None, drawn=(None, None), points=(0, 0), next_seat=0,
#       done=False, result=None)

while not game.is_over:
    events = []
    if game.to_act == 0:
        # ... pick a move for seat 0, e.g. from game.legal_moves ...
        move = game.legal_moves[0]
    else:
        move = game.legal_moves[0]   # ... or ask an opponent ...
    event = game.play(move)

print(game.scores, game.winner)     # e.g. (61, 59) 0      (winner: 0, 1, or 2 for a 60-60 tie)
print(game.render())
```

`Game.play` raises `ValueError` (without changing the position) if the game is
over or the card is not in the acting seat's hand.

## API

### `Game(seed=0, reward="win")`

- `seed` — seed of the first game (`0 <= seed < 2**64`).
- `reward` — `"win"`, `"margin"`, `"trick_points"` or `"trick_margin"`
  (stored with the state, same meaning as in `VecBriscola`; see
  [rules.md](rules.md#rewards-decided-by-the-reward-option)). The facade itself
  does not use rewards; `Event.points` and `Event.trick_cards` give the
  per-trick points for custom scoring.
- `reset(seed=None) -> Position` — start a new game. `seed=None` uses the next
  seed of the stream (`seed + 1` after each game), so a `Game` is a
  deterministic sequence of games.
- `play(card) -> Event` — play a `Card`, a card id, or a name such as
  `"A of Spade"`, `"a di spade"`, `"asso di spade"`, `"3 coppe"`, `"Re Denari"`.
- Properties: `position -> Position`, `history -> list[Event]` (copy),
  `seed`, `next_seed`, `reward_mode`, `is_over`, `winner` (`None` while
  playing, `0`/`1`, or `2` for a tie), `scores -> (int, int)`, `to_act`,
  `legal_moves -> tuple[Card, ...]`, `legal_ids() -> list[int]`.
- `render() -> str` — plain-text board: briscola, trick number, stock count,
  score, table, both hands, and the last/current trick.
- `to_dict() -> dict` / `Game.from_dict(d) -> Game` — JSON-serializable full
  snapshot (position, history, seed stream, reward mode).

### `Position` (immutable snapshot)

| Attribute | Meaning |
|---|---|
| `hands` | `(tuple[Card, ...], tuple[Card, ...])` — both hands, ascending card id |
| `stock` | `tuple[Card, ...]` in draw order: `stock[0]` is drawn next, `stock[-1]` is the briscola |
| `briscola` | `Card` — the exposed briscola (trump) card |
| `table_card` | `Card` or `None` — leader's card, if a trick is open |
| `leader` | seat that led the current trick |
| `to_act` | seat to play next, `None` when done |
| `points` | `(int, int)` collected points |
| `tricks_done` | completed tricks (0..20) |
| `done`, `result` | `result` is `None` while playing, else `0`/`1`/`2` |
| `seen` | `tuple[Card, ...]` — publicly seen cards (briscola + played) |
| `stock_count`, `trick_number` (1..20), `legal_moves`, `legal_ids`, `winner` | derived properties |

`Position` is full-information (it contains both hands and the stock order).
For a real player or a UI, expose only the public parts: `table_card`,
`briscola`, your own hand, `points`, `stock_count`, `legal_moves`, `history`,
`render()` (if the UI is a spectator view).

### `Event` (one card play)

`ply` (1..40), `seat`, `card`, `trick_winner` (set iff this play completed a
trick), `trick_cards` (`(leader_card, follower_card)` for a completed trick),
`drawn` (cards drawn by seat 0 and seat 1 on this play, `None` if none),
`points` (running totals), `next_seat` (`None` at game end), `done`, `result`.
`Event.to_dict()` / `Event.from_dict()` are available for custom storage.

### `Card` and helpers (`briscola_vec.cards`)

`Card(id)` is an immutable dataclass with `id`, `suit_index`, `suit`, `rank`,
`strength` (0 = strongest), `points`, `name` (`"A of Spade"`),
`is_trump(briscola_suit)`, `Card.from_id(int)`, `Card.parse("asso di spade")`.
Helpers: `parse_card(text)`, `card_name(id)`, `card_points(id)`,
`card_strength(id)`, `card_suit(id)`, `cards_from_mask(mask)`,
`mask_from_cards(cards)`, plus `SUITS`, `RANK_NAMES`, `POINTS_BY_S`,
`TOTAL_POINTS`.

## JSON persistence, replays and web backends

`game.to_dict()` returns something like:

```json
{
  "version": 1,
  "seed": 3,
  "next_seed": 4,
  "reward": "win",
  "state": {
    "hands": [[2, 17, 26], [1, 12, 35]],
    "stock": [28, 7, 19, 33, 0, "..."],
    "briscola_card": 28,
    "table_card": null,
    "leader": 0,
    "points": [0, 0],
    "tricks_done": 0,
    "seen": 268435456,
    "last_trick_winner": 2,
    "game_counter": 0
  },
  "history": []
}
```

- `stock` is in **draw order** (next card first, briscola last).
- `seen` is a 40-bit mask of publicly seen cards; `last_trick_winner` is 2
  when no trick has been completed yet.
- `Game.from_dict(json.loads(s))` restores the exact position, the seed stream
  and the event history; continuing play in the restored game produces the
  same events, scores and winner as the original. The empty table is
  `table_card: null`; a finished game round-trips as well.

A stateless HTTP backend can therefore keep only the JSON snapshot per game,
validate a move with `game.legal_ids()`, apply it with `game.play(...)`, and
return the new snapshot plus the public view. The `history` list is a ready
replay log; `position.seen` gives the public card count for bots that track
card counting.

## What the facade is not

- It is not a network server or session manager; serialization and rules are
  provided, transport and auth are yours.
- It is not a hidden-information game server: `Game` and `Position` are
  full-information simulator objects. If players must not see each other's
  hands, send them a filtered public view yourself (or use the zero-leakage
  observation from `VecBriscola.observe()` for a policy).
- It does not draw graphics; `render()` is plain text only.
- It is single-threaded and single-game per `Game` object. For bulk simulation
  use `VecBriscola` or `sample_games`.
