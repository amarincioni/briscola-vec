# Briscola Arena — play against trained models (Web UI + API)

`arena/` is a small FastAPI server that exposes every checkpoint under
`runs/<run>/checkpoints/latest.pt` for human and programmatic play.

## Run it

```bash
cd /home/maranc/briscola-vec
.venv311/bin/python arena/server.py --host 0.0.0.0 --port 8000
# expose on your tailnet (same pattern as Trackio):
#   tailscale serve --bg --https=8444 http://127.0.0.1:8000
```

- Web UI: `http://127.0.0.1:8000/` (or `https://msi.anchovy-pumpkinseed.ts.net:8444/`)
- OpenAPI docs / Swagger: `http://127.0.0.1:8000/docs`
- Models auto-discovered from `runs/*/checkpoints/latest.pt` plus built-in
  `greedy` and `random` baselines. New checkpoints appear automatically as
  training runs save; checkpoints are reloaded when their mtime changes.
- Server runs model inference on CPU by default (`--device cpu`; use
  `--device cuda` if you want GPU inference). Sessions are in memory, single
  uvicorn process; no filesystem persistence of games (use `Game.to_dict()` if
  you need persistence). This is intended for a trusted tailnet/local network;
  there is no auth layer.

## REST API

All endpoints return JSON; CORS is open for external web UIs.

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | health check |
| `GET` | `/api/models` | `{models: [...], default: name}` |
| `POST` | `/api/games` | body `{model?, human_seat?: 0|1, seed?}` → create game (201) |
| `GET` | `/api/games/{id}` | current state |
| `POST` | `/api/games/{id}/move` | body `{card: 0..39 or "A of Spade"}`; applies your move, server auto-plays model turns, returns updated state |
| `POST` | `/api/games/{id}/resign` | resign (model wins) |
| `DELETE` | `/api/games/{id}` | delete session |
| `GET` | `/api/games` | list in-memory sessions |

Query parameter `include_obs=true|false` (default true) controls whether
`your_obs` is included.

### State object

```json
{
  "game_id": "...",
  "model": "ppo-league-resnet512-s1",
  "model_seat": 1,
  "human_seat": 0,
  "done": false,
  "your_turn": true,
  "outcome": null,              // "win" | "loss" | "tie" when done
  "scores": {"you": 0, "model": 0},
  "points": [0, 0],             // seat-indexed [seat0, seat1]
  "briscola": {"id": 28, "name": "...", "suit": "Spade", ...},
  "table_card": null,           // or card object
  "stock_count": 34,
  "trick_number": 1,
  "your_hand": [{"id": 0, "name": "A of Denari", ...}, ...],
  "opponent_hand_count": 3,
  "model_hand": null,           // revealed only after done
  "legal_moves": [...],         // when your_turn
  "legal_ids": [0, 13, 27],
  "seen": [12, 28],             // public seen card ids
  "your_obs": [ ... 171 floats ... ],  // exact briscola_vec policy obs, only when your_turn
  "obs_version": 1,
  "obs_dim": 171,
  "history": [
    {"ply": 1, "seat": 1, "actor": "model", "card": 23, "card_name": "...",
     "trick_winner": null, "trick_cards": null, "your_drawn": null, ...}
  ]
}
```

**Hidden-information guarantee:** your view never contains the opponent's hand
or stock order before the game ends; history redacts opponent drawn cards
(`your_drawn` is only the card *you* drew); `model_hand` is `null` until the
game is over; `your_obs` is the same leak-free observation used by training and
is only included on your own turn. `your_obs` is bit-exact with
`VecBriscola.observe()` (verified over full random games).

### curl example

```bash
BASE=http://127.0.0.1:8000
curl -s $BASE/api/models
curl -s -X POST $BASE/api/games -H 'content-type: application/json' \
  -d '{"model":"ppo-league-resnet512-s1","human_seat":0,"seed":42}'
curl -s -X POST $BASE/api/games/<GAME_ID>/move -H 'content-type: application/json' \
  -d '{"card": 12}'
```

## Python client / programmatic bots

`arena/client.py` is a dependency-free (stdlib transport) client and reference
bot CLI.

```python
from arena.client import ArenaClient, checkpoint_policy, greedy_policy

client = ArenaClient("http://127.0.0.1:8000")
print(client.list_models())

# 1) Simple greedy baseline
state = client.play_game(model="ppo-league-resnet512-s1", human_seat=0,
                         policy=greedy_policy())
print(state["outcome"], state["scores"])

# 2) Your own local checkpoint (never uploaded; uses your_obs + legal_ids)
my_policy = checkpoint_policy("runs/my-model/checkpoints/latest.pt", device="cpu")
state = client.play_game(model="ppo-league-resnet512-s1", human_seat=1,
                         policy=my_policy)

# 3) Any callable: policy(state) -> card id or card name
def my_bot(state):
    return state["legal_ids"][0]   # replace with your model's decision
state = client.play_game(model="ppo-league-resnet512-s1", policy=my_bot)
```

CLI bot matches (100 games alternating seats, prints win rate / mean margin):

```bash
# greedy bot against a trained checkpoint
.venv311/bin/python arena/client.py --model ppo-league-resnet512-s1 \
    --policy greedy --games 100

# your own local checkpoint against a server-hosted model
.venv311/bin/python arena/client.py --model ppo-league-resnet512-s1 \
    --policy checkpoint --checkpoint runs/other/checkpoints/latest.pt --games 100
```

For models trained with `briscola_vec` Gymnasium/PettingZoo wrappers, wrap the
remote state as an environment: `your_obs` is the 171-float observation and
`legal_ids`/`legal_moves` give the masked legal actions. The server always
auto-advances the opponent's turns, so one `move` call is one of your decisions.

## Web UI

`arena/static/index.html` is a self-contained mobile-friendly page (no external
assets): pick a checkpoint and seat, click cards in your hand, see the
briscola/table/scores/stock, public history, and the model's hand revealed at
game end. To plug a different web UI, point it at the REST API above; CORS is
enabled and the OpenAPI schema is at `/docs` and `/openapi.json`.

## Files

- `arena/server.py` — FastAPI app, sessions, sanitized state, static hosting.
- `arena/policies.py` — exact observation encoder, agents, checkpoint loader,
  model discovery.
- `arena/client.py` — Python HTTP client, example policies, bot-match CLI.
- `arena/static/index.html` — reference web UI.
