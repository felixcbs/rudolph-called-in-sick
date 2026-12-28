# Present finder contract

This is the HTTP contract between the present-finder service and the BTP web app.
The BTP app talks only to this service. It never talks to Cyberwave.

The mock implements the same contract and plays the demo story without Cyberwave,
a VLM, or API keys. The real service uses the same endpoints, payloads, and
authentication, so the BTP app can switch from the mock to the real service
without code changes.

## Run the real service

```bash
python -m finder.service
```

Default bind: `http://127.0.0.1:8000`. Stop the mock first if it is already
using that port. The real service needs the Cyberwave and VLM variables from
`.env`. Search points on the real service are `tree`, `sofa`, and `fireplace`.
The real service reads `FINDER_API_TOKEN` from the environment and refuses to
start if the token is missing or equal to `local-dev-token`.

That one command checks the VLM with one image, starts the simulation, waits
until the robot is ready, and then serves the API. Ctrl+C stops the API and
the simulation.

Additional real-service variables:

| Variable | Default | Meaning |
|---|---|---|
| `FINDER_SIM_DURATION` | `1200` | Simulation duration in seconds |
| `FINDER_IDLE_STOP_S` | `600` | Stop the simulation after this many idle seconds |
| `FINDER_ALLOWED_ORIGINS` | empty | Comma-separated browser origins. No wildcard. |

Identical presents with the same box color and ribbon color at one search point
are merged into one item. Two identical presents at one point cannot be told
apart.

Machine-readable schema: [`docs/openapi.json`](openapi.json).

## Run the mock

```bash
python -m finder.mock
```

Default bind: `http://127.0.0.1:8000`.

Optional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `FINDER_API_TOKEN` | `local-dev-token` | Bearer token required on every request. The mock keeps this development default. |
| `FINDER_HOST` | `127.0.0.1` | Bind address |
| `FINDER_PORT` | `8000` | Bind port |
| `FINDER_HEARTBEAT_S` | `15` | SSE heartbeat interval in seconds |
| `FINDER_ALLOWED_ORIGINS` | empty | Comma-separated browser origins. No wildcard. |

No Cyberwave or VLM variables are required.

## Authentication

Every mission, command, event, and photo request needs:

```http
Authorization: Bearer <token>
```

A missing or wrong token returns `401`.

`GET /health` does not need a token.

Browser requests are allowed only from origins listed in
`FINDER_ALLOWED_ORIGINS`. A wildcard origin is rejected at startup.

The mock accepts `local-dev-token` when `FINDER_API_TOKEN` is unset. The real
service does not.

## Endpoints

### `GET /health`

No token. Returns the service state and no secrets:

```json
{"state": "ready"}
```

`state` is one of `preparing`, `ready`, `busy`, or `stopped`.

- `preparing`: the simulation is starting
- `ready`: the robot can accept a mission
- `busy`: a mission is running
- `stopped`: the simulation is not running

The mock returns `ready`.

### `POST /missions`

Start a mission.

Request:

```json
{"text": "Jarvis, find the presents"}
```

Response:

```json
{"mission_id": "<uuid>"}
```

If a mission is already running, the service returns `409` with
`A mission is already running. Wait until it finishes.` and does not send a
second robot command.

### `GET /missions/{id}`

Return the full current state. Use this after a reconnect, then resume the event
stream with `Last-Event-ID`.

Important fields:

- `status`: `preparing`, `running`, `waiting`, `halted`, `completed`, `cancelled`, `failed`
- `preparing` means the simulation is starting and the pose is not yet stable. The robot is not driving yet.
- `route`: current search-point order
- `items`: current item states
- `pending_question`: set while the service waits for an `answer`
- `last_seq`: latest event `seq`
- `outcome`: `completed`, `cancelled`, `failed`, or `null` while running

### `GET /missions/{id}/events`

Server-Sent Events stream.

Each event is:

```text
id: <seq>
event: <type>
data: <event envelope JSON>
```

Reconnect with header `Last-Event-ID: <seq>`. The stream then sends only events
with a greater `seq`.

If no event is ready, the stream sends a comment heartbeat every 15 seconds:

```text
: heartbeat
```

The stream ends after `mission_finished`.

### `POST /missions/{id}/commands`

```json
{
  "command_id": "<client-generated unique id>",
  "type": "hint" | "answer" | "halt" | "cancel",
  "payload": {}
}
```

| Type | Payload | Effect |
|---|---|---|
| `hint` | `{"text": "..."}` | May change the remaining search order |
| `answer` | `{"question_id": "...", "answer": "yes" or "no"}` | Answers the pending question |
| `halt` | `{}` | Stops the robot immediately. The mission stays open |
| `cancel` | `{}` | Cancels the mission |

A repeated `command_id` is accepted and has no second effect. The response then
has `"duplicate": true`.

An `answer` for an unknown `question_id` returns `409` with `Unknown question`.
An `answer` for a question that was already answered returns `409` with
`Question already answered`. The stored answer does not change.

### `GET /missions/{id}/photos/{photo_id}`

Returns a JPEG. Events contain only the relative URL, for example
`/missions/<id>/photos/tree_1`.

## Event envelope

```json
{
  "event_id": "<uuid>",
  "seq": 1,
  "mission_id": "<uuid>",
  "timestamp": "2026-12-26T13:01:58.062181Z",
  "type": "mission_started",
  "payload": {}
}
```

- `seq` starts at 1 and increases by 1 within a mission
- `timestamp` is UTC ISO 8601

| Type | Payload |
|---|---|
| `mission_started` | `expected_items`, `search_points` |
| `chat_message` | `text` |
| `route_changed` | `new_order`, `reason` |
| `waypoint_reached` | `search_point`, `inspected` |
| `item_updated` | `item_id`, `description`, `expected_qty`, `actual_qty`, `difference`, `status`, `location`, `confidence`, `photo_url`, `points_checked`, `points_total`, `user_decision` |
| `question` | `question_id`, `text`, `options` |
| `error` | `code`, `text`, `continues` |
| `mission_finished` | `summary`, `outcome` (`completed`, `cancelled`, `failed`) |

## Item states

`open`, `found`, `not_found`, `unknown`, `uncertain`.

- `not_found` is used only after every search point was inspected and the user
  confirmed it.
- If the VLM returns HTTP 403, HTTP 429, a timeout, or invalid JSON, the
  service sends an `error` event and `waypoint_reached` with `inspected` false.
  The search point is not inspected. Items are not marked empty or `not_found`
  from that failed look.
- If the simulation expires during a mission, the service sends an `error`
  event with code `simulation_expired`, then `mission_finished` with outcome
  `failed`.
- Every `item_updated` includes `points_checked` and `points_total`.
- `user_decision` is optional: `added`, `ignored`, `confirmed`, or `null`.
- Answer `yes` for an unlisted present sets `status` to `found`,
  `user_decision` to `added`, `expected_qty` 0, `actual_qty` 1, `difference` +1.
- Answer `no` keeps `status` `unknown` and sets `user_decision` to `ignored`.
- A confirmed shortage sets `status` `not_found` and `user_decision` `confirmed`.
- An unconfirmed shortage sets `status` `uncertain`.
- A question is sent only as a `question` event. The same text is not repeated
  as a `chat_message`. Question text follows the user language.
- Chat messages do not call an item missing before the user confirms it.
- The final summary lists added items separately from found expected items.

Expected demo items:

| item_id | Description |
|---|---|
| `red_gold` | Red box, gold ribbon |
| `blue_white` | Blue box, white ribbon |
| `green_red` | Green box, red ribbon |

Search points on the mock and the real service: `tree`, `sofa`, `fireplace`.

## Demo story

User text: `Jarvis, find the presents`.

1. The default route is `tree`, `sofa`, `fireplace`.
2. Hint `The blue one is near the fireplace.` changes the route to
   `fireplace`, `tree`, `sofa` and sends `route_changed` with a reason. The
   hint is treated as a user statement, not as a confirmed sighting.
3. At the tree the red box with gold ribbon is found.
4. At the sofa a yellow box with purple ribbon is seen. It is `unknown`. The
   service asks `add_yellow_purple`.
5. At the fireplace the blue box with white ribbon is found.
6. After every point is checked, `green_red` is still `open`. The service asks
   `confirm_green_red` before marking it `not_found`.
7. If the yellow present is added, its status becomes `found` with
   `user_decision` `added`. If it is ignored, status stays `unknown` with
   `user_decision` `ignored`.

Commands used in the example below:

```json
{"command_id": "hint-1", "type": "hint", "payload": {"text": "The blue one is near the fireplace."}}
{"command_id": "answer-yellow", "type": "answer", "payload": {"question_id": "add_yellow_purple", "answer": "yes"}}
{"command_id": "answer-green", "type": "answer", "payload": {"question_id": "confirm_green_red", "answer": "yes"}}
```

## Complete example event sequence

This sequence was recorded from a live mock run of the demo story above.
`event_id`, `mission_id`, and `timestamp` change on every run. `seq`, `type`,
and payload shape stay the same.

```json
[
  {
    "event_id": "12471ccd-c346-4729-98d7-a5151dd9e5c5",
    "seq": 1,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.397700Z",
    "type": "chat_message",
    "payload": {
      "text": "Preparing the simulation. Waiting until the pose is stable."
    }
  },
  {
    "event_id": "50090ac7-b359-4bd8-a30a-a1b41744d740",
    "seq": 2,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.460420Z",
    "type": "mission_started",
    "payload": {
      "expected_items": [
        {
          "item_id": "red_gold",
          "description": "Red box, gold ribbon",
          "expected_qty": 1
        },
        {
          "item_id": "blue_white",
          "description": "Blue box, white ribbon",
          "expected_qty": 1
        },
        {
          "item_id": "green_red",
          "description": "Green box, red ribbon",
          "expected_qty": 1
        }
      ],
      "search_points": [
        {
          "point_id": "tree",
          "name": "tree"
        },
        {
          "point_id": "sofa",
          "name": "sofa"
        },
        {
          "point_id": "fireplace",
          "name": "fireplace"
        }
      ]
    }
  },
  {
    "event_id": "3f708263-e021-42ee-80cd-8c164ba3ade5",
    "seq": 3,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.460453Z",
    "type": "item_updated",
    "payload": {
      "item_id": "red_gold",
      "description": "Red box, gold ribbon",
      "expected_qty": 1,
      "actual_qty": 0,
      "difference": -1,
      "status": "open",
      "location": null,
      "confidence": null,
      "photo_url": null,
      "points_checked": 0,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "0345231a-4d5a-4694-ade9-a24ab1cc2ee3",
    "seq": 4,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.460466Z",
    "type": "item_updated",
    "payload": {
      "item_id": "blue_white",
      "description": "Blue box, white ribbon",
      "expected_qty": 1,
      "actual_qty": 0,
      "difference": -1,
      "status": "open",
      "location": null,
      "confidence": null,
      "photo_url": null,
      "points_checked": 0,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "1fb5e2e3-1e87-4f7b-8418-63100df34739",
    "seq": 5,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.460475Z",
    "type": "item_updated",
    "payload": {
      "item_id": "green_red",
      "description": "Green box, red ribbon",
      "expected_qty": 1,
      "actual_qty": 0,
      "difference": -1,
      "status": "open",
      "location": null,
      "confidence": null,
      "photo_url": null,
      "points_checked": 0,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "c5fbd594-b760-4a24-8c93-9f6d9e6f34a3",
    "seq": 6,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.460492Z",
    "type": "route_changed",
    "payload": {
      "new_order": [
        "tree",
        "sofa",
        "fireplace"
      ],
      "reason": "Default search order."
    }
  },
  {
    "event_id": "8e9ae0e2-9535-4f64-9b66-5dfb60ba3b24",
    "seq": 7,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.460504Z",
    "type": "chat_message",
    "payload": {
      "text": "I will search the tree, then the sofa, then the fireplace."
    }
  },
  {
    "event_id": "471db82d-1794-4a3c-b05e-853471864da1",
    "seq": 8,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.460524Z",
    "type": "chat_message",
    "payload": {
      "text": "Going to the tree."
    }
  },
  {
    "event_id": "de11cef9-b73b-4bd0-881a-d2fcfef92e58",
    "seq": 9,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.482705Z",
    "type": "chat_message",
    "payload": {
      "text": "I am at the tree and looking around."
    }
  },
  {
    "event_id": "8319a774-10af-4247-b474-dbf0f807e208",
    "seq": 10,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.507205Z",
    "type": "item_updated",
    "payload": {
      "item_id": "red_gold",
      "description": "Red box, gold ribbon",
      "expected_qty": 1,
      "actual_qty": 1,
      "difference": 0,
      "status": "found",
      "location": "tree",
      "confidence": 0.93,
      "photo_url": "/missions/7c60de77-7fb3-4f72-a706-dc38c008f122/photos/tree_1",
      "points_checked": 0,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "a0aef028-a8ba-42df-9eaa-b2209f86dde9",
    "seq": 11,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.507231Z",
    "type": "chat_message",
    "payload": {
      "text": "Found Red box, gold ribbon at the tree."
    }
  },
  {
    "event_id": "1b24657a-24dd-4d0c-b9be-3858d31a2bf9",
    "seq": 12,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.518305Z",
    "type": "waypoint_reached",
    "payload": {
      "search_point": "tree",
      "inspected": true
    }
  },
  {
    "event_id": "d6ae3f64-0ae1-4e9c-8a2b-28035eb2643f",
    "seq": 13,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.518336Z",
    "type": "item_updated",
    "payload": {
      "item_id": "red_gold",
      "description": "Red box, gold ribbon",
      "expected_qty": 1,
      "actual_qty": 1,
      "difference": 0,
      "status": "found",
      "location": "tree",
      "confidence": 0.93,
      "photo_url": "/missions/7c60de77-7fb3-4f72-a706-dc38c008f122/photos/tree_1",
      "points_checked": 1,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "462018f5-c3b6-456c-be68-1ba3eef9b30b",
    "seq": 14,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.518352Z",
    "type": "item_updated",
    "payload": {
      "item_id": "blue_white",
      "description": "Blue box, white ribbon",
      "expected_qty": 1,
      "actual_qty": 0,
      "difference": -1,
      "status": "open",
      "location": null,
      "confidence": null,
      "photo_url": null,
      "points_checked": 1,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "d6578aab-be9e-40ed-be0f-57fc9cdc99c5",
    "seq": 15,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.518364Z",
    "type": "item_updated",
    "payload": {
      "item_id": "green_red",
      "description": "Green box, red ribbon",
      "expected_qty": 1,
      "actual_qty": 0,
      "difference": -1,
      "status": "open",
      "location": null,
      "confidence": null,
      "photo_url": null,
      "points_checked": 1,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "991e6a6d-bfa7-42e6-b119-ab2f79d344ed",
    "seq": 16,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.518389Z",
    "type": "chat_message",
    "payload": {
      "text": "Going to the sofa."
    }
  },
  {
    "event_id": "c3e3bf2a-044f-417c-ab00-07ab67313d42",
    "seq": 17,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.539885Z",
    "type": "chat_message",
    "payload": {
      "text": "I am at the sofa and looking around."
    }
  },
  {
    "event_id": "127bbe0f-a367-4b86-a485-2398d1653031",
    "seq": 18,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.561548Z",
    "type": "item_updated",
    "payload": {
      "item_id": "yellow_purple",
      "description": "Yellow box, purple ribbon",
      "expected_qty": 0,
      "actual_qty": 1,
      "difference": 1,
      "status": "unknown",
      "location": "sofa",
      "confidence": 0.88,
      "photo_url": "/missions/7c60de77-7fb3-4f72-a706-dc38c008f122/photos/sofa_1",
      "points_checked": 1,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "3d73cf76-a047-4a5e-bed7-f4fff936fdab",
    "seq": 19,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.561582Z",
    "type": "question",
    "payload": {
      "question_id": "add_yellow_purple",
      "text": "I found a Yellow box, purple ribbon at the sofa. It is not on the expected list. Should I add it?",
      "options": [
        "yes",
        "no"
      ]
    }
  },
  {
    "event_id": "892dbaff-808f-4e14-bbf3-48ddb7bfdc79",
    "seq": 20,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.612754Z",
    "type": "item_updated",
    "payload": {
      "item_id": "yellow_purple",
      "description": "Yellow box, purple ribbon",
      "expected_qty": 0,
      "actual_qty": 1,
      "difference": 1,
      "status": "found",
      "location": "sofa",
      "confidence": 0.88,
      "photo_url": "/missions/7c60de77-7fb3-4f72-a706-dc38c008f122/photos/sofa_1",
      "points_checked": 1,
      "points_total": 3,
      "user_decision": "added"
    }
  },
  {
    "event_id": "32ed8299-b948-4106-a894-df1cab6d9982",
    "seq": 21,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.612798Z",
    "type": "chat_message",
    "payload": {
      "text": "I added the Yellow box, purple ribbon."
    }
  },
  {
    "event_id": "d7534a32-6ba2-4da6-be6b-b3cd10e7b5c4",
    "seq": 22,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.623755Z",
    "type": "waypoint_reached",
    "payload": {
      "search_point": "sofa",
      "inspected": true
    }
  },
  {
    "event_id": "70fb6dcc-34a6-49f6-8219-993573054b3d",
    "seq": 23,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.623799Z",
    "type": "item_updated",
    "payload": {
      "item_id": "red_gold",
      "description": "Red box, gold ribbon",
      "expected_qty": 1,
      "actual_qty": 1,
      "difference": 0,
      "status": "found",
      "location": "tree",
      "confidence": 0.93,
      "photo_url": "/missions/7c60de77-7fb3-4f72-a706-dc38c008f122/photos/tree_1",
      "points_checked": 2,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "a5e50485-79b8-41db-b1c4-53e40a6f3d71",
    "seq": 24,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.623819Z",
    "type": "item_updated",
    "payload": {
      "item_id": "blue_white",
      "description": "Blue box, white ribbon",
      "expected_qty": 1,
      "actual_qty": 0,
      "difference": -1,
      "status": "open",
      "location": null,
      "confidence": null,
      "photo_url": null,
      "points_checked": 2,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "e68b6cc7-f1ae-4aec-8db4-7585f0290ac4",
    "seq": 25,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.623835Z",
    "type": "item_updated",
    "payload": {
      "item_id": "green_red",
      "description": "Green box, red ribbon",
      "expected_qty": 1,
      "actual_qty": 0,
      "difference": -1,
      "status": "open",
      "location": null,
      "confidence": null,
      "photo_url": null,
      "points_checked": 2,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "af1c9607-103d-4068-a809-1d06e13745db",
    "seq": 26,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.623850Z",
    "type": "item_updated",
    "payload": {
      "item_id": "yellow_purple",
      "description": "Yellow box, purple ribbon",
      "expected_qty": 0,
      "actual_qty": 1,
      "difference": 1,
      "status": "found",
      "location": "sofa",
      "confidence": 0.88,
      "photo_url": "/missions/7c60de77-7fb3-4f72-a706-dc38c008f122/photos/sofa_1",
      "points_checked": 2,
      "points_total": 3,
      "user_decision": "added"
    }
  },
  {
    "event_id": "de0a437c-6ec9-494d-8811-7c07bfc188c8",
    "seq": 27,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.623892Z",
    "type": "chat_message",
    "payload": {
      "text": "Going to the fireplace."
    }
  },
  {
    "event_id": "d1d02e75-6f5a-46ba-b566-4f35737767e9",
    "seq": 28,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.645989Z",
    "type": "chat_message",
    "payload": {
      "text": "I am at the fireplace and looking around."
    }
  },
  {
    "event_id": "477b1edf-30bc-4099-92b3-5a6e56c78d1c",
    "seq": 29,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.669305Z",
    "type": "item_updated",
    "payload": {
      "item_id": "blue_white",
      "description": "Blue box, white ribbon",
      "expected_qty": 1,
      "actual_qty": 1,
      "difference": 0,
      "status": "found",
      "location": "fireplace",
      "confidence": 0.91,
      "photo_url": "/missions/7c60de77-7fb3-4f72-a706-dc38c008f122/photos/fireplace_1",
      "points_checked": 2,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "2e4a1d33-4e0d-4949-afba-d3dd986d4235",
    "seq": 30,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.669369Z",
    "type": "chat_message",
    "payload": {
      "text": "Found Blue box, white ribbon at the fireplace."
    }
  },
  {
    "event_id": "06f0d898-6ff4-494d-a6c5-4ac114b59e75",
    "seq": 31,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.680120Z",
    "type": "waypoint_reached",
    "payload": {
      "search_point": "fireplace",
      "inspected": true
    }
  },
  {
    "event_id": "28ddb260-13ae-46b8-9e22-594d8444e546",
    "seq": 32,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.680178Z",
    "type": "item_updated",
    "payload": {
      "item_id": "red_gold",
      "description": "Red box, gold ribbon",
      "expected_qty": 1,
      "actual_qty": 1,
      "difference": 0,
      "status": "found",
      "location": "tree",
      "confidence": 0.93,
      "photo_url": "/missions/7c60de77-7fb3-4f72-a706-dc38c008f122/photos/tree_1",
      "points_checked": 3,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "d81cd46f-3064-422e-8411-9efa154968de",
    "seq": 33,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.680199Z",
    "type": "item_updated",
    "payload": {
      "item_id": "blue_white",
      "description": "Blue box, white ribbon",
      "expected_qty": 1,
      "actual_qty": 1,
      "difference": 0,
      "status": "found",
      "location": "fireplace",
      "confidence": 0.91,
      "photo_url": "/missions/7c60de77-7fb3-4f72-a706-dc38c008f122/photos/fireplace_1",
      "points_checked": 3,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "7b58e0ef-1093-48bb-bff2-4be8c7ac02da",
    "seq": 34,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.680219Z",
    "type": "item_updated",
    "payload": {
      "item_id": "green_red",
      "description": "Green box, red ribbon",
      "expected_qty": 1,
      "actual_qty": 0,
      "difference": -1,
      "status": "open",
      "location": null,
      "confidence": null,
      "photo_url": null,
      "points_checked": 3,
      "points_total": 3,
      "user_decision": null
    }
  },
  {
    "event_id": "e9de6cba-75ca-4d31-8624-f01eda8f9dea",
    "seq": 35,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.680239Z",
    "type": "item_updated",
    "payload": {
      "item_id": "yellow_purple",
      "description": "Yellow box, purple ribbon",
      "expected_qty": 0,
      "actual_qty": 1,
      "difference": 1,
      "status": "found",
      "location": "sofa",
      "confidence": 0.88,
      "photo_url": "/missions/7c60de77-7fb3-4f72-a706-dc38c008f122/photos/sofa_1",
      "points_checked": 3,
      "points_total": 3,
      "user_decision": "added"
    }
  },
  {
    "event_id": "64c5f579-f0e0-43fc-bc2b-75f1e90bdefd",
    "seq": 36,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.680280Z",
    "type": "question",
    "payload": {
      "question_id": "confirm_green_red",
      "text": "I checked every search point and did not see the Green box, red ribbon. Should I mark it as not found?",
      "options": [
        "yes",
        "no"
      ]
    }
  },
  {
    "event_id": "d6bcd155-b562-4e32-873e-34a43fef48d4",
    "seq": 37,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.730955Z",
    "type": "item_updated",
    "payload": {
      "item_id": "green_red",
      "description": "Green box, red ribbon",
      "expected_qty": 1,
      "actual_qty": 0,
      "difference": -1,
      "status": "not_found",
      "location": null,
      "confidence": null,
      "photo_url": null,
      "points_checked": 3,
      "points_total": 3,
      "user_decision": "confirmed"
    }
  },
  {
    "event_id": "6d4441d5-0d2d-47e1-80fe-51adc68dcf05",
    "seq": 38,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.731099Z",
    "type": "chat_message",
    "payload": {
      "text": "The Green box, red ribbon is marked not found."
    }
  },
  {
    "event_id": "9a4d8e89-86de-4d2a-ade4-c505a2114ca2",
    "seq": 39,
    "mission_id": "7c60de77-7fb3-4f72-a706-dc38c008f122",
    "timestamp": "2026-12-26T15:45:00.742460Z",
    "type": "mission_finished",
    "payload": {
      "summary": "Search finished. Found: Red box, gold ribbon, Blue box, white ribbon. Added: Yellow box, purple ribbon. Not found: Green box, red ribbon.",
      "outcome": "completed"
    }
  }
]
```

## Plant search additions

These additions apply when `FINDER_PROFILE=north-pole-plant`. Existing
present-finder endpoints and event types stay the same.

`GET /` returns a local page. The page uses only the public API.

New event types:

| Type | Payload |
|---|---|
| `order_context` | `order`, `item`, `recorded_place`, `consequence` |
| `plan_updated` | `ordered_areas`, `priority`, `expected_time_s`, `reason`, `what_changed` |
| `activity` | `text` |
| `search_update` | `pose`, `area`, `checked_areas`, `not_checked`, `priority`, `planned`, `photo_url`, `findings` |
| `finding` | `task`, `area`, `text`, `confidence` |
| `proposal` | `type`, `old_value`, `new_value`, `status`, `photo_url` |
| `proposal_decided` | `type`, `old_value`, `new_value`, `status`, `approved_by` |
| `robot_log` | `source`, `text`, `text_de`, `values`, `time` |
| `agent_step` | `kind` (`thinks`, `does`, `next`), `text` in plain words |

Every event still has `event_id`, `seq`, `mission_id`, and `timestamp`.

The plant mission sends `order_context` at the start, then the hint as input
text including who gave it. `plan_updated.reason` is one readable sentence.
The proposal is published as soon as the crate is found. From that moment an
`answer` to `approve_location` is valid, including while the robot is still
walking to the transit point. The answer is stored and is not lost. After
Approve, the place-changed chat is sent immediately. The mission ends after
the walk. `approved_by` is `person` after that answer. A reject leaves the
record unchanged and the order open.

`robot_log` is additive. `source` is one of `NAV`, `CAMERA`, `VISION`,
`MATCH`, `PLAN`, or `RECORD`. `text` is English and `text_de` is German.
Each line is at most 60 characters and comes from a real event. Existing
event types stay unchanged.

Messages follow the user language.

### Chat with Jarvis

The local page uses these additional endpoints of the real plant service:

| Endpoint | Token | Meaning |
|---|---|---|
| `POST /chat` with `{"text": "..."}` | yes | Sends a message. Answers at once with `ok`, `mission_id`, `command` (`message` or `stop`) and an empty `reply`. The answer of Jarvis comes as `chat_message` events of that mission |
| `GET /session` | no | `mission_id` of the running chat, or `null` |
| `GET /camera` | no | Newest live picture as JPEG, `503` if there is none |
| `GET /map` | no | Map of the hall as JPEG |
| `GET /simulation` | no | `running` and `remaining_s` |
| `GET /local-session` | no | Token for the local page, only for requests from this computer |

In a chat, `search_update` carries the live state: `status`, `tasks`, `checked`,
`photo_url` (map), `camera_url`, `camera_area`, `camera_number` and `camera_time` (last
photo). It is sent as a live value and not stored in the event list.

A `proposal` has a `question_id` such as `approve_location_1`. The click is sent as an
`answer` command with this id. Only then the stock record changes.

Plant mock: set `FINDER_PROFILE=north-pole-plant` and start `python -m finder.mock`.
The mock plays the complete plant story without Cyberwave or VLM keys.
