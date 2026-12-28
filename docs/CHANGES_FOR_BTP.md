# Changes for the BTP app

All changes are additive. Existing endpoints, command types, and required
fields stay the same. The BTP app can keep the current client and adopt the
new fields when ready.

## `user_decision` on items

`GET /missions/{id}` items and every `item_updated` event now include optional
`user_decision`: `"added"`, `"ignored"`, `"confirmed"`, or `null`.

- Unlisted present, answer `yes`: `status` becomes `found`, `user_decision`
  is `added`, `expected_qty` 0, `actual_qty` 1, `difference` +1. The
  `item_updated` event is sent immediately.
- Unlisted present, answer `no`: `status` stays `unknown`, `user_decision`
  is `ignored`.
- Shortage confirmed: `status` `not_found`, `user_decision` `confirmed`.
- Shortage not confirmed: `status` `uncertain`.

The final `mission_finished` summary lists added items separately, for example
`Added: Yellow box, purple ribbon.`

## Questions and chat

A question is sent only as a `question` event. The same sentence is no longer
repeated as a `chat_message`. Question text follows the user language.

Question ids on the mock and the real service are now the same:
`add_yellow_purple` and `confirm_green_red`.

## Mock story

The mock now uses the same scene as the real service:

- search points `tree`, `sofa`, `fireplace`
- red present at the tree
- yellow present with purple ribbon at the sofa
- blue present at the fireplace
- default route `tree`, `sofa`, `fireplace`
- hint `The blue one is near the fireplace.` puts the fireplace first

Event types, order, and payload fields match the real service.

## Token

The mock still accepts `local-dev-token` when `FINDER_API_TOKEN` is unset.
The real service reads `FINDER_API_TOKEN` from the environment and refuses to
start if the token is missing or equal to `local-dev-token`. Point the BTP app
at the real service with that private token. The header format is unchanged:
`Authorization: Bearer <token>`.

## Health

`GET /health` is new. It needs no token and returns
`{"state": "preparing" | "ready" | "busy" | "stopped"}`. No secrets.

## Browser origins

Set `FINDER_ALLOWED_ORIGINS` to the BTP app origin, for example
`http://localhost:5173`. A wildcard is rejected. Existing non-browser clients
are unchanged.

## Busy mission and answers

`POST /missions` returns `409` while another mission is running. No second
robot command is sent.

An `answer` for an unknown or already answered `question_id` returns `409`.

## Vision and simulation failures

A VLM HTTP 403, HTTP 429, timeout, or invalid JSON marks the search point
`inspected: false`. The point is not treated as empty.

If the simulation expires, the service sends `error` with code
`simulation_expired`, then `mission_finished` with outcome `failed`.

## Plant search

When `FINDER_PROFILE=north-pole-plant`, the same endpoints stay in place.
New event types are additive: `order_context`, `plan_updated`, `activity`,
`search_update`, `finding`, `proposal`, `proposal_decided`, and `robot_log`.

`robot_log` payload: `source`, `text`, `text_de`, `values`, `time`. The BTP
app can ignore it. Existing events stay unchanged.

In a chat session `agent_step` shows what the agent does. Payload: `kind`
(`thinks`, `does`, `next`) and `text`. The BTP app can ignore it.

The chat endpoints and the live fields are listed in `contract.md` under
"Chat with Jarvis". They are additive as well.

The proposal is published when the crate is found. An `answer` to
`approve_location` is valid from that moment, also while the robot is still
walking. The answer is stored. After Approve, the place-changed chat is sent
at once. The mission ends after the walk.

`GET /` serves a local page that uses only the public API. The plant mock
plays the complete new story: order 2412, Santa's hint, staging empty, similar
crate in rework, crate found in goods receipt, and a wait for approve or reject.
