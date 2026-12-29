# Results

## Jarvis in the demo hall

Date: 2026-12-28, code `3695e38` on `agent`, nested hall, one run per message.

| Message | Result |
|---|---|
| Find the Christmas tree | Found in staging, second look confirmed |
| Go to rework | No word about the tree. Reported the drum lying on its side |
| What can you see? (while walking) | Named the objects in view after about 11 s, without stopping (repeat run) |
| Turn around, then Stop | Stop command within about 0.1 s, rotation ended after about 0.35 s, stood still after about 1.2 s |
| Find the blue present with the white ribbon | Stock record read first, found in packing, proposal opened |

In the first run the live question was answered without naming the objects. It was fixed
and repeated together with rework and the turn. A failed `goto` is covered by a unit test
only, it did not happen in the simulation.

Known limits: object names from the vision model vary and can be wrong, distances on the
map are estimates, and only simple rendered scenes have been tested.

## M5, first version with a room

Date: 2026-12-26
Code under test: `7ec9885` on `m5-hardening`.
Results and scene snapshot: `d126df3`. Tag `m5-stable` marks the merge of this state into `main`.

Each mission used a clean simulation start with `duration=600`. The simulation was stopped when the mission finished.

| Mission | Route | Outcome | Red | Blue | Yellow | Green | Total |
|---|---|---|---|---|---|---|---|
| a) no hint, answers yes | tree, sofa, fireplace | completed | found at tree | found at fireplace | found, added | not_found, 3/3, confirmed | 86.0 s |
| b) fireplace hint at start, yellow no | fireplace, tree, sofa | completed | found at tree | found at fireplace | unknown, ignored | not_found, 3/3, confirmed | 86.4 s |
| c) hint after 0.5 m, answers yes | fireplace, tree, sofa | completed | found at tree | found at fireplace | found, added | not_found, 3/3, confirmed | 89.4 s |

Timing from event timestamps. Inspection is photos plus vision; those two were not logged separately because the service stopped at `mission_finished`.

| Mission | Driving | Inspection | LLM | Waiting | Min. distance |
|---|---|---|---|---|---|
| a | 38.6 s | 40.4 s | 6.9 s | 0.1 s | 0.646 m to wall-south |
| b | 56.6 s | 27.3 s | 2.2 s | 0.4 s | 0.646 m to wall-south |
| c | 58.9 s | 28.3 s | 1.8 s | 0.4 s | 0.646 m to wall-south |

No collision and no abort. Missions b and c visited the fireplace first. Mission c sent the hint after at least 0.5 m of movement.

`ruff` passed. `pytest`: 60 passed.

### Scene check

Stored scene matched the specification: 25 objects, ribbons, five waypoints, floor z `-0.01`, robot start `(0.5, -1.8)`. Snapshot: `python/scene/scene_snapshot.json`.

### Known limitations

- Floor scan-line flicker remains. Raising the floor by 0.005 m made every search point unreachable, so that change was reverted.
- Two identical presents at one search point cannot be told apart.
- Live simulation starts have been observed at y `-1.804`, 4 mm from the stored start y `-1.8`.
- The planner is used for the request and for hints. Status chat uses fixed templates.
