"""Mock finder service. Same contract as the real API, no Cyberwave or VLM keys."""

from __future__ import annotations

import os

import uvicorn

from finder.api import create_app
from finder.config import load_expected_items, load_search_points
from finder.mock_mission import MockMissionRunner
from finder.plant_mock import plant_mock_runtime
from finder.profile import NORTH_POLE_PLANT, current_profile
from finder.store import MissionRecord, MissionStore

if current_profile() == NORTH_POLE_PLANT:
    store, plant_runtime = plant_mock_runtime()

    async def start_mock_mission(record: MissionRecord) -> None:
        await plant_runtime.run(record)

    app = create_app(store=store, start_mission=start_mock_mission, title="Plant finder mock")
else:
    store = MissionStore(
        search_points=load_search_points(),
        expected_items=load_expected_items(),
        default_route=["tree", "sofa", "fireplace"],
    )
    runner = MockMissionRunner(store)

    async def start_mock_mission(record: MissionRecord) -> None:
        await runner.run(record)

    app = create_app(store=store, start_mission=start_mock_mission, title="Present finder mock")


def main() -> None:
    host = os.environ.get("FINDER_HOST", "127.0.0.1")
    port = int(os.environ.get("FINDER_PORT", "8000"))
    uvicorn.run("finder.mock:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
