"""Mock and fake real-service missions share event types, order, and fields."""

from __future__ import annotations

import asyncio
import os
from typing import Any

import numpy as np
from httpx import ASGITransport, AsyncClient

from finder.api import create_app
from finder.config import load_expected_items, load_search_points
from finder.mission import MissionRuntime, attach_mission_fields
from finder.mock_mission import MockMissionRunner
from finder.planner import FakePlanner
from finder.robot import FakeRobot
from finder.store import MissionStore
from finder.vision import ObservedObject, VisionResult

TOKEN = "local-dev-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
DEFAULT_ORDER = ["tree", "sofa", "fireplace"]


def _present(color: str, ribbon: str, confidence: float = 0.92) -> ObservedObject:
    return ObservedObject(
        type="present",
        main_color=color,
        ribbon=ribbon,
        partly_hidden=False,
        confidence=confidence,
        evidence=f"{color} box {ribbon} strip",
    )


class SceneVision:
    def __init__(self, robot: FakeRobot) -> None:
        self.robot = robot

    async def describe(self, image_bgr: np.ndarray) -> VisionResult:
        point = self.robot.current
        if point == "tree":
            return VisionResult(objects=[_present("red", "gold")])
        if point == "sofa":
            return VisionResult(objects=[_present("yellow", "purple")])
        if point == "fireplace":
            return VisionResult(objects=[_present("blue", "white")])
        return VisionResult(objects=[])


def _store() -> MissionStore:
    return MissionStore(
        search_points=load_search_points(),
        expected_items=load_expected_items(),
        default_route=list(DEFAULT_ORDER),
    )


def _mock_app():
    os.environ["FINDER_API_TOKEN"] = TOKEN
    os.environ["FINDER_HEARTBEAT_S"] = "0.4"
    os.environ["FINDER_MOCK_STEP_S"] = "0.01"
    os.environ["FINDER_MOCK_PREPARE_S"] = "0.05"
    os.environ["FINDER_MOCK_ANSWER_WAIT_S"] = "3"
    store = _store()
    runner = MockMissionRunner(store)
    return create_app(store=store, start_mission=runner.run, title="mock")


def _service_app():
    os.environ["FINDER_API_TOKEN"] = TOKEN
    os.environ["FINDER_HEARTBEAT_S"] = "0.4"
    robot = FakeRobot(drive_s=0.02)
    robot.prepare()
    store = _store()
    runtime = MissionRuntime(store, robot, SceneVision(robot), FakePlanner(), answer_wait_s=3.0)
    runtime.ready = True

    async def start(record: Any) -> None:
        attach_mission_fields(record)
        await runtime.run(record)

    return create_app(store=store, start_mission=start, title="service")


async def _run_story(app: Any) -> list[dict[str, Any]]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post(
            "/missions",
            json={"text": "Jarvis, find the presents"},
            headers=AUTH,
        )
        mission_id = created.json()["mission_id"]
        answered: set[str] = set()
        deadline = asyncio.get_running_loop().time() + 8.0
        while asyncio.get_running_loop().time() < deadline:
            state = (await client.get(f"/missions/{mission_id}", headers=AUTH)).json()
            pending = state.get("pending_question") or {}
            question_id = pending.get("question_id")
            if question_id and question_id not in answered:
                await client.post(
                    f"/missions/{mission_id}/commands",
                    json={
                        "command_id": f"answer-{question_id}",
                        "type": "answer",
                        "payload": {"question_id": question_id, "answer": "yes"},
                    },
                    headers=AUTH,
                )
                answered.add(question_id)
            if state.get("status") == "completed":
                record = app.state.store.get(mission_id)
                return [
                    {"type": event.type, "fields": sorted(event.payload.keys())}
                    for event in record.events
                ]
            await asyncio.sleep(0.02)
    raise AssertionError("mission did not finish")


async def test_mock_and_service_share_event_types_order_and_fields() -> None:
    mock_events = await _run_story(_mock_app())
    service_events = await _run_story(_service_app())
    assert [event["type"] for event in mock_events] == [
        event["type"] for event in service_events
    ]
    assert [event["fields"] for event in mock_events] == [
        event["fields"] for event in service_events
    ]
    assert mock_events[-1]["type"] == "mission_finished"
    assert any(event["type"] == "question" for event in mock_events)
    question_fields = next(event["fields"] for event in mock_events if event["type"] == "question")
    assert question_fields == ["options", "question_id", "text"]
    item_fields = next(event["fields"] for event in mock_events if event["type"] == "item_updated")
    assert "user_decision" in item_fields
