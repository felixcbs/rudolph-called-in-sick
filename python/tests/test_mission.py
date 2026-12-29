"""Offline mission paths with fake robot, vision, and planner. No network."""

from __future__ import annotations

import asyncio
import os
from typing import Any

import numpy as np
from httpx import ASGITransport, AsyncClient

from finder.api import create_app
from finder.config import load_expected_items, load_search_points
from finder.mission import MissionRuntime, attach_mission_fields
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
    def __init__(
        self,
        robot: FakeRobot,
        *,
        timeout: bool = False,
        error: Exception | None = None,
    ) -> None:
        self.robot = robot
        self.timeout = timeout
        self.error = error
        self.calls = 0

    async def describe(self, image_bgr: np.ndarray) -> VisionResult:
        self.calls += 1
        if self.error is not None:
            raise self.error
        if self.timeout:
            raise TimeoutError("vlm timeout")
        point = self.robot.current
        if point == "tree":
            return VisionResult(objects=[_present("red", "gold")])
        if point == "sofa":
            return VisionResult(
                objects=[_present("yellow", "purple"), _present("red", "gold", confidence=0.7)]
            )
        if point == "fireplace":
            return VisionResult(
                objects=[
                    _present("blue", "white"),
                    _present("blue", "white", confidence=0.8),
                ]
            )
        return VisionResult(objects=[])


def _app(
    *,
    unreachable: set[str] | None = None,
    timeout: bool = False,
    error: Exception | None = None,
    drive_s: float = 0.05,
    expire: bool = False,
) -> tuple[Any, FakeRobot, MissionRuntime]:
    os.environ["FINDER_API_TOKEN"] = TOKEN
    os.environ["FINDER_HEARTBEAT_S"] = "0.4"
    robot = FakeRobot(unreachable=unreachable, drive_s=drive_s)
    robot.prepare()
    robot.expire = expire
    store = MissionStore(
        search_points=load_search_points(),
        expected_items=load_expected_items(),
        default_route=list(DEFAULT_ORDER),
    )
    runtime = MissionRuntime(
        store,
        robot,
        SceneVision(robot, timeout=timeout, error=error),
        FakePlanner(),
        answer_wait_s=3.0,
    )
    runtime.ready = True

    async def start(record: Any) -> None:
        attach_mission_fields(record)
        await runtime.run(record)

    app = create_app(
        store=store,
        start_mission=start,
        title="mission-test",
        on_halt=lambda _record: (robot.set_interrupt(True), robot.stop()),
        on_cancel=lambda _record: (robot.set_interrupt(True), robot.stop()),
    )
    return app, robot, runtime


async def _wait_until(client: AsyncClient, mission_id: str, predicate, timeout_s: float = 6.0):
    deadline = asyncio.get_running_loop().time() + timeout_s
    last: dict[str, Any] = {}
    while asyncio.get_running_loop().time() < deadline:
        response = await client.get(f"/missions/{mission_id}", headers=AUTH)
        assert response.status_code == 200
        last = response.json()
        if predicate(last):
            return last
        await asyncio.sleep(0.05)
    raise AssertionError(f"condition not reached: {last}")


async def _answer_questions(client: AsyncClient, mission_id: str, answers: dict[str, str]) -> dict:
    seen: set[str] = set()
    deadline = asyncio.get_running_loop().time() + 8.0
    last: dict[str, Any] = {}
    while asyncio.get_running_loop().time() < deadline:
        last = (await client.get(f"/missions/{mission_id}", headers=AUTH)).json()
        pending = last.get("pending_question") or {}
        question_id = pending.get("question_id")
        if question_id and question_id not in seen:
            answer = answers.get(question_id, "yes")
            await client.post(
                f"/missions/{mission_id}/commands",
                json={
                    "command_id": f"answer-{question_id}",
                    "type": "answer",
                    "payload": {"question_id": question_id, "answer": answer},
                },
                headers=AUTH,
            )
            seen.add(question_id)
        if last.get("status") in {"completed", "cancelled", "failed"}:
            return last
        await asyncio.sleep(0.05)
    raise AssertionError(f"mission did not finish: {last}")


async def _start(client: AsyncClient, text: str = "Jarvis, find the presents") -> str:
    created = await client.post("/missions", json={"text": text}, headers=AUTH)
    assert created.status_code == 200
    return created.json()["mission_id"]


def _items(state: dict[str, Any]) -> dict[str, Any]:
    return {item["item_id"]: item for item in state["items"]}


async def test_standard_mission_finds_expected_presents() -> None:
    app, robot, _runtime = _app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(client)
        finished = await _answer_questions(
            client,
            mission_id,
            {"add_yellow_purple": "yes", "confirm_green_red": "yes"},
        )
        items = _items(finished)
        assert finished["route"] == ["tree", "sofa", "fireplace"]
        assert items["red_gold"]["status"] == "found"
        assert items["red_gold"]["location"] == "tree"
        assert items["blue_white"]["location"] == "fireplace"
        assert items["blue_white"]["status"] == "found"
        assert items["blue_white"]["location"] == "fireplace"
        assert items["yellow_purple"]["status"] == "found"
        assert items["yellow_purple"]["user_decision"] == "added"
        assert items["yellow_purple"]["expected_qty"] == 0
        assert items["yellow_purple"]["actual_qty"] == 1
        assert items["yellow_purple"]["difference"] == 1
        assert items["green_red"]["status"] == "not_found"
        assert items["green_red"]["user_decision"] == "confirmed"
        assert items["green_red"]["points_checked"] == 3
        assert robot.visits == ["tree", "sofa", "fireplace"]
        photo = await client.get(items["red_gold"]["photo_url"], headers=AUTH)
        assert photo.status_code == 200
        assert photo.content[:2] == b"\xff\xd8"


async def test_hint_at_start_puts_fireplace_first() -> None:
    app, robot, _runtime = _app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(
            client,
            "Jarvis, find the presents. The blue one is near the fireplace.",
        )
        finished = await _answer_questions(
            client,
            mission_id,
            {"add_yellow_purple": "no", "confirm_green_red": "yes"},
        )
        assert finished["route"][0] == "fireplace"
        assert robot.visits[0] == "fireplace"
        events = app.state.store.get(mission_id).events
        assert any(event.type == "route_changed" for event in events)


async def test_hint_during_drive_takes_effect_after_stop() -> None:
    app, robot, _runtime = _app(drive_s=0.4)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(client)
        await _wait_until(client, mission_id, lambda body: body["status"] == "running")
        await asyncio.sleep(0.1)
        await client.post(
            f"/missions/{mission_id}/commands",
            json={
                "command_id": "hint-drive",
                "type": "hint",
                "payload": {"text": "The blue one is near the fireplace."},
            },
            headers=AUTH,
        )
        finished = await _answer_questions(
            client,
            mission_id,
            {"add_yellow_purple": "yes", "confirm_green_red": "yes"},
        )
        assert "fireplace" in finished["route"]
        assert robot.visits[0] == "fireplace"
        assert robot.interrupts >= 1
        assert set(robot.visits) == {"tree", "sofa", "fireplace"}


async def test_unknown_present_can_be_added() -> None:
    app, _robot, _runtime = _app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(client)
        waiting = await _wait_until(
            client,
            mission_id,
            lambda body: (body.get("pending_question") or {}).get("question_id")
            == "add_yellow_purple",
        )
        assert waiting["status"] == "waiting"
        finished = await _answer_questions(
            client,
            mission_id,
            {"add_yellow_purple": "yes", "confirm_green_red": "yes"},
        )
        record = app.state.store.get(mission_id)
        assert "yellow_purple" in record.added_ids
        added = _items(finished)["yellow_purple"]
        assert added["status"] == "found"
        assert added["user_decision"] == "added"
        events = [event for event in record.events if event.type == "question"]
        chats = [
            event.payload["text"]
            for event in record.events
            if event.type == "chat_message"
        ]
        assert events
        assert all(event.payload["text"] not in chats for event in events)


async def test_unknown_present_can_be_ignored() -> None:
    app, _robot, _runtime = _app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(client)
        finished = await _answer_questions(
            client,
            mission_id,
            {"add_yellow_purple": "no", "confirm_green_red": "yes"},
        )
        record = app.state.store.get(mission_id)
        assert "yellow_purple" in record.ignored_ids
        ignored = _items(finished)["yellow_purple"]
        assert ignored["status"] == "unknown"
        assert ignored["user_decision"] == "ignored"


async def test_vlm_timeout_emits_error_and_continues() -> None:
    app, robot, _runtime = _app(timeout=True)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(client)
        finished = await _answer_questions(client, mission_id, {})
        record = app.state.store.get(mission_id)
        errors = [event for event in record.events if event.type == "error"]
        reached = [event for event in record.events if event.type == "waypoint_reached"]
        assert errors
        assert all(event.payload["continues"] for event in errors)
        assert all(event.payload["inspected"] is False for event in reached)
        assert finished["status"] == "completed"
        assert finished["points_checked"] == 0
        assert _items(finished)["green_red"]["status"] != "not_found"
        assert _items(finished)["red_gold"]["status"] != "not_found"
        assert robot.visits == ["tree", "sofa", "fireplace"]


async def test_unreachable_point_continues() -> None:
    app, robot, _runtime = _app(unreachable={"sofa"})
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(client)
        finished = await _answer_questions(client, mission_id, {"confirm_green_red": "yes"})
        record = app.state.store.get(mission_id)
        assert any(
            event.type == "error" and event.payload["code"] == "unreachable_point"
            for event in record.events
        )
        assert "sofa" not in robot.visits
        assert "tree" in robot.visits and "fireplace" in robot.visits
        assert _items(finished)["green_red"]["status"] != "not_found"


async def test_halt_stops_robot_immediately() -> None:
    app, robot, _runtime = _app(drive_s=0.5)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(client)
        await _wait_until(client, mission_id, lambda body: body["status"] == "running")
        await asyncio.sleep(0.1)
        halted = await client.post(
            f"/missions/{mission_id}/commands",
            json={"command_id": "halt-1", "type": "halt", "payload": {}},
            headers=AUTH,
        )
        assert halted.status_code == 200
        await asyncio.sleep(0.1)
        assert robot.stopped >= 1
        finished = await _answer_questions(
            client,
            mission_id,
            {"add_yellow_purple": "yes", "confirm_green_red": "yes"},
        )
        assert finished["status"] == "completed"


async def test_cancel_ends_mission_and_keeps_robot() -> None:
    app, robot, _runtime = _app(drive_s=0.5)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(client)
        await _wait_until(client, mission_id, lambda body: body["status"] == "running")
        await client.post(
            f"/missions/{mission_id}/commands",
            json={"command_id": "cancel-1", "type": "cancel", "payload": {}},
            headers=AUTH,
        )
        finished = await _wait_until(
            client,
            mission_id,
            lambda body: body["status"] == "cancelled",
        )
        assert finished["outcome"] == "cancelled"
        assert robot.closed is False
