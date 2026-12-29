"""Plant mission through the existing API and event stream. Fakes only."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from httpx import ASGITransport, AsyncClient

from finder.api import create_app
from finder.plant_mission import PlantMissionRuntime, plant_store
from finder.plant_planner import FakeHintModel
from finder.plant_search import FakePlantRobot
from finder.plant_vision import PlantVisionResult
from test_plant_search import MapVision, _photos, _vision_map

TOKEN = "local-dev-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ORDER_TEXT = (
    "Find the blue crate with white ribbon for order 2412. "
    "Hint from Santa: Probably in rework, otherwise still in goods receipt."
)
ORDER_TEXT_DE = (
    "Finde die blaue Kiste mit weissem Band fuer Auftrag 2412. "
    "Hinweis von Santa: Wahrscheinlich in rework, sonst noch in goods receipt."
)


def _app() -> Any:
    os.environ["FINDER_API_TOKEN"] = TOKEN
    os.environ["FINDER_HEARTBEAT_S"] = "0.4"
    photos = _photos()
    robot = FakePlantRobot(photos)
    store = plant_store()
    runtime = PlantMissionRuntime(
        store,
        robot,
        MapVision(_vision_map(photos)),
        FakeHintModel(),
        answer_wait_s=8.0,
    )
    runtime.ready = True
    app = create_app(store=store, start_mission=runtime.run, title="plant")
    app.state.robot = robot
    app.state.runtime = runtime
    return app


async def _wait_until(client: AsyncClient, mission_id: str, predicate, timeout_s: float = 8.0):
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


def _events_from_sse(text: str) -> list[dict[str, Any]]:
    events = []
    for block in text.split("\n\n"):
        data_line = next(
            (line for line in block.splitlines() if line.startswith("data: ")),
            None,
        )
        if data_line:
            events.append(json.loads(data_line[6:]))
    return events


async def _run_until_question(client: AsyncClient, text: str) -> tuple[str, dict[str, Any]]:
    created = await client.post("/missions", headers=AUTH, json={"text": text})
    assert created.status_code == 200
    mission_id = created.json()["mission_id"]
    state = await _wait_until(
        client,
        mission_id,
        lambda item: item["status"] == "waiting" and item["pending_question"] is not None,
    )
    return mission_id, state


async def test_plant_mission_waits_for_api_approval() -> None:
    app = _app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        mission_id, state = await _run_until_question(client, ORDER_TEXT)
        assert state["pending_question"]["question_id"] == "approve_location"
        answer = await client.post(
            f"/missions/{mission_id}/commands",
            headers=AUTH,
            json={
                "command_id": "approve-1",
                "type": "answer",
                "payload": {"question_id": "approve_location", "answer": "yes"},
            },
        )
        assert answer.status_code == 200
        finished = await _wait_until(client, mission_id, lambda item: item["outcome"] is not None)
        assert finished["outcome"] == "completed"
        stream = await client.get(f"/missions/{mission_id}/events", headers=AUTH)
        events = _events_from_sse(stream.text)
        assert events
        for event in events:
            assert event["event_id"]
            assert event["seq"] >= 1
            assert event["mission_id"] == mission_id
            assert event["timestamp"]
        types = [event["type"] for event in events]
        assert "order_context" in types
        assert "plan_updated" in types
        assert "activity" in types
        assert "search_update" in types
        assert "proposal" in types
        context = next(event for event in events if event["type"] == "order_context")
        assert context["payload"]["order"] == "2412"
        assert context["payload"]["recorded_place"] == "staging"
        assert context["payload"]["consequence"] == "packing order cannot start"
        hint = next(
            event
            for event in events
            if event["type"] == "chat_message" and event["payload"].get("speaker") == "Santa"
        )
        assert "Probably in rework" in hint["payload"]["text"]
        jarvis = next(
            event
            for event in events
            if event["type"] == "chat_message" and event["payload"].get("speaker") == "Jarvis"
        )
        lowered = jarvis["payload"]["text"].lower()
        assert "record says" in lowered or "search" in lowered
        assert "priority" not in jarvis["payload"]["text"].lower()
        plan = next(
            event
            for event in events
            if event["type"] == "plan_updated"
            and "highest priority" in event["payload"]["reason"]
        )
        assert "Staging is empty" in plan["payload"]["reason"]
        activity = next(
            event
            for event in events
            if event["type"] == "activity" and event["payload"]["text"] == "Checking the photos"
        )
        assert activity["payload"]["text"] == "Checking the photos"
        assert "robot_log" in types
        update = next(event for event in events if event["type"] == "search_update")
        assert "pose" in update["payload"]
        assert "checked_areas" in update["payload"]
        assert update["payload"]["photo_url"]
        photo = await client.get(update["payload"]["photo_url"], headers=AUTH)
        assert photo.status_code == 200
        proposal = next(event for event in events if event["type"] == "proposal")
        assert proposal["payload"]["photo_url"]
        proof = await client.get(proposal["payload"]["photo_url"], headers=AUTH)
        assert proof.status_code == 200
        decided = next(event for event in events if event["type"] == "proposal_decided")
        assert decided["payload"]["approved_by"] == "person"
        assert decided["payload"]["status"] == "approved"
        crate = next(item for item in finished["items"] if item["item_id"] == "crate-2412")
        assert crate["status"] == "found"
        assert crate["location"] == "goods receipt"


async def test_plant_reject_keeps_record_and_order_open() -> None:
    app = _app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        mission_id, _state = await _run_until_question(client, ORDER_TEXT)
        answer = await client.post(
            f"/missions/{mission_id}/commands",
            headers=AUTH,
            json={
                "command_id": "reject-1",
                "type": "answer",
                "payload": {"question_id": "approve_location", "answer": "no"},
            },
        )
        assert answer.status_code == 200
        finished = await _wait_until(client, mission_id, lambda item: item["outcome"] is not None)
        crate = next(item for item in finished["items"] if item["item_id"] == "crate-2412")
        assert crate["status"] == "open"
        assert crate["location"] == "staging"
        stream = await client.get(f"/missions/{mission_id}/events", headers=AUTH)
        events = _events_from_sse(stream.text)
        decided = next(event for event in events if event["type"] == "proposal_decided")
        assert decided["payload"]["status"] == "rejected"
        assert decided["payload"]["approved_by"] == "person"
        finished_event = next(event for event in events if event["type"] == "mission_finished")
        assert "order stays open" in finished_event["payload"]["summary"]
        reject_chat = [
            event["payload"]["text"]
            for event in events
            if event["type"] == "chat_message"
            and event["payload"].get("text")
            == "The place was not changed. Order 2412 stays open."
        ]
        assert reject_chat
        assert app.state.runtime.search.record.place == "staging"


async def test_plant_messages_follow_user_language() -> None:
    app = _app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        mission_id, state = await _run_until_question(client, ORDER_TEXT_DE)
        assert "Soll der neue Platz" in state["pending_question"]["text"]
        await client.post(
            f"/missions/{mission_id}/commands",
            headers=AUTH,
            json={
                "command_id": "approve-de",
                "type": "answer",
                "payload": {"question_id": "approve_location", "answer": "yes"},
            },
        )
        await _wait_until(client, mission_id, lambda item: item["outcome"] is not None)
        stream = await client.get(f"/missions/{mission_id}/events", headers=AUTH)
        events = _events_from_sse(stream.text)
        hint = next(
            event
            for event in events
            if event["type"] == "chat_message" and event["payload"].get("speaker") == "Santa"
        )
        assert "Wahrscheinlich in rework" in hint["payload"]["text"]
        activity = next(event for event in events if event["type"] == "activity")
        assert activity["payload"]["text"].startswith(("Suche", "Fahre"))
        findings = [
            event["payload"]["text"]
            for event in events
            if event["type"] == "finding"
        ]
        assert any("goods receipt" in text for text in findings)
        reason = next(
            event["payload"]["reason"]
            for event in events
            if event["type"] == "plan_updated" and "nicht in rework" in event["payload"]["reason"]
        )
        assert "Die Kiste fuer Auftrag 2412 ist nicht in rework." in reason
        assert "ist leer" not in reason


def test_plant_vision_result_import() -> None:
    assert PlantVisionResult(objects=[]).objects == []


class ProbeVision(MapVision):
    real_gateway = True

    def __init__(self, mapping, *, fail_probe: bool = False) -> None:
        super().__init__(mapping)
        self.fail_probe = fail_probe
        self.probe_calls = 0

    async def describe_plant(self, image_bgr):
        if image_bgr.shape[0] == 64:
            self.probe_calls += 1
            if self.fail_probe:
                raise RuntimeError("vision unavailable")
            return PlantVisionResult(objects=[])
        return await super().describe_plant(image_bgr)


async def test_failed_prestart_vision_does_not_start_the_mission() -> None:
    os.environ["FINDER_API_TOKEN"] = TOKEN
    photos = _photos()
    robot = FakePlantRobot(photos)
    store = plant_store()
    vision = ProbeVision(_vision_map(photos), fail_probe=True)
    runtime = PlantMissionRuntime(store, robot, vision, FakeHintModel(), answer_wait_s=2.0)
    runtime.ready = True
    app = create_app(store=store, start_mission=runtime.run, title="plant")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        created = await client.post("/missions", headers=AUTH, json={"text": ORDER_TEXT})
        mission_id = created.json()["mission_id"]
        state = await _wait_until(client, mission_id, lambda item: item["outcome"] is not None)
        assert state["status"] == "failed"
        assert robot.visits == []
        assert vision.probe_calls == 1


async def test_failed_area_vision_pauses_and_offers_retry() -> None:
    os.environ["FINDER_API_TOKEN"] = TOKEN
    os.environ["FINDER_HEARTBEAT_S"] = "0.4"
    photos = _photos()
    robot = FakePlantRobot(photos)
    store = plant_store()
    vision = MapVision(_vision_map(photos), fail=True)
    runtime = PlantMissionRuntime(store, robot, vision, FakeHintModel(), answer_wait_s=4.0)
    runtime.ready = True
    app = create_app(store=store, start_mission=runtime.run, title="plant")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        created = await client.post("/missions", headers=AUTH, json={"text": ORDER_TEXT})
        mission_id = created.json()["mission_id"]
        state = await _wait_until(client, mission_id, lambda item: item["outcome"] is not None)
        assert state["status"] != "paused"
        assert state.get("pending_question") is None
        assert "staging" in robot.visits


def _walk_app(walk_s: float) -> Any:
    os.environ["FINDER_API_TOKEN"] = TOKEN
    os.environ["FINDER_HEARTBEAT_S"] = "0.4"
    photos = _photos()
    robot = FakePlantRobot(photos, walk_s=walk_s)
    store = plant_store()
    runtime = PlantMissionRuntime(
        store,
        robot,
        MapVision(_vision_map(photos)),
        FakeHintModel(),
        answer_wait_s=8.0,
    )
    runtime.ready = True
    app = create_app(store=store, start_mission=runtime.run, title="plant")
    app.state.robot = robot
    app.state.runtime = runtime
    return app


async def _approve(client: AsyncClient, mission_id: str, command_id: str, answer: str = "yes"):
    return await client.post(
        f"/missions/{mission_id}/commands",
        headers=AUTH,
        json={
            "command_id": command_id,
            "type": "answer",
            "payload": {"question_id": "approve_location", "answer": answer},
        },
    )


async def test_approve_right_after_proposal_while_walking() -> None:
    app = _walk_app(1.2)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        created = await client.post("/missions", headers=AUTH, json={"text": ORDER_TEXT})
        mission_id = created.json()["mission_id"]
        await _wait_until(
            client,
            mission_id,
            lambda item: item["pending_question"] is not None
            and item["pending_question"]["question_id"] == "approve_location",
        )
        assert app.state.robot.left_viewpoint is True
        answer = await _approve(client, mission_id, "approve-walk")
        assert answer.status_code == 200
        second = await _approve(client, mission_id, "approve-walk-2")
        assert second.status_code == 409
        finished = await _wait_until(client, mission_id, lambda item: item["outcome"] is not None)
        assert finished["outcome"] == "completed"
        stream = await client.get(f"/missions/{mission_id}/events", headers=AUTH)
        events = _events_from_sse(stream.text)
        texts = [
            event["payload"]["text"]
            for event in events
            if event["type"] == "chat_message"
        ]
        assert any("The place was changed from staging to goods receipt" in text for text in texts)
        decided = [event for event in events if event["type"] == "proposal_decided"]
        assert len(decided) == 1
        crate = next(item for item in finished["items"] if item["item_id"] == "crate-2412")
        assert crate["location"] == "goods receipt"


async def test_reject_right_after_proposal_while_walking() -> None:
    app = _walk_app(1.2)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        created = await client.post("/missions", headers=AUTH, json={"text": ORDER_TEXT})
        mission_id = created.json()["mission_id"]
        await _wait_until(
            client,
            mission_id,
            lambda item: item["pending_question"] is not None,
        )
        answer = await _approve(client, mission_id, "reject-walk", "no")
        assert answer.status_code == 200
        finished = await _wait_until(client, mission_id, lambda item: item["outcome"] is not None)
        crate = next(item for item in finished["items"] if item["item_id"] == "crate-2412")
        assert crate["location"] == "staging"
        stream = await client.get(f"/missions/{mission_id}/events", headers=AUTH)
        events = _events_from_sse(stream.text)
        decided = next(event for event in events if event["type"] == "proposal_decided")
        assert decided["payload"]["status"] == "rejected"


async def test_approve_and_reject_after_arrival() -> None:
    app = _walk_app(0.05)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        mission_id, _state = await _run_until_question(client, ORDER_TEXT)
        await asyncio.sleep(0.15)
        answer = await _approve(client, mission_id, "approve-arrived")
        assert answer.status_code == 200
        finished = await _wait_until(client, mission_id, lambda item: item["outcome"] is not None)
        crate = next(item for item in finished["items"] if item["item_id"] == "crate-2412")
        assert crate["location"] == "goods receipt"

    app = _walk_app(0.05)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        mission_id, _state = await _run_until_question(client, ORDER_TEXT)
        await asyncio.sleep(0.15)
        answer = await _approve(client, mission_id, "reject-arrived", "no")
        assert answer.status_code == 200
        finished = await _wait_until(client, mission_id, lambda item: item["outcome"] is not None)
        crate = next(item for item in finished["items"] if item["item_id"] == "crate-2412")
        assert crate["location"] == "staging"
