"""Contract tests for event ordering, commands, and the mock demo story."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from httpx import ASGITransport, AsyncClient

from finder.api import create_app
from finder.config import load_expected_items, load_search_points
from finder.mock_mission import MockMissionRunner
from finder.store import MissionStore

TOKEN = "local-dev-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _app(mock: bool = False):
    os.environ["FINDER_API_TOKEN"] = TOKEN
    os.environ["FINDER_HEARTBEAT_S"] = "0.4"
    if mock:
        os.environ["FINDER_MOCK_STEP_S"] = "0.01"
        os.environ["FINDER_MOCK_PREPARE_S"] = "0.2"
        os.environ["FINDER_MOCK_HINT_WAIT_S"] = "0.5"
        os.environ["FINDER_MOCK_ANSWER_WAIT_S"] = "3"
        store = MissionStore(
            search_points=load_search_points(),
            expected_items=load_expected_items(),
            default_route=["tree", "sofa", "fireplace"],
        )
        runner = MockMissionRunner(store)
        return create_app(store=store, start_mission=runner.run, title="mock")
    return create_app()


async def _wait_until(client: AsyncClient, mission_id: str, predicate, timeout_s: float = 5.0):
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


async def test_missing_token_is_rejected() -> None:
    transport = ASGITransport(app=_app())
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/missions", json={"text": "Jarvis, find the presents"})
        assert response.status_code == 401


async def test_mock_mission_reports_preparing_until_ready() -> None:
    transport = ASGITransport(app=_app(mock=True))
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post(
            "/missions",
            json={"text": "Jarvis, find the presents"},
            headers=AUTH,
        )
        mission_id = created.json()["mission_id"]
        state = await client.get(f"/missions/{mission_id}", headers=AUTH)
        assert state.json()["status"] == "preparing"
        ready = await _wait_until(
            client,
            mission_id,
            lambda body: body["status"] in {"running", "waiting", "completed"},
        )
        assert ready["status"] != "preparing"


async def test_stub_mission_starts_and_orders_events() -> None:
    transport = ASGITransport(app=_app())
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post(
            "/missions",
            json={"text": "Jarvis, find the presents"},
            headers=AUTH,
        )
        assert created.status_code == 200
        mission_id = created.json()["mission_id"]
        state = await _wait_until(client, mission_id, lambda body: body["status"] == "completed")
        assert state["last_seq"] >= 2
        stream = await client.get(f"/missions/{mission_id}/events", headers=AUTH)
        assert "id: 1" in stream.text
        assert "id: 2" in stream.text
        assert stream.text.index("id: 1") < stream.text.index("id: 2")
        replay = await client.get(
            f"/missions/{mission_id}/events",
            headers={**AUTH, "Last-Event-ID": "1"},
        )
        assert "id: 1" not in replay.text
        assert "id: 2" in replay.text


async def test_repeated_command_id_has_no_second_effect() -> None:
    transport = ASGITransport(app=_app())
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = (
            await client.post(
                "/missions",
                json={"text": "Jarvis, find the presents"},
                headers=AUTH,
            )
        ).json()["mission_id"]
        await _wait_until(client, mission_id, lambda body: body["status"] == "completed")
        payload = {"command_id": "halt-1", "type": "halt", "payload": {}}
        first = await client.post(
            f"/missions/{mission_id}/commands", json=payload, headers=AUTH
        )
        second = await client.post(
            f"/missions/{mission_id}/commands", json=payload, headers=AUTH
        )
        assert first.json()["duplicate"] is False
        assert second.json()["duplicate"] is True
        stream = await client.get(f"/missions/{mission_id}/events", headers=AUTH)
        halt_messages = [
            event
            for event in _events_from_sse(stream.text)
            if event["type"] == "chat_message" and "Halt received" in event["payload"]["text"]
        ]
        assert len(halt_messages) == 1


async def test_mock_demo_story_hint_second_look_and_questions() -> None:
    app = _app(mock=True)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = (
            await client.post(
                "/missions",
                json={"text": "Jarvis, find the presents"},
                headers=AUTH,
            )
            ).json()["mission_id"]
        hint = await client.post(
            f"/missions/{mission_id}/commands",
            json={
                "command_id": "hint-1",
                "type": "hint",
                "payload": {"text": "The blue one is near the fireplace."},
            },
            headers=AUTH,
        )
        assert hint.status_code == 200
        waiting_yellow = await _wait_until(
            client,
            mission_id,
            lambda body: (body.get("pending_question") or {}).get("question_id")
            == "add_yellow_purple",
            timeout_s=6,
        )
        assert "fireplace" in waiting_yellow["route"]
        assert waiting_yellow["route"][0] == "fireplace"
        await client.post(
            f"/missions/{mission_id}/commands",
            json={
                "command_id": "answer-yellow",
                "type": "answer",
                "payload": {"question_id": "add_yellow_purple", "answer": "yes"},
            },
            headers=AUTH,
        )
        await _wait_until(
            client,
            mission_id,
            lambda body: (body.get("pending_question") or {}).get("question_id")
            == "confirm_green_red",
            timeout_s=6,
        )
        record = app.state.store.get(mission_id)
        assert record is not None
        chat_before = " ".join(
            event.payload["text"]
            for event in record.events
            if event.type == "chat_message"
        )
        assert "missing" not in chat_before.lower()
        await client.post(
            f"/missions/{mission_id}/commands",
            json={
                "command_id": "answer-green",
                "type": "answer",
                "payload": {"question_id": "confirm_green_red", "answer": "yes"},
            },
            headers=AUTH,
        )
        finished = await _wait_until(
            client,
            mission_id,
            lambda body: body["status"] == "completed",
            timeout_s=6,
        )
        items = {item["item_id"]: item for item in finished["items"]}
        assert items["red_gold"]["status"] == "found"
        assert items["blue_white"]["status"] == "found"
        assert items["green_red"]["status"] == "not_found"
        assert items["yellow_purple"]["status"] == "found"
        assert items["yellow_purple"]["user_decision"] == "added"
        assert items["blue_white"]["location"] == "fireplace"
        assert items["green_red"]["points_checked"] == 3
        assert items["green_red"]["points_total"] == 3
        stream = await client.get(f"/missions/{mission_id}/events", headers=AUTH)
        events = _events_from_sse(stream.text)
        seqs = [event["seq"] for event in events]
        assert seqs == list(range(1, len(seqs) + 1))
        types = [event["type"] for event in events]
        assert "route_changed" in types
        assert "question" in types
        assert types[-1] == "mission_finished"
        photo = await client.get(f"/missions/{mission_id}/photos/tree_1", headers=AUTH)
        assert photo.status_code == 200
        assert photo.headers["content-type"] == "image/jpeg"
        assert photo.content[:2] == b"\xff\xd8"
