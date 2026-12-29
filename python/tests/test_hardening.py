"""M5 hardening: reconnect, reload, two clients, busy, expiry, VLM, answers."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from finder.api import allowed_origins, create_app
from finder.config import load_expected_items, load_search_points
from finder.mock_mission import MockMissionRunner
from finder.store import MissionStore
from test_mission import AUTH, TOKEN, _answer_questions, _app, _items, _start, _wait_until

HEALTH_STATES = {"preparing", "ready", "busy", "stopped"}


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


def _mock_app(*, step_s: float = 0.05) -> Any:
    os.environ["FINDER_API_TOKEN"] = TOKEN
    os.environ["FINDER_HEARTBEAT_S"] = "0.4"
    os.environ["FINDER_MOCK_STEP_S"] = str(step_s)
    os.environ["FINDER_MOCK_PREPARE_S"] = "0.05"
    os.environ["FINDER_MOCK_HINT_WAIT_S"] = "0.2"
    os.environ["FINDER_MOCK_ANSWER_WAIT_S"] = "3"
    store = MissionStore(
        search_points=load_search_points(),
        expected_items=load_expected_items(),
        default_route=["tree", "sofa", "fireplace"],
    )
    runner = MockMissionRunner(store)
    return create_app(store=store, start_mission=runner.run, title="mock")


async def _read_sse_until(
    client: AsyncClient,
    mission_id: str,
    *,
    last_event_id: str | None = None,
    stop_seq: int | None = None,
    until_finished: bool = False,
) -> list[dict[str, Any]]:
    headers = dict(AUTH)
    if last_event_id is not None:
        headers["Last-Event-ID"] = last_event_id
    events: list[dict[str, Any]] = []
    async with client.stream(
        "GET",
        f"/missions/{mission_id}/events",
        headers=headers,
    ) as response:
        assert response.status_code == 200
        buffer = ""
        async for chunk in response.aiter_text():
            buffer += chunk
            while "\n\n" in buffer:
                block, buffer = buffer.split("\n\n", 1)
                parsed = _events_from_sse(block + "\n\n")
                events.extend(parsed)
                if stop_seq is not None and events and events[-1]["seq"] >= stop_seq:
                    return events
                if until_finished and events and events[-1]["type"] == "mission_finished":
                    return events
    return events


async def test_health_without_token() -> None:
    os.environ["FINDER_API_TOKEN"] = TOKEN
    transport = ASGITransport(app=create_app())
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {"state"}
        assert body["state"] in HEALTH_STATES
        dumped = json.dumps(body).lower()
        assert "token" not in dumped
        assert "key" not in dumped
        assert "secret" not in dumped


async def test_cors_allows_only_configured_origins() -> None:
    os.environ["FINDER_API_TOKEN"] = TOKEN
    os.environ["FINDER_ALLOWED_ORIGINS"] = "http://localhost:5173,https://btp.example"
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        allowed = await client.get("/health", headers={"Origin": "http://localhost:5173"})
        denied = await client.get("/health", headers={"Origin": "https://evil.example"})
        wildcard = await client.get("/health", headers={"Origin": "*"})
        assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert denied.headers.get("access-control-allow-origin") is None
        assert wildcard.headers.get("access-control-allow-origin") is None
    os.environ.pop("FINDER_ALLOWED_ORIGINS", None)


def test_wildcard_origin_is_rejected() -> None:
    os.environ["FINDER_ALLOWED_ORIGINS"] = "*"
    with pytest.raises(RuntimeError, match="wildcard"):
        allowed_origins()
    os.environ.pop("FINDER_ALLOWED_ORIGINS", None)


async def test_event_stream_reconnects_without_loss_or_duplicates() -> None:
    app = _mock_app(step_s=0.08)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post(
            "/missions",
            json={"text": "Jarvis, find the presents"},
            headers=AUTH,
        )
        mission_id = created.json()["mission_id"]
        first = await _read_sse_until(client, mission_id, stop_seq=4)
        assert first
        last_seq = first[-1]["seq"]
        rest_task = asyncio.create_task(
            _read_sse_until(
                client,
                mission_id,
                last_event_id=str(last_seq),
                until_finished=True,
            )
        )
        await _answer_questions(
            client,
            mission_id,
            {"add_yellow_purple": "yes", "confirm_green_red": "yes"},
        )
        rest = await rest_task
        combined = first + rest
        seqs = [event["seq"] for event in combined]
        assert seqs == list(range(1, len(seqs) + 1))
        assert len(seqs) == len(set(seqs))
        assert combined[-1]["type"] == "mission_finished"
        stored = [event.seq for event in app.state.store.get(mission_id).events]
        assert seqs == stored


async def test_get_mission_restores_open_question_after_reload() -> None:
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
        reloaded = (await client.get(f"/missions/{mission_id}", headers=AUTH)).json()
        assert reloaded["mission_id"] == mission_id
        assert reloaded["status"] == "waiting"
        assert reloaded["pending_question"]["question_id"] == "add_yellow_purple"
        assert reloaded["pending_question"]["text"] == waiting["pending_question"]["text"]
        assert reloaded["route"] == waiting["route"]
        assert reloaded["items"] == waiting["items"]
        assert reloaded["last_seq"] == waiting["last_seq"]
        await _answer_questions(
            client,
            mission_id,
            {"add_yellow_purple": "yes", "confirm_green_red": "yes"},
        )


async def test_two_clients_read_the_same_mission() -> None:
    app, _robot, _runtime = _app(drive_s=0.2)
    transport = ASGITransport(app=app)
    async with (
        AsyncClient(transport=transport, base_url="http://test") as first,
        AsyncClient(transport=transport, base_url="http://test") as second,
    ):
        mission_id = await _start(first)
        await _wait_until(first, mission_id, lambda body: body["status"] == "running")
        left = (await first.get(f"/missions/{mission_id}", headers=AUTH)).json()
        right = (await second.get(f"/missions/{mission_id}", headers=AUTH)).json()
        assert left["mission_id"] == right["mission_id"] == mission_id
        assert left["route"] == right["route"]
        assert left["status"] == right["status"]
        finished_first = await _answer_questions(
            first,
            mission_id,
            {"add_yellow_purple": "yes", "confirm_green_red": "yes"},
        )
        finished_second = (await second.get(f"/missions/{mission_id}", headers=AUTH)).json()
        assert finished_first["outcome"] == finished_second["outcome"] == "completed"
        assert finished_first["items"] == finished_second["items"]


async def test_second_mission_is_rejected_without_robot_command() -> None:
    app, robot, _runtime = _app(drive_s=0.3)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(client)
        await _wait_until(client, mission_id, lambda body: body["status"] == "running")
        visits_before = list(robot.visits)
        second = await client.post(
            "/missions",
            json={"text": "Jarvis, find the presents"},
            headers=AUTH,
        )
        assert second.status_code == 409
        assert "already running" in second.json()["detail"].lower()
        await asyncio.sleep(0.05)
        assert robot.visits == visits_before or robot.visits[: len(visits_before)] == visits_before
        finished = await _answer_questions(
            client,
            mission_id,
            {"add_yellow_purple": "yes", "confirm_green_red": "yes"},
        )
        assert finished["outcome"] == "completed"
        assert robot.visits == ["tree", "sofa", "fireplace"]


async def test_simulation_expiry_fails_the_mission() -> None:
    app, robot, _runtime = _app(expire=True)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(client)
        finished = await _wait_until(
            client,
            mission_id,
            lambda body: body["status"] == "failed",
        )
        record = app.state.store.get(mission_id)
        types = [event.type for event in record.events]
        assert finished["outcome"] == "failed"
        assert "error" in types
        assert types[-1] == "mission_finished"
        assert types.index("error") < types.index("mission_finished")
        error = next(event for event in record.events if event.type == "error")
        assert error.payload["code"] == "simulation_expired"
        assert record.events[-1].payload["outcome"] == "failed"
        assert robot.visits == []


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("VLM HTTP 403: access denied"),
        RuntimeError("VLM HTTP 429: rate limited"),
        TimeoutError("vlm timeout"),
        ValueError("Invalid VLM JSON after retry: not-json"),
    ],
)
async def test_vlm_failures_leave_point_not_inspected(error: Exception) -> None:
    app, robot, _runtime = _app(error=error)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(client)
        finished = await _answer_questions(client, mission_id, {})
        record = app.state.store.get(mission_id)
        reached = [event for event in record.events if event.type == "waypoint_reached"]
        items = _items(finished)
        assert reached
        assert all(event.payload["inspected"] is False for event in reached)
        assert finished["points_checked"] == 0
        assert items["red_gold"]["status"] != "not_found"
        assert items["blue_white"]["status"] != "not_found"
        assert items["green_red"]["status"] != "not_found"
        assert items["red_gold"]["status"] != "found"
        assert robot.visits == ["tree", "sofa", "fireplace"]


async def test_answer_to_unknown_or_already_answered_question() -> None:
    app, _robot, _runtime = _app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        mission_id = await _start(client)
        await _wait_until(
            client,
            mission_id,
            lambda body: (body.get("pending_question") or {}).get("question_id")
            == "add_yellow_purple",
        )
        unknown = await client.post(
            f"/missions/{mission_id}/commands",
            json={
                "command_id": "answer-unknown",
                "type": "answer",
                "payload": {"question_id": "no_such_question", "answer": "yes"},
            },
            headers=AUTH,
        )
        assert unknown.status_code == 409
        still_waiting = (await client.get(f"/missions/{mission_id}", headers=AUTH)).json()
        assert still_waiting["pending_question"]["question_id"] == "add_yellow_purple"
        first = await client.post(
            f"/missions/{mission_id}/commands",
            json={
                "command_id": "answer-yellow",
                "type": "answer",
                "payload": {"question_id": "add_yellow_purple", "answer": "yes"},
            },
            headers=AUTH,
        )
        assert first.status_code == 200
        await _wait_until(
            client,
            mission_id,
            lambda body: (body.get("pending_question") or {}).get("question_id")
            == "confirm_green_red",
        )
        again = await client.post(
            f"/missions/{mission_id}/commands",
            json={
                "command_id": "answer-yellow-again",
                "type": "answer",
                "payload": {"question_id": "add_yellow_purple", "answer": "no"},
            },
            headers=AUTH,
        )
        assert again.status_code == 409
        record = app.state.store.get(mission_id)
        assert record.answers["add_yellow_purple"] == "yes"
        await _answer_questions(client, mission_id, {"confirm_green_red": "yes"})
