"""Local page and plant mock story. Public API only."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from httpx import ASGITransport, AsyncClient

from finder.api import create_app
from finder.plant_mock import plant_mock_runtime

TOKEN = "local-dev-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ORDER_TEXT = (
    "Find the blue crate with white ribbon for order 2412. "
    "Hint from Santa: Probably in rework, otherwise still in goods receipt."
)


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


async def test_local_page_is_served() -> None:
    os.environ["FINDER_API_TOKEN"] = TOKEN
    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Approve" in response.text
        assert "Reject" in response.text
        assert "/chat" in response.text
        assert 'type="password"' in response.text
        assert 'src="/map"' in response.text
        assert "Settings" in response.text
        assert "Details" in response.text
        assert "<details open>" not in response.text
        assert 'id="camera"' in response.text
        assert "cameraStrip" not in response.text
        assert "Show robot log" in response.text
        assert "mapLegend" in response.text
        assert "boot()" in response.text
        assert "Simulation remaining" in response.text
        assert "toLocaleTimeString" in response.text
        assert "cameraLoop" in response.text
        assert "AbortController" in response.text
        assert "3000" in response.text
        assert "setInterval(refreshLiveCamera" not in response.text
        assert "overflow: hidden" in response.text
        assert "object-fit: contain" in response.text
        assert "Change the stock record?" in response.text
        assert 'id="start"' not in response.text
        assert "Santa:" not in response.text
        assert "Order 2412" not in response.text
        assert "id=\"stop\"" in response.text
        default_map = await client.get("/map")
        assert default_map.status_code == 200
        assert default_map.headers["content-type"] == "image/jpeg"
        assert default_map.content[:2] == b"\xff\xd8"


async def test_plant_mock_plays_the_complete_story() -> None:
    os.environ["FINDER_API_TOKEN"] = TOKEN
    os.environ["FINDER_HEARTBEAT_S"] = "0.4"
    store, runtime = plant_mock_runtime()
    app = create_app(store=store, start_mission=runtime.run, title="plant mock")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        created = await client.post("/missions", headers=AUTH, json={"text": ORDER_TEXT})
        mission_id = created.json()["mission_id"]
        await _wait_until(
            client,
            mission_id,
            lambda item: item["status"] == "waiting" and item["pending_question"] is not None,
        )
        await client.post(
            f"/missions/{mission_id}/commands",
            headers=AUTH,
            json={
                "command_id": "approve-mock",
                "type": "answer",
                "payload": {"question_id": "approve_location", "answer": "yes"},
            },
        )
        finished = await _wait_until(client, mission_id, lambda item: item["outcome"] is not None)
        assert finished["outcome"] == "completed"
        stream = await client.get(f"/missions/{mission_id}/events", headers=AUTH)
        events = _events_from_sse(stream.text)
        types = [event["type"] for event in events]
        assert "order_context" in types
        assert "plan_updated" in types
        assert "search_update" in types
        assert "proposal" in types
        findings = [
            event["payload"]["text"]
            for event in events
            if event["type"] == "finding"
        ]
        assert any("goods receipt" in text for text in findings)
        crate = next(item for item in finished["items"] if item["item_id"] == "crate-2412")
        assert crate["status"] == "found"
        assert crate["location"] == "goods receipt"
