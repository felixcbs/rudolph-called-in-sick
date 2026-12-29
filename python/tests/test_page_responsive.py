"""Page endpoints stay fast while the camera preview is slow. No simulation."""

from __future__ import annotations

import asyncio
import os
import time

import numpy as np
from httpx import ASGITransport, AsyncClient

from finder.api import create_app
from finder.plant_live import LivePlantRobot
from finder.vision import encode_jpeg

TOKEN = "local-dev-token"


def _jpeg() -> bytes:
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    image[:, :] = (40, 80, 120)
    return encode_jpeg(image)


async def test_slow_preview_does_not_block_page_endpoints() -> None:
    os.environ["FINDER_API_TOKEN"] = TOKEN
    stored: dict[str, bytes | None] = {"jpeg": None}
    preview_started = asyncio.Event()

    def camera_frame() -> bytes:
        data = stored["jpeg"]
        if not data:
            raise RuntimeError("camera is not ready")
        return data

    def slow_preview() -> bytes:
        preview_started.set()
        time.sleep(10.0)
        return _jpeg()

    app = create_app(
        camera_frame=camera_frame,
        health_state=lambda: "ready",
        title="responsive",
    )

    async def fill_preview() -> None:
        jpeg = await asyncio.to_thread(slow_preview)
        stored["jpeg"] = jpeg

    task = asyncio.create_task(fill_preview())
    await preview_started.wait()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            for path in ("/health", "/local-session", "/", "/map"):
                started = time.monotonic()
                response = await client.get(path)
                elapsed = time.monotonic() - started
                assert response.status_code == 200, path
                assert elapsed < 1.0, f"{path} took {elapsed:.2f} s"
            started = time.monotonic()
            camera = await client.get("/camera")
            elapsed = time.monotonic() - started
            assert camera.status_code == 503
            assert elapsed < 1.0
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def test_camera_returns_stored_image_without_waiting() -> None:
    jpeg = _jpeg()
    app = create_app(camera_frame=lambda: jpeg, health_state=lambda: "ready")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        started = time.monotonic()
        response = await client.get("/camera")
        elapsed = time.monotonic() - started
        assert response.status_code == 200
        assert response.content[:2] == b"\xff\xd8"
        assert elapsed < 1.0


def test_preview_fetches_the_newest_frame_without_standstill(monkeypatch) -> None:
    robot = LivePlantRobot()
    robot.dog = object()
    seen: dict[str, float] = {}

    def fake_fetch(dog, timeout_s=None):
        seen["timeout_s"] = float(timeout_s)
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        return frame, 1

    def fail_fresh(*_args, **_kwargs):
        raise AssertionError("preview must not wait for standstill")

    monkeypatch.setattr("finder.camera.fetch_frame", fake_fetch)
    monkeypatch.setattr("finder.camera.capture_fresh_frame", fail_fresh)
    monkeypatch.setattr("finder.plant_live.capture_fresh_frame", fail_fresh)
    frame = robot.preview()
    assert frame.shape == (8, 8, 3)
    assert seen["timeout_s"] == 2.0
