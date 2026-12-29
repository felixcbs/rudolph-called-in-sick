"""Fresh-frame capture tests with a delayed fake camera. No network."""

from __future__ import annotations

import math

import numpy as np

from finder.camera import (
    capture_fresh_frame,
    fetch_frame,
    require_front_camera,
    views_match,
    wait_until_heading_still,
)
from finder.pose_watch import PoseWatch


class FakeDog:
    def __init__(self) -> None:
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.locomotion = self
        self.frame_yaw = 0.0
        self.delay_s = 1.0
        self.turned_at: float | None = None
        self.now = 0.0

    def get_pose(self) -> dict[str, dict[str, float]]:
        half = self.yaw / 2.0
        return {
            "position": {"x": self.x, "y": self.y, "z": 0.32},
            "rotation": {"x": 0.0, "y": 0.0, "z": math.sin(half), "w": math.cos(half)},
        }

    def stop(self) -> None:
        return None

    def turn_left_now(self) -> None:
        self.yaw = math.pi
        self.turned_at = self.now

    def get_frame(self, *_args, **_kwargs):
        if self.turned_at is not None and self.now - self.turned_at >= self.delay_s:
            self.frame_yaw = self.yaw
        color = 40 if self.frame_yaw < 1.0 else 200
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        image[:, :] = (color, color, color)
        return image


def test_mission_code_only_accepts_front_camera() -> None:
    assert require_front_camera("front_camera") == "front_camera"
    try:
        require_front_camera("color_camera")
    except ValueError as exc:
        assert "front camera" in str(exc)
    else:
        raise AssertionError("overhead camera must be rejected")
    try:
        fetch_frame(FakeDog(), sensor_id="color_camera")
    except ValueError as exc:
        assert "front camera" in str(exc)
    else:
        raise AssertionError("fetch_frame must reject a non-front camera")


def test_views_match_detects_changed_scene() -> None:
    first = np.zeros((8, 8, 3), dtype=np.uint8)
    second = np.full((8, 8, 3), 40, dtype=np.uint8)
    assert views_match(first, first)
    assert not views_match(first, second)


def test_delayed_camera_waits_for_the_new_view(monkeypatch) -> None:
    dog = FakeDog()
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        clock["now"] += seconds
        dog.now = clock["now"]

    monkeypatch.setattr("finder.camera.time.monotonic", fake_monotonic)
    monkeypatch.setattr("finder.camera.time.sleep", fake_sleep)
    monkeypatch.setattr("finder.pose_watch.time.monotonic", fake_monotonic)
    dog.turn_left_now()
    watch = PoseWatch(dog)
    watch.start()
    frame, info = capture_fresh_frame(dog, watch)
    assert info["pair_checked"] is True
    assert int(frame[0, 0, 0]) == 200
    assert clock["now"] >= 2.5
    assert clock["now"] <= 20.0
    assert info["standing_s"] >= 2.5
    assert info["heading_deg"] is not None
    assert info["standstill_unix"] is not None
    assert info["frame_unix"] is not None


def test_heading_still_ignores_small_position_jitter(monkeypatch) -> None:
    dog = FakeDog()
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        clock["now"] += seconds
        dog.now = clock["now"]
        dog.x += 0.02

    monkeypatch.setattr("finder.camera.time.monotonic", fake_monotonic)
    monkeypatch.setattr("finder.camera.time.sleep", fake_sleep)
    monkeypatch.setattr("finder.pose_watch.time.monotonic", fake_monotonic)
    watch = PoseWatch(dog)
    watch.start()
    wait_until_heading_still(watch)
    assert clock["now"] >= 0.50
    assert clock["now"] < 1.0


def test_slow_frame_fetch_stays_inside_the_photo_limit(monkeypatch) -> None:
    dog = FakeDog()
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        clock["now"] += seconds
        dog.now = clock["now"]

    def slow_frame(*_args, **_kwargs):
        return None

    monkeypatch.setattr("finder.camera.time.monotonic", fake_monotonic)
    monkeypatch.setattr("finder.camera.time.sleep", fake_sleep)
    monkeypatch.setattr("finder.pose_watch.time.monotonic", fake_monotonic)
    dog.get_frame = slow_frame
    watch = PoseWatch(dog)
    watch.start()
    try:
        capture_fresh_frame(dog, watch)
    except TimeoutError:
        pass
    assert clock["now"] <= 20.5
