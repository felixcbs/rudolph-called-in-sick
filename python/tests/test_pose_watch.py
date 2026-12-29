"""Pose wait, stability, and lost-pose tests. No network."""

from __future__ import annotations

import pytest

from finder.navigation import Navigator
from finder.pose_watch import (
    PoseLost,
    PoseWatch,
    wait_for_first_pose,
    wait_until_stable,
)


class FakeLocomotion:
    def __init__(self) -> None:
        self.stops = 0

    def stop(self) -> None:
        self.stops += 1


class FakeDog:
    def __init__(self) -> None:
        self.pose_value: dict[str, dict[str, float]] | None = None
        self.locomotion = FakeLocomotion()
        self.reads = 0

    def get_pose(self) -> dict[str, dict[str, float]] | None:
        self.reads += 1
        return self.pose_value

    def set_pose(self, x: float, y: float, z: float = 0.3) -> None:
        self.pose_value = {
            "position": {"x": x, "y": y, "z": z},
            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        }


def test_first_pose_prints_elapsed_and_stops_once_after_90s(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dog = FakeDog()
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        clock["now"] += seconds
        if clock["now"] >= 91.0:
            dog.set_pose(0.5, -1.8)

    monkeypatch.setattr("finder.pose_watch.time.monotonic", fake_monotonic)
    monkeypatch.setattr("finder.pose_watch.time.sleep", fake_sleep)
    pose = wait_for_first_pose(dog, timeout_s=240.0)
    assert pose["position"]["x"] == 0.5
    assert dog.locomotion.stops == 1
    assert "first pose after 91.0s" in capsys.readouterr().out


def test_stable_pose_requires_five_fresh_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    dog = FakeDog()
    dog.set_pose(0.5, -1.8, z=0.3)
    watch = PoseWatch(dog)
    watch.start()
    monkeypatch.setattr("finder.pose_watch.time.sleep", lambda _s: None)
    pose = wait_until_stable(watch, timeout_s=10.0)
    assert pose["position"]["z"] == 0.3


def test_older_message_timestamp_does_not_replace_newer() -> None:
    import time

    dog = FakeDog()
    watch = PoseWatch(dog)
    newer = time.time()
    watch._on_position_payload({"timestamp_ms": newer * 1000.0})
    watch._on_position_payload({"timestamp_ms": (newer - 1.0) * 1000.0})
    assert watch.message_time_s == newer


def test_lost_pose_halts_then_aborts(monkeypatch: pytest.MonkeyPatch) -> None:
    dog = FakeDog()
    nav = Navigator(dog)
    nav.watch.motion_active = True
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        clock["now"] += seconds

    monkeypatch.setattr("finder.pose_watch.time.monotonic", fake_monotonic)
    monkeypatch.setattr("finder.pose_watch.time.sleep", fake_sleep)
    with pytest.raises(PoseLost):
        nav.pose()
    assert dog.locomotion.stops >= 1
