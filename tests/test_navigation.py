"""Route safety tests. No network."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest

from finder.navigation import (
    PASSAGE_A,
    PASSAGE_B,
    Navigator,
    RouteBlocked,
    RouteStalled,
    blocking_obstacle,
    plan_route,
    should_arrive,
    visible_presents,
)
from finder.pose_watch import PoseWatch, require_fresh_pose


class FakeDog:
    def __init__(self, x: float, y: float, yaw: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.yaw = yaw
        self.locomotion = self
        self.moves = 0
        self.frozen = False

    def get_pose(self) -> dict[str, dict[str, float]]:
        half = self.yaw / 2.0
        return {
            "position": {"x": self.x, "y": self.y, "z": 0.32},
            "rotation": {"x": 0.0, "y": 0.0, "z": math.sin(half), "w": math.cos(half)},
        }

    def move(
        self,
        command: str = "move_forward",
        linear_x: float = 0.0,
        angular_z: float = 0.0,
        duration: float = 0.0,
    ) -> None:
        self.moves += 1
        if self.frozen:
            return
        if command == "turn_left":
            self.yaw += abs(angular_z) * 0.1
            return
        if command == "turn_right":
            self.yaw -= abs(angular_z) * 0.1
            return
        self.yaw += angular_z * 0.1
        self.x += linear_x * 0.1 * math.cos(self.yaw)
        self.y += linear_x * 0.1 * math.sin(self.yaw)

    def turn_left(self, angle: float, duration: float) -> None:
        return None

    def turn_right(self, angle: float, duration: float) -> None:
        return None

    def move_forward(self, distance: float, duration: float) -> None:
        self.moves += 1

    def stop(self) -> None:
        return None


def test_failed_sofa_to_fireplace_leg_routes_through_passage() -> None:
    start = (1.46, -0.02)
    goal = (4.8, 0.4)
    assert blocking_obstacle(start, goal) == "divider-north"
    route = plan_route(start, goal)
    assert route == [PASSAGE_A, PASSAGE_B, goal]


def test_blocked_direct_leg_is_refused() -> None:
    dog = FakeDog(1.46, -0.02)
    nav = Navigator(dog)
    try:
        with pytest.raises(RouteBlocked):
            nav.go_to_direct(4.8, 0.4)
    finally:
        nav.close()


def test_passage_route_works_both_directions() -> None:
    left_to_right = plan_route((1.2, -0.2), (4.8, 0.4))
    right_to_left = plan_route((4.8, 0.4), (1.2, -0.2))
    assert left_to_right[:2] == [PASSAGE_A, PASSAGE_B]
    assert right_to_left[:2] == [PASSAGE_B, PASSAGE_A]


def test_clear_leg_in_left_room_stays_direct() -> None:
    route = plan_route((0.5, -1.8), (-0.6, 0.1))
    assert route == [(-0.6, 0.1)]


def test_blue_present_can_be_visible_from_passage_a() -> None:
    seen = visible_presents(2.2, -1.1, yaw=0.0)
    assert "present-blue" in seen


def test_smooth_drive_reaches_nearby_goal(monkeypatch: pytest.MonkeyPatch) -> None:
    dog = FakeDog(0.5, -1.8, yaw=0.0)
    nav = Navigator(dog)
    try:
        reached = nav.go_to_direct(1.3, -1.8, timeout_s=30.0)
        assert math.hypot(reached["position"]["x"] - 1.3, reached["position"]["y"] + 1.8) <= 0.3
    finally:
        nav.close()


def test_stall_aborts_when_walking_makes_no_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    dog = FakeDog(0.5, -1.8, yaw=math.pi / 2)
    dog.frozen = True
    nav = Navigator(dog)
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        clock["now"] += seconds

    monkeypatch.setattr("finder.navigation.time.sleep", fake_sleep)
    monkeypatch.setattr("finder.navigation.time.monotonic", fake_monotonic)
    monkeypatch.setattr("finder.pose_watch.time.monotonic", fake_monotonic)
    monkeypatch.setattr("finder.pose_watch.time.sleep", fake_sleep)
    try:
        with pytest.raises(RouteStalled):
            nav.go_to_direct(0.5, -1.0, timeout_s=60.0)
    finally:
        nav.close()


def test_standing_robot_keeps_last_pose_when_updates_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dog = FakeDog(0.5, -1.8)
    watch = PoseWatch(dog)
    watch.start()
    watch.last_update_s = 0.0
    watch.motion_active = False
    monkeypatch.setattr("finder.pose_watch.time.monotonic", lambda: 10.0)
    pose = require_fresh_pose(watch)
    assert pose["position"]["x"] == 0.5


def test_replay_run3_tree_path_arrives_on_first_pass() -> None:
    path = Path(__file__).resolve().parent / "fixtures" / "m3_tree_path_control.csv"
    rows = list(csv.DictReader(path.open()))
    samples = [
        (float(row["time_s"]), float(row["x"]), float(row["y"]))
        for row in rows
        if row["target_x"] not in {"", None} and abs(float(row["target_x"]) + 0.67) < 0.01
    ]
    goal = (-0.67, -0.23)
    closest = math.inf
    arrived_at: float | None = None
    for (t0, x0, y0), (t1, x1, y1) in zip(samples, samples[1:], strict=False):
        steps = max(1, int(round((t1 - t0) / 0.1)))
        for index in range(steps + 1):
            alpha = index / steps
            x = x0 + (x1 - x0) * alpha
            y = y0 + (y1 - y0) * alpha
            dist = math.hypot(x - goal[0], y - goal[1])
            closest = min(closest, dist)
            if should_arrive(dist, closest):
                arrived_at = t0 + (t1 - t0) * alpha
                break
        if arrived_at is not None:
            break
    assert arrived_at is not None
    assert arrived_at < 24.0
    assert closest <= 0.3
