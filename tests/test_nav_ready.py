"""Navigation ready probe and failed mission status. No simulation."""

from __future__ import annotations

from finder.events import MissionState
from finder.plant_live import LivePlantRobot
from finder.store import MissionRecord


class FakeNav:
    def __init__(self, answers: list[dict]) -> None:
        self.answers = list(answers)
        self.calls = 0
        self._status_results: dict = {}

    def _ensure_status_subscription(self) -> None:
        return None

    def goto(self, _target):
        self.calls += 1
        if self.answers:
            answer = self.answers.pop(0)
        else:
            answer = {"status": "completed", "action_id": "a1"}
        action_id = str(answer.get("action_id") or "")
        status = str(answer.get("status") or "")
        if action_id and status in {"queued", "accepted", "running", "completed"}:
            self._status_results[action_id] = {
                "action_id": action_id,
                "status": "completed"
                if status != "queued"
                else str(answer.get("final_status") or "completed"),
                "message": str(answer.get("message") or ""),
            }
        return answer


class FakeDog:
    def __init__(self, answers: list[dict]) -> None:
        self.navigation = FakeNav(answers)


def test_navigation_ready_retries_until_the_server_answers(monkeypatch) -> None:
    robot = LivePlantRobot()
    robot.dog = FakeDog(
        [
            {"error": "Nav2 FollowWaypoints action server 'follow_waypoints' is not available"},
            {
                "status": "queued",
                "action_id": "a1",
                "final_status": "failed",
                "message": "Nav2 FollowWaypoints action server 'follow_waypoints' is not available; navigation could not start",  # noqa: E501
            },
            {"status": "completed", "action_id": "a2"},
        ]
    )
    robot.pose = lambda: {"x": 1.0, "y": 2.0, "yaw_deg": 0.0}  # type: ignore[method-assign]
    robot._goto_log = None
    sleeps: list[float] = []
    monkeypatch.setattr("finder.plant_live.time.sleep", lambda seconds: sleeps.append(seconds))
    robot._wait_for_navigation()
    assert robot.dog.navigation.calls == 3
    assert sleeps == [5.0, 5.0]
    assert robot.nav_ready_s is not None


LOCALIZATION_WAIT = "Nav2 is stopping or waiting for verified localization; retry when ready."


def test_navigation_ready_retries_localization_wait_message(monkeypatch) -> None:
    robot = LivePlantRobot()
    robot.dog = FakeDog(
        [
            {
                "status": "queued",
                "action_id": "a1",
                "final_status": "failed",
                "message": LOCALIZATION_WAIT,
            },
            {"status": "completed", "action_id": "a2"},
        ]
    )
    robot.pose = lambda: {"x": 1.0, "y": 2.0, "yaw_deg": 0.0}  # type: ignore[method-assign]
    robot._goto_log = None
    sleeps: list[float] = []
    monkeypatch.setattr("finder.plant_live.time.sleep", lambda seconds: sleeps.append(seconds))
    robot._wait_for_navigation()
    assert robot.dog.navigation.calls == 2
    assert sleeps == [5.0]
    assert robot.nav_ready_s is not None


class FakePoseNav:
    def pose(self) -> dict:
        return {
            "position": {"x": 1.0, "y": 2.0, "z": 0.32},
            "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
        }


def test_goto_retries_localization_wait_when_robot_stands(monkeypatch) -> None:
    robot = LivePlantRobot()
    robot.dog = FakeDog(
        [
            {
                "status": "queued",
                "action_id": "g1",
                "final_status": "failed",
                "message": LOCALIZATION_WAIT,
            },
            {"status": "completed", "action_id": "g2"},
        ]
    )
    robot.nav = FakePoseNav()
    robot.pose = lambda: {"x": 1.0, "y": 2.0, "yaw_deg": 0.0}  # type: ignore[method-assign]
    robot._goto_log = None
    robot._movable_boxes = []
    sleeps: list[float] = []
    monkeypatch.setattr("finder.plant_live.time.sleep", lambda seconds: sleeps.append(seconds))
    monkeypatch.setattr("finder.hall_map.current_hall", lambda: {})
    monkeypatch.setattr("finder.hall_walk.clearance_m", lambda *_args, **_kwargs: 1.0)
    robot._goto(1.5, 2.5, "staging")
    assert robot.dog.navigation.calls == 2
    assert 5.0 in sleeps


def test_failed_goto_status_is_failed_with_a_reason() -> None:
    record = MissionRecord(
        mission_id="m1",
        text="find",
        expected_items=[],
        search_points=[],
        route=[],
        items={},
    )
    record.status = "failed"
    record.outcome = "failed"
    record.reason = "navigation status failed"
    state = record.snapshot()
    assert isinstance(state, MissionState)
    assert state.status == "failed"
    assert state.reason == "navigation status failed"
