"""Wait for a live pose, then require a short stable window before driving."""

from __future__ import annotations

import math
import time
from typing import Any

POSE_TIMEOUT_S = 240.0
POSE_POLL_S = 1.0
POSE_STOP_AFTER_S = 90.0
POSE_STALE_S = 5.0
POSE_RECOVER_S = 30.0
STABLE_COUNT = 5
STABLE_Z_M = 0.2
STABLE_MOVE_M = 0.02


class PoseLost(RuntimeError):
    """Raised when pose stays missing or stale after a halt and recovery wait."""


def read_pose(dog: Any) -> dict[str, dict[str, float]] | None:
    """Subscribe to pose topics, then read the cached pose without a long wait."""
    pose_handle = getattr(dog, "pose", None)
    if pose_handle is not None and hasattr(pose_handle, "get"):
        view = pose_handle.get(timeout=0.0)
        to_legacy = getattr(view, "to_legacy_pose", None)
        if callable(to_legacy):
            return to_legacy()
    getter = getattr(dog, "get_pose", None)
    if callable(getter):
        return getter()
    return None


def legacy_from_update(pose: Any) -> dict[str, dict[str, float]] | None:
    if pose is None:
        return None
    to_legacy = getattr(pose, "to_legacy_pose", None)
    if callable(to_legacy):
        return to_legacy()
    if isinstance(pose, dict) and "position" in pose:
        return pose
    return None


class PoseWatch:
    def __init__(self, dog: Any) -> None:
        self.dog = dog
        self.latest: dict[str, dict[str, float]] | None = None
        self.last_update_s: float | None = None
        self.receive_time_s: float | None = None
        self.message_time_s: float | None = None
        self.motion_active = False
        self.motion: Any = None
        self.update_count = 0
        self._subscription: Any = None
        self._timestamp_handler: Any = None
        self._started = False

    def start(self) -> None:
        pose = read_pose(self.dog)
        if pose is not None:
            self._store(pose)
        if self._started:
            return
        handle = getattr(self.dog, "pose", None)
        on_update = getattr(handle, "on_update", None)
        if callable(on_update):
            self._subscription = on_update(self._on_pose)
        self._attach_timestamp_listener()
        self._started = True

    def _store(self, pose: dict[str, dict[str, float]]) -> None:
        self.latest = pose
        self.receive_time_s = time.time()
        self.last_update_s = time.monotonic()
        self.update_count += 1

    def _on_pose(self, pose: Any) -> None:
        legacy = legacy_from_update(pose)
        if legacy is not None:
            self._store(legacy)

    def _on_position_payload(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        raw = payload.get("timestamp_ms", payload.get("timestamp"))
        if raw is None:
            return
        value = float(raw)
        message_time_s = value / 1000.0 if value > 1e11 else value
        receive_time_s = time.time()
        if abs(receive_time_s - message_time_s) > 5.0:
            return
        if self.message_time_s is None or message_time_s >= self.message_time_s:
            self.message_time_s = message_time_s
            self.receive_time_s = receive_time_s

    def _attach_timestamp_listener(self) -> None:
        uuid = getattr(self.dog, "uuid", None)
        client = getattr(self.dog, "client", None)
        mqtt = getattr(client, "mqtt", None)
        subscribe = getattr(mqtt, "subscribe", None)
        if not uuid or not callable(subscribe):
            return
        topic = f"cyberwave/twin/{uuid}/position"
        self._timestamp_handler = self._on_position_payload
        try:
            subscribe(topic, self._timestamp_handler, subscriber_key=self._timestamp_handler)
        except TypeError:
            subscribe(topic, self._timestamp_handler)

    def current(self) -> dict[str, dict[str, float]] | None:
        if self.latest is not None:
            if not hasattr(getattr(self.dog, "pose", None), "on_update"):
                pose = read_pose(self.dog)
                if pose is not None:
                    self.latest = pose
                    self.last_update_s = time.monotonic()
                    if self.receive_time_s is None:
                        self.receive_time_s = time.time()
            return self.latest
        pose = read_pose(self.dog)
        if pose is not None:
            self._store(pose)
        return pose

    def age_s(self) -> float | None:
        if self.message_time_s is not None:
            return max(0.0, time.time() - self.message_time_s)
        if self.last_update_s is None:
            return None
        return time.monotonic() - self.last_update_s

    def is_fresh(self, max_age_s: float = POSE_STALE_S) -> bool:
        pose = self.current()
        age = self.age_s()
        return pose is not None and age is not None and age <= max_age_s


def wait_for_first_pose(
    dog: Any,
    timeout_s: float = POSE_TIMEOUT_S,
) -> dict[str, dict[str, float]]:
    started = time.monotonic()
    stopped = False
    while True:
        elapsed = time.monotonic() - started
        pose = read_pose(dog)
        if pose is not None:
            print(f"first pose after {elapsed:.1f}s", flush=True)
            return pose
        if elapsed >= timeout_s:
            raise TimeoutError(f"No pose after {timeout_s:.0f}s")
        if elapsed >= POSE_STOP_AFTER_S and not stopped:
            print("no pose after 90s; sending stop once", flush=True)
            dog.locomotion.stop()
            stopped = True
        time.sleep(POSE_POLL_S)


def wait_until_stable(
    watch: PoseWatch,
    timeout_s: float = POSE_TIMEOUT_S,
) -> dict[str, dict[str, float]]:
    started = time.monotonic()
    consecutive = 0
    previous: tuple[float, float] | None = None
    while time.monotonic() - started < timeout_s:
        pose = watch.current()
        if pose is None or not watch.is_fresh():
            consecutive = 0
            previous = None
            time.sleep(POSE_POLL_S)
            continue
        x = float(pose["position"]["x"])
        y = float(pose["position"]["y"])
        z = float(pose["position"]["z"])
        moved = 0.0 if previous is None else math.hypot(x - previous[0], y - previous[1])
        if z > STABLE_Z_M and moved < STABLE_MOVE_M:
            consecutive += 1
            if consecutive >= STABLE_COUNT:
                print(f"pose stable after {consecutive} fresh samples", flush=True)
                return pose
        else:
            consecutive = 0
        previous = (x, y)
        time.sleep(POSE_POLL_S)
    raise TimeoutError("Pose did not become stable")


def require_fresh_pose(watch: PoseWatch) -> dict[str, dict[str, float]]:
    pose = watch.current()
    if pose is not None and (not watch.motion_active or watch.is_fresh()):
        return pose
    age = watch.age_s()
    age_text = "unknown" if age is None else f"{age:.3f}s"
    print(f"pose lost; halting age={age_text}", flush=True)
    motion = getattr(watch, "motion", None)
    if motion is not None:
        motion.hard_stop()
    else:
        watch.dog.locomotion.stop()
    deadline = time.monotonic() + POSE_RECOVER_S
    while time.monotonic() < deadline:
        if watch.is_fresh():
            pose = watch.current()
            if pose is not None:
                print("pose recovered", flush=True)
                return pose
        time.sleep(POSE_POLL_S)
    raise PoseLost("pose stayed lost for 30s")
