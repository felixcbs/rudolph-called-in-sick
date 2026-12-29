"""Camera frames after the robot has stood still.

Wait until the robot stands, then wait 2.5 s and take the newest frame.
Give up after 20 s. The direction check uses the standstill heading.
"""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from finder.navigation import yaw_from_quaternion
from finder.pose_watch import PoseWatch, require_fresh_pose

HEADING_HOLD_S = 0.50
HEADING_STABLE_DEG = 1.0
PHOTO_LIMIT_S = 20.00
STANDSTILL_WAIT_S = 2.50
STANDSTILL_MOVE_M = 0.02
STABLE_MOVE_M = 0.01
VIEW_MATCH_MAX = 8.0
FRAME_TIMEOUT_S = 20.0
SENSOR_ID = "front_camera"
MISSION_CAMERA_SENSORS = frozenset({SENSOR_ID})


def require_front_camera(sensor_id: str) -> str:
    """Mission photos may only come from the robot front camera."""
    if sensor_id not in MISSION_CAMERA_SENSORS:
        raise ValueError("mission code only accepts the robot front camera")
    return sensor_id


def views_match(first: np.ndarray, second: np.ndarray, max_mean: float = VIEW_MATCH_MAX) -> bool:
    if first.shape != second.shape:
        return False
    delta = np.mean(np.abs(first.astype(np.float32) - second.astype(np.float32)))
    return float(delta) <= max_mean


def wait_until_heading_still(
    watch: PoseWatch,
    *,
    hold_s: float = HEADING_HOLD_S,
    timeout_s: float = PHOTO_LIMIT_S,
) -> dict[str, dict[str, float]]:
    deadline = time.monotonic() + timeout_s
    window_start = time.monotonic()
    origin_yaw: float | None = None
    last_pose: dict[str, dict[str, float]] | None = None
    while time.monotonic() < deadline:
        pose = require_fresh_pose(watch)
        last_pose = pose
        yaw = yaw_from_quaternion(pose["rotation"])
        if origin_yaw is None:
            origin_yaw = yaw
            window_start = time.monotonic()
        else:
            turned = abs(math.atan2(math.sin(yaw - origin_yaw), math.cos(yaw - origin_yaw)))
            if turned > math.radians(HEADING_STABLE_DEG):
                origin_yaw = yaw
                window_start = time.monotonic()
            elif time.monotonic() - window_start >= hold_s:
                return pose
        time.sleep(0.05)
    if last_pose is None:
        raise TimeoutError("pose did not become still")
    raise TimeoutError("heading kept moving")


def _decode_jpeg(payload: bytes) -> np.ndarray:
    array = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("failed to decode camera JPEG")
    return frame


def fetch_frame(
    dog: Any,
    sensor_id: str = SENSOR_ID,
    timeout_s: float | None = None,
) -> tuple[np.ndarray, int | None]:
    """Return a BGR frame and a generation counter when the platform provides one."""
    sensor_id = require_front_camera(sensor_id)
    client = getattr(dog, "client", None)
    twins = getattr(client, "twins", None)
    getter = getattr(twins, "get_latest_frame", None)
    uuid = getattr(dog, "uuid", None)
    limit = FRAME_TIMEOUT_S if timeout_s is None else max(0.05, timeout_s)
    if callable(getter) and uuid:
        getter_kwargs: dict[str, Any] = {
            "sensor_id": sensor_id,
            "source_type": "sim",
            "return_headers": True,
        }
        if timeout_s is not None:
            getter_kwargs["_request_timeout"] = limit
        try:
            payload = getter(uuid, **getter_kwargs)
        except TypeError:
            payload = None
        if isinstance(payload, tuple) and len(payload) == 2:
            jpeg, meta = payload
            generation = None
            if isinstance(meta, dict) and meta.get("generation") is not None:
                generation = int(meta["generation"])
            return _decode_jpeg(jpeg), generation
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        frame = dog.get_frame("numpy", sensor_id=sensor_id)
        if frame is not None:
            return frame, None
        time.sleep(0.2)
    raise TimeoutError("No camera frame")


def _watch_pose(watch: PoseWatch) -> dict[str, float]:
    pose = require_fresh_pose(watch)
    yaw = yaw_from_quaternion(pose["rotation"])
    return {
        "x": float(pose["position"]["x"]),
        "y": float(pose["position"]["y"]),
        "z": float(pose["position"]["z"]),
        "yaw_deg": math.degrees(yaw),
    }


def capture_fresh_frame(
    dog: Any,
    watch: PoseWatch,
    *,
    sensor_id: str = SENSOR_ID,
    settle: bool = True,
    motion: Any = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stand still, wait 2.5 s, then return the newest frame. Limit 20 s."""
    sensor_id = require_front_camera(sensor_id)
    started = time.monotonic()
    deadline = started + PHOTO_LIMIT_S
    info: dict[str, Any] = {
        "generation": None,
        "pair_checked": False,
        "standing_s": 0.0,
        "fresh": False,
        "standstill_unix": None,
        "frame_unix": None,
        "heading_deg": None,
        "x": None,
        "y": None,
        "reason": None,
    }
    standstill: dict[str, float] | None = None
    standstill_mono = 0.0
    while time.monotonic() < deadline:
        pose = _watch_pose(watch)
        standing = True
        if motion is not None:
            standing = bool(motion.standing())
        if standstill is None:
            if standing:
                standstill = pose
                standstill_mono = time.monotonic()
                info["standstill_unix"] = time.time()
                info["heading_deg"] = pose["yaw_deg"]
                info["x"] = pose["x"]
                info["y"] = pose["y"]
            time.sleep(0.05)
            continue
        moved = math.hypot(pose["x"] - standstill["x"], pose["y"] - standstill["y"])
        turned = abs(
            math.atan2(
                math.sin(math.radians(pose["yaw_deg"] - standstill["yaw_deg"])),
                math.cos(math.radians(pose["yaw_deg"] - standstill["yaw_deg"])),
            )
        )
        if (not standing) or moved > STANDSTILL_MOVE_M or turned > math.radians(1.0):
            standstill = None
            info["standstill_unix"] = None
            time.sleep(0.05)
            continue
        if time.monotonic() - standstill_mono < STANDSTILL_WAIT_S:
            time.sleep(0.05)
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        try:
            frame, generation = fetch_frame(dog, sensor_id, timeout_s=remaining)
        except TimeoutError:
            info["reason"] = "no camera frame"
            break
        info["generation"] = generation
        info["pair_checked"] = True
        info["fresh"] = True
        info["frame_unix"] = time.time()
        info["standing_s"] = round(time.monotonic() - standstill_mono, 3)
        info["heading_deg"] = standstill["yaw_deg"]
        info["x"] = standstill["x"]
        info["y"] = standstill["y"]
        return frame, info
    info["standing_s"] = round(min(PHOTO_LIMIT_S, time.monotonic() - started), 3)
    if info["reason"] is None:
        info["reason"] = "photo wait exceeded 20 s"
    raise TimeoutError(str(info["reason"]))
