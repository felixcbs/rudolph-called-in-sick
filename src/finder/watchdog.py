"""Stop the robot when pose, line, yaw, or height leave the safe band."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

from finder.hall_map import nearest_on_walkway, walkways
from finder.navigation import yaw_from_quaternion, wrap_angle
from finder.pose_watch import PoseWatch, read_pose

LINE_M = 0.40
YAW_OFF_RAD = math.radians(50)
Z_HI = 0.42
POSE_AGE_S = 0.5


def _path_yaw(x: float, y: float) -> float:
    best = 0.0
    best_d = 1e9
    for walk in walkways():
        x1, y1, x2, y2 = float(walk["x1"]), float(walk["y1"]), float(walk["x2"]), float(walk["y2"])
        dx, dy = x2 - x1, y2 - y1
        length2 = dx * dx + dy * dy
        if length2 <= 1e-12:
            continue
        t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / length2))
        px, py = x1 + t * dx, y1 + t * dy
        dist = math.hypot(x - px, y - py)
        if dist < best_d:
            best_d = dist
            best = math.atan2(dy, dx)
    return best


class Watchdog:
    def __init__(self, dog: Any, watch: PoseWatch) -> None:
        self.dog = dog
        self.watch = watch
        self.stop_flag = threading.Event()
        self.tripped = threading.Event()
        self.reason = ""
        self.turning = False
        self.recovering = False
        self.armed = False
        self.goto_mode = False
        self.path_yaw: float | None = None
        self.walking = False
        self.motion: Any = None
        self._last_xy: tuple[float, float] | None = None
        self._last_xy_s: float | None = None
        self._thread = threading.Thread(target=self._run, name="watchdog", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.stop_flag.set()
        self._thread.join(timeout=2.0)

    def halt(self, reason: str) -> None:
        if not self.tripped.is_set():
            self.reason = reason
            self.tripped.set()
            print(f"WATCHDOG {reason}", flush=True)
        motion = getattr(self, "motion", None)
        for _ in range(8):
            try:
                if motion is not None:
                    motion.hard_stop()
                else:
                    self.dog.locomotion.stop()
            except Exception:
                pass
            time.sleep(0.05)

    def _run(self) -> None:
        while not self.stop_flag.is_set():
            pose = self.watch.current()
            if self.watch.last_update_s is None:
                age = None
            else:
                age = time.monotonic() - self.watch.last_update_s
            if age is None or age > 0.20:
                fresh = read_pose(self.dog)
                if fresh is not None:
                    self.watch._store(fresh)
                    pose = fresh
                    age = 0.0
            if pose is None or age is None or age > POSE_AGE_S:
                self.halt(f"pose age {age}")
                time.sleep(0.05)
                continue
            x = float(pose["position"]["x"])
            y = float(pose["position"]["y"])
            z = float(pose["position"]["z"])
            yaw = yaw_from_quaternion(pose["rotation"])
            motion = self.motion
            if motion is not None and motion.fell_failed:
                self.halt("robot fell")
                time.sleep(0.05)
                continue
            if motion is not None and (motion.recovering or motion.fallen):
                time.sleep(0.05)
                continue
            _px, _py, side = nearest_on_walkway(x, y)
            if not self.goto_mode and not self.recovering and side > LINE_M:
                self.halt(f"line {side:.3f} m")
            elif z > Z_HI:
                self.halt(f"z {z:.3f} m")
            elif (
                not self.goto_mode
                and self.armed
                and self.walking
                and not self.turning
                and not self.recovering
            ):
                now = time.monotonic()
                moving = False
                if self._last_xy is not None and self._last_xy_s is not None:
                    dt = max(1e-3, now - self._last_xy_s)
                    speed = math.hypot(x - self._last_xy[0], y - self._last_xy[1]) / dt
                    moving = speed > 0.05
                if self._last_xy_s is None or now - self._last_xy_s >= 0.30:
                    self._last_xy = (x, y)
                    self._last_xy_s = now
                if moving:
                    path_yaw = self.path_yaw if self.path_yaw is not None else _path_yaw(x, y)
                    off = min(
                        abs(wrap_angle(yaw - path_yaw)),
                        abs(wrap_angle(yaw - path_yaw - math.pi)),
                    )
                    if off > YAW_OFF_RAD:
                        self.halt(f"yaw {math.degrees(off):.1f} deg")
            time.sleep(0.05)
