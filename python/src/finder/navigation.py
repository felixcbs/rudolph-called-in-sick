"""Closed-loop routing with obstacle checks, passage rules, and stall detection."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Any

from finder.pose_watch import PoseWatch, require_fresh_pose

MARGIN_M = 0.35
SPEED_MPS = 0.4
YAW_RATE = 0.6
PREPARED_SPEED_MPS = 0.6
PREPARED_YAW_RATE = 1.0
MAX_SPEED_MPS = 0.8
MAX_YAW_RATE = 1.2
TOLERANCE_M = 0.3
CLOSE_M = 0.4
CONTROL_DT_S = 0.1
TURN_START_RAD = math.radians(8)
TURN_STOP_RAD = math.radians(8)
TURN_LIMIT_S = 10.0
MIN_TURN_RATE = 0.25
PHOTO_HEADING_RAD = math.radians(3)
WAYPOINT_ARRIVE_M = 0.30
WAYPOINT_TIMEOUT_S = 15.0
SLOW_RADIUS_M = 0.5
PROGRESS_M = 0.2
PROGRESS_WINDOW_S = 15.0
STATUS_PERIOD_S = 10.0
PASSAGE_A = (2.2, -1.1)
PASSAGE_B = (3.8, -1.1)
DIVIDER_X = 3.0
# Horizontal field of view. The catalog value 88.5072 is treated as vertical.
CAMERA_FOV_DEG = 120.0


@dataclass(frozen=True)
class Box:
    name: str
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    def inflated(self, margin: float) -> Box:
        return Box(
            self.name,
            self.min_x - margin,
            self.min_y - margin,
            self.max_x + margin,
            self.max_y + margin,
        )

    def contains(self, x: float, y: float) -> bool:
        return self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y


# Measured scene bounds from the Cyberwave environment. Floor is omitted.
OBSTACLES = [
    Box("wall-west", -3.05, -2.55, -2.95, 2.55),
    Box("wall-east", 6.95, -2.55, 7.05, 2.55),
    Box("wall-north", -3.00, 2.45, 7.00, 2.55),
    Box("wall-south", -3.00, -2.55, 7.00, -2.45),
    Box("divider-north", 2.95, -0.30, 3.05, 2.50),
    Box("divider-south", 2.95, -2.50, 3.05, -1.90),
    Box("sofa-seat", 1.00, 1.65, 2.60, 2.35),
    Box("sofa-back", 1.00, 2.195, 2.60, 2.345),
    Box("fireplace-body", 6.50, 0.30, 6.90, 1.70),
    Box("tree", -2.70, 1.20, -1.70, 2.20),
    Box("present-red", -1.70, 0.90, -1.30, 1.30),
    Box("present-yellow", 1.40, 1.00, 1.80, 1.40),
    Box("present-blue", 5.70, -0.40, 6.10, 0.00),
]

PRESENTS = [
    Box("present-red", -1.73, 0.87, -1.27, 1.33),
    Box("present-yellow", 1.37, 0.97, 1.83, 1.43),
    Box("present-blue", 5.67, -0.43, 6.13, 0.03),
]


class RouteBlocked(RuntimeError):
    """Raised when a straight leg intersects an inflated obstacle."""


class RouteStalled(RuntimeError):
    """Raised when two consecutive motion bursts barely move the robot."""


def configured_speed_mps(default: float = SPEED_MPS) -> float:
    raw = os.environ.get("FINDER_SPEED_MPS", "").strip()
    value = float(raw) if raw else default
    return min(MAX_SPEED_MPS, max(0.15, value))


def configured_yaw_rate(default: float = YAW_RATE) -> float:
    raw = os.environ.get("FINDER_YAW_RATE", "").strip()
    value = float(raw) if raw else default
    return min(MAX_YAW_RATE, max(0.25, value))


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(rotation: dict[str, float]) -> float:
    x = float(rotation["x"])
    y = float(rotation["y"])
    z = float(rotation["z"])
    w = float(rotation["w"])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def xy_of(pose: dict[str, dict[str, float]]) -> tuple[float, float]:
    return float(pose["position"]["x"]), float(pose["position"]["y"])


def should_arrive(
    distance_m: float,
    closest_m: float,
    tolerance_m: float = TOLERANCE_M,
) -> bool:
    if distance_m <= tolerance_m:
        return True
    close_m = CLOSE_M if tolerance_m >= TOLERANCE_M else tolerance_m + 0.05
    return closest_m < close_m and distance_m > closest_m + 0.02


def segment_hits_box(
    start: tuple[float, float],
    end: tuple[float, float],
    box: Box,
    samples: int = 80,
) -> bool:
    for index in range(samples + 1):
        t = index / samples
        x = start[0] + (end[0] - start[0]) * t
        y = start[1] + (end[1] - start[1]) * t
        if box.contains(x, y):
            return True
    return False


def blocking_obstacle(
    start: tuple[float, float],
    end: tuple[float, float],
    obstacles: list[Box] | None = None,
    margin: float = MARGIN_M,
    margins: dict[str, float] | None = None,
) -> str | None:
    boxes = obstacles if obstacles is not None else OBSTACLES
    extra = margins or {}
    for box in boxes:
        used = extra.get(box.name, margin)
        if segment_hits_box(start, end, box.inflated(used)):
            return box.name
    return None


def room_of(point: tuple[float, float]) -> str:
    return "left" if point[0] < DIVIDER_X else "right"


def plan_route(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: list[Box] | None = None,
) -> list[tuple[float, float]]:
    if room_of(start) != room_of(goal):
        if room_of(start) == "left":
            waypoints = [PASSAGE_A, PASSAGE_B]
        else:
            waypoints = [PASSAGE_B, PASSAGE_A]
        if goal not in waypoints:
            waypoints.append(goal)
        waypoints = [
            point
            for point in waypoints
            if math.hypot(point[0] - start[0], point[1] - start[1]) > 0.05
        ]
    else:
        waypoints = [goal]

    route = [start]
    current = start
    for target in waypoints:
        blocked = blocking_obstacle(current, target, obstacles=obstacles)
        if blocked is not None:
            raise RouteBlocked(
                f"leg {current} -> {target} blocked by {blocked} with margin {MARGIN_M} m"
            )
        route.append(target)
        current = target
    return route[1:]


def present_corners(box: Box) -> list[tuple[float, float]]:
    return [
        (box.min_x, box.min_y),
        (box.min_x, box.max_y),
        (box.max_x, box.min_y),
        (box.max_x, box.max_y),
        ((box.min_x + box.max_x) / 2, (box.min_y + box.max_y) / 2),
    ]


def line_of_sight_clear(start: tuple[float, float], end: tuple[float, float]) -> bool:
    blockers = [
        box
        for box in OBSTACLES
        if box.name.startswith(("wall-", "divider-", "sofa-", "fireplace-", "tree"))
    ]
    return blocking_obstacle(start, end, obstacles=blockers, margin=0.0) is None


def visible_presents(
    x: float,
    y: float,
    yaw: float,
    fov_deg: float = CAMERA_FOV_DEG,
) -> list[str]:
    half = math.radians(fov_deg) / 2
    seen: list[str] = []
    origin = (x, y)
    for present in PRESENTS:
        for corner in present_corners(present):
            heading = math.atan2(corner[1] - y, corner[0] - x)
            if abs(wrap_angle(heading - yaw)) <= half and line_of_sight_clear(origin, corner):
                seen.append(present.name)
                break
    return seen


class LegTimeout(RuntimeError):
    """Raised when a leg exceeds three times its planned duration."""


class Navigator:
    def __init__(
        self,
        dog: Any,
        watch: PoseWatch | None = None,
        log: Any | None = None,
        steer_while_walking: bool = False,
        obstacles: list[Box] | None = None,
        margin: float = MARGIN_M,
        margins: dict[str, float] | None = None,
        speed_mps: float | None = None,
        yaw_rate: float | None = None,
    ) -> None:
        self.dog = dog
        self.watch = watch or PoseWatch(dog)
        self.watch.start()
        self.log = log
        self.steer_while_walking = steer_while_walking
        self.obstacles = obstacles
        self.margin = margin
        self.margins = margins
        self.speed_mps = SPEED_MPS if speed_mps is None else speed_mps
        self.yaw_rate = YAW_RATE if yaw_rate is None else yaw_rate
        self.leg_name = "idle"
        self._started_s = time.monotonic()
        self._last_status_s = 0.0
        self._progress_origin: tuple[float, float] | None = None
        self._progress_started_s = 0.0
        self.track_events: list[dict[str, float | str]] = []
        self.last_turn_error_deg = 0.0
        self.steer_while_walking = False
        from finder.motion_loop import MotionLoop

        self.motion = MotionLoop(dog)
        self.motion.on_command = self._on_motion_command
        self.motion.start()
        self.watchdog: Any = None
        self._turn_started_s = 0.0
        self.abort_turn: Any = None  # callable, True ends a running turn at once

    def pose(self) -> dict[str, dict[str, float]]:
        motion_pose = self.motion.pose()
        age = self.motion.pose_age_s()
        if motion_pose is not None and age is not None and age <= 0.30:
            return motion_pose
        return require_fresh_pose(self.watch)

    def stop(self) -> None:
        self.watch.motion_active = False
        self.motion.stop()

    def brake(self) -> None:
        self.watch.motion_active = False
        self.motion.brake()

    def hard_stop(self) -> None:
        self.watch.motion_active = False
        self.motion.hard_stop()

    def close(self) -> None:
        self.motion.close()

    def _turn_rate(self, error: float) -> float:
        if abs(error) >= math.radians(20):
            rate = self.yaw_rate
        else:
            slowed = max(MIN_TURN_RATE, self.yaw_rate * abs(error) / math.radians(20))
            rate = max(MIN_TURN_RATE, min(self.yaw_rate, slowed))
        if self._turn_started_s > 0.0 and time.monotonic() - self._turn_started_s < 0.30:
            return min(0.5, rate)
        return rate

    def turn_to(
        self,
        target_yaw: float,
        timeout_s: float = TURN_LIMIT_S,
        stop_rad: float | None = None,
    ) -> float:
        limit = TURN_STOP_RAD if stop_rad is None else stop_rad
        timeout_s = min(float(timeout_s), TURN_LIMIT_S)
        error = self._turn_until(target_yaw, timeout_s, limit)
        self.last_turn_error_deg = abs(math.degrees(error))
        return self.last_turn_error_deg

    def _turn_until(self, target_yaw: float, timeout_s: float, limit: float) -> float:
        started = time.monotonic()
        error = 0.0
        try:
            try:
                self.motion.stand_before_turn(self.abort_turn)
            except Exception as exc:
                from finder.motion_loop import MotionError, RobotFell

                if isinstance(exc, (MotionError, RobotFell)):
                    print(f"motion error: {exc}", flush=True)
                raise
            started = time.monotonic()
            self._turn_started_s = started
            while True:
                if self.abort_turn is not None and self.abort_turn():
                    return error
                if self.motion.fell_failed:
                    from finder.motion_loop import RobotFell

                    raise RobotFell("robot fell")
                if self.motion.fallen or self.motion.recovering:
                    time.sleep(CONTROL_DT_S)
                    continue
                if self.motion.tilt_deg() > 12.0:
                    time.sleep(CONTROL_DT_S)
                    continue
                if time.monotonic() - started > timeout_s:
                    raise LegTimeout(f"turn exceeded {timeout_s:.0f}s")
                pose = self.pose()
                current = yaw_from_quaternion(pose["rotation"])
                error = wrap_angle(target_yaw - current)
                self._log_step(pose, None, None, 0.0, error, f"turn:{error:.3f}")
                if abs(error) <= limit:
                    return error
                self._send_turn(error, self._turn_rate(error))
                time.sleep(CONTROL_DT_S)
        finally:
            self.stop()

    def go_to_direct(
        self,
        x: float,
        y: float,
        timeout_s: float | None = None,
        arrive_m: float | None = None,
    ) -> dict[str, dict[str, float]]:
        start = xy_of(self.pose())
        blocked = blocking_obstacle(
            start,
            (x, y),
            obstacles=self.obstacles,
            margin=self.margin,
            margins=self.margins,
        )
        if blocked is not None:
            raise RouteBlocked(
                f"leg {start} -> {(x, y)} blocked by {blocked} with margin {MARGIN_M} m"
            )
        planned = timeout_s
        if planned is None:
            planned = 3.0 * max(
                1.0, math.hypot(x - start[0], y - start[1]) / self.speed_mps + 4.0
            )
        started = time.monotonic()
        self._progress_origin = start
        self._progress_started_s = started
        closest = math.hypot(x - start[0], y - start[1])
        arrive = WAYPOINT_ARRIVE_M if arrive_m is None else arrive_m
        turning = False
        try:
            pose = self.pose()
            px, py = xy_of(pose)
            target_yaw = math.atan2(y - py, x - px)
            error = wrap_angle(target_yaw - yaw_from_quaternion(pose["rotation"]))
            if abs(error) > TURN_START_RAD:
                self.turn_to(target_yaw, timeout_s=TURN_LIMIT_S)
            while True:
                if time.monotonic() - started > planned:
                    raise LegTimeout(f"leg to {(x, y)} exceeded {planned:.1f}s")
                pose = self.pose()
                px, py = xy_of(pose)
                dist = math.hypot(x - px, y - py)
                closest = min(closest, dist)
                target_yaw = math.atan2(y - py, x - px)
                error = wrap_angle(target_yaw - yaw_from_quaternion(pose["rotation"]))
                passed = _passed_along(start, (x, y), (px, py))
                near_then_left = closest <= arrive and dist > closest + 0.02
                if dist <= arrive or passed or near_then_left:
                    self.brake()
                    self._log_step(pose, x, y, dist, error, "arrive")
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline and not self.motion.stopped():
                        time.sleep(CONTROL_DT_S)
                    return self.pose()
                if abs(error) > TURN_START_RAD:
                    turning = True
                if turning:
                    self.turn_to(target_yaw, timeout_s=TURN_LIMIT_S)
                    turning = False
                    continue
                from finder.motion_loop import brake_distance_m

                predicted = self.motion.predicted_xy()
                if predicted is not None:
                    dist = math.hypot(x - predicted[0], y - predicted[1])
                brake_m = brake_distance_m(
                    self.speed_mps, self.motion.brake_end_mps, self.motion.brake_time_s
                )
                if dist <= max(arrive, brake_m):
                    self.brake()
                    self._log_step(pose, x, y, dist, error, "brake")
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline and not self.motion.stopped():
                        time.sleep(CONTROL_DT_S)
                    return self.pose()
                slow_radius = max(SLOW_RADIUS_M, self.speed_mps)
                speed = (
                    self.speed_mps
                    if dist > slow_radius
                    else max(0.15, self.speed_mps * dist / slow_radius)
                )
                command = f"move:{speed:.2f}:0.00"
                self._send_walk(speed, 0.0)
                self._check_progress((px, py), walking=True)
                self._log_step(pose, x, y, dist, error, command)
                self._status(dist)
                time.sleep(CONTROL_DT_S)
        finally:
            self.stop()

    def go_to(self, x: float, y: float) -> dict[str, dict[str, float]]:
        start = xy_of(self.pose())
        for waypoint in plan_route(start, (x, y), obstacles=self.obstacles):
            self.go_to_direct(waypoint[0], waypoint[1])
        return self.pose()

    def look_at(self, look: tuple[float, float]) -> dict[str, dict[str, float]]:
        px, py = xy_of(self.pose())
        target = math.atan2(look[1] - py, look[0] - px)
        self.turn_to(target, timeout_s=TURN_LIMIT_S)
        pose = self.pose()
        error = abs(wrap_angle(target - yaw_from_quaternion(pose["rotation"])))
        if error > PHOTO_HEADING_RAD:
            raise LegTimeout(
                f"final heading error {math.degrees(error):.1f} deg exceeds 3 deg"
            )
        return pose

    def _send_walk(self, linear_x: float, angular_z: float) -> None:
        self.watch.motion_active = True
        if self.motion.fell_failed:
            from finder.motion_loop import RobotFell

            raise RobotFell("robot fell")
        self.motion.walk(linear_x)

    def _send_turn(self, error: float, rate: float) -> None:
        self.watch.motion_active = True
        command = "turn_left" if error > 0 else "turn_right"
        self.motion.turn(command, rate)

    def _send_turn_pulse(self, command: str, rate: float) -> None:
        self.watch.motion_active = True
        self.motion.pulse(self.speed_mps, command, rate)

    def _check_progress(self, current: tuple[float, float], *, walking: bool) -> None:
        if not walking:
            self._progress_origin = current
            self._progress_started_s = time.monotonic()
            return
        if self._progress_origin is None:
            self._progress_origin = current
            self._progress_started_s = time.monotonic()
            return
        moved = math.hypot(
            current[0] - self._progress_origin[0],
            current[1] - self._progress_origin[1],
        )
        if moved >= PROGRESS_M:
            self._progress_origin = current
            self._progress_started_s = time.monotonic()
            return
        if time.monotonic() - self._progress_started_s >= PROGRESS_WINDOW_S:
            self.hard_stop()
            raise RouteStalled(
                f"walking progress {moved:.3f} m in {PROGRESS_WINDOW_S:.0f}s; route aborted"
            )

    def _on_motion_command(self, command: str) -> None:
        pose = self.motion.pose()
        if pose is None:
            return
        self._log_step(pose, None, None, 0.0, 0.0, command)

    def _log_step(
        self,
        pose: dict[str, dict[str, float]],
        target_x: float | None,
        target_y: float | None,
        distance_m: float,
        heading_error_rad: float,
        command: str,
    ) -> None:
        if self.log is None:
            return
        x, y = xy_of(pose)
        age = self.watch.age_s()
        self.log.write(
            {
                "time_s": f"{time.monotonic() - self._started_s:.3f}",
                "x": f"{x:.4f}",
                "y": f"{y:.4f}",
                "z": f"{float(pose['position']['z']):.4f}",
                "yaw_rad": f"{yaw_from_quaternion(pose['rotation']):.4f}",
                "pose_age_s": "" if age is None else f"{age:.3f}",
                "message_time_s": (
                    "" if self.watch.message_time_s is None else f"{self.watch.message_time_s:.3f}"
                ),
                "receive_time_s": (
                    "" if self.watch.receive_time_s is None else f"{self.watch.receive_time_s:.3f}"
                ),
                "target_x": "" if target_x is None else f"{target_x:.4f}",
                "target_y": "" if target_y is None else f"{target_y:.4f}",
                "distance_m": f"{distance_m:.4f}",
                "heading_error_rad": f"{heading_error_rad:.4f}",
                "command": command,
            }
        )

    def _status(self, distance_m: float) -> None:
        now = time.monotonic()
        if now - self._last_status_s < STATUS_PERIOD_S:
            return
        self._last_status_s = now
        print(
            f"status t={now - self._started_s:.1f}s leg={self.leg_name} "
            f"dist={distance_m:.2f}m speed={self.speed_mps:.2f}m/s",
            flush=True,
        )


def _passed_along(
    start: tuple[float, float],
    goal: tuple[float, float],
    pose: tuple[float, float],
) -> bool:
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    length2 = dx * dx + dy * dy
    if length2 <= 1e-9:
        return False
    t = ((pose[0] - start[0]) * dx + (pose[1] - start[1]) * dy) / length2
    if t < 1.0:
        return False
    proj_x = start[0] + t * dx
    proj_y = start[1] + t * dy
    return math.hypot(pose[0] - proj_x, pose[1] - proj_y) <= WAYPOINT_ARRIVE_M
