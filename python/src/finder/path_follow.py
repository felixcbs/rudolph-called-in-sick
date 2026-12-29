"""Follow a walkway polyline with turn pulses. Graph planning stays outside."""

from __future__ import annotations

import math
import time
from typing import Any

from finder.hall_map import door_openings
from finder.motion_loop import brake_distance_m
from finder.navigation import Navigator, wrap_angle, yaw_from_quaternion

SPEED_MPS = 0.6
LOOKAHEAD_M = 1.5
PULSE_ERROR_RAD = math.radians(6)
PULSE_RATE = 1.0
PULSE_MIN_S = 0.15
PULSE_MAX_S = 0.5
PULSE_GAP_S = 0.8
CORNER_RAD = math.radians(45)
TURN_TOL_RAD = math.radians(8)
LINE_M = 0.30
DOOR_LINE_M = 0.20
DOOR_NEAR_M = 1.0
ARRIVE_M = 0.22
CONTROL_DT_S = 0.1
STRAIGHT_STOP_MPS = 0.12
TIMING = {
    "walking_s": 0.0,
    "corner_s": 0.0,
    "correction_s": 0.0,
    "straight_stops": 0,
}


def _heading(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.atan2(b[1] - a[1], b[0] - a[0])


def corners(path: list[tuple[float, float]]) -> list[int]:
    found = []
    for index in range(1, len(path) - 1):
        first = _heading(path[index - 1], path[index])
        second = _heading(path[index], path[index + 1])
        if abs(wrap_angle(second - first)) > CORNER_RAD:
            found.append(index)
    return found


def point_ahead(
    path: list[tuple[float, float]], x: float, y: float, lookahead_m: float
) -> tuple[float, float]:
    if not path:
        return (x, y)
    best_i = 0
    best_t = 0.0
    best_d = 1e9
    for index in range(len(path) - 1):
        ax, ay = path[index]
        bx, by = path[index + 1]
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        if length2 <= 1e-12:
            continue
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / length2))
        px, py = ax + t * dx, ay + t * dy
        dist = math.hypot(x - px, y - py)
        if dist < best_d:
            best_d = dist
            best_i = index
            best_t = t
    remain = lookahead_m
    index = best_i
    t = best_t
    while index < len(path) - 1:
        ax, ay = path[index]
        bx, by = path[index + 1]
        seg = math.hypot(bx - ax, by - ay)
        left = seg * (1.0 - t)
        if remain <= left or index == len(path) - 2:
            use = min(remain, left)
            frac = t + (use / seg if seg > 1e-9 else 0.0)
            return (ax + frac * (bx - ax), ay + frac * (by - ay))
        remain -= left
        index += 1
        t = 0.0
    return path[-1]


def nearest_on_path(
    path: list[tuple[float, float]], x: float, y: float
) -> tuple[float, float, float]:
    best = (x, y, 1e9)
    for start, end in zip(path, path[1:], strict=False):
        dx, dy = end[0] - start[0], end[1] - start[1]
        length2 = dx * dx + dy * dy
        if length2 <= 1e-12:
            px, py = start
        else:
            t = max(0.0, min(1.0, ((x - start[0]) * dx + (y - start[1]) * dy) / length2))
            px, py = start[0] + t * dx, start[1] + t * dy
        dist = math.hypot(x - px, y - py)
        if dist < best[2]:
            best = (px, py, dist)
    return best


def near_door(x: float, y: float) -> bool:
    for x0, y0, x1, y1 in door_openings():
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if math.hypot(x - cx, y - cy) <= DOOR_NEAR_M:
            return True
    return False


def _watchdog(nav: Navigator) -> Any:
    return getattr(nav, "watchdog", None)


def follow_path(nav: Navigator, path: list[tuple[float, float]], timeout_s: float = 90.0) -> None:
    if len(path) < 2:
        return
    pose = nav.pose()
    here = (float(pose["position"]["x"]), float(pose["position"]["y"]))
    trimmed = [here]
    for point in path[1:]:
        if math.hypot(point[0] - trimmed[-1][0], point[1] - trimmed[-1][1]) <= ARRIVE_M:
            if point == path[-1]:
                trimmed.append(point)
            continue
        trimmed.append(point)
    path = trimmed
    if len(path) < 2:
        return
    dog_watch = _watchdog(nav)
    if dog_watch is not None:
        dog_watch.armed = True
    stops = corners(path) + [len(path) - 1]
    start = 0
    for stop in stops:
        segment = path[start : stop + 1]
        if len(segment) >= 2:
            pose = nav.pose()
            yaw = yaw_from_quaternion(pose["rotation"])
            want = _heading(segment[0], segment[-1])
            if abs(wrap_angle(want - yaw)) > TURN_TOL_RAD:
                if dog_watch is not None:
                    dog_watch.turning = True
                turn_started = time.monotonic()
                try:
                    nav.turn_to(want, timeout_s=8.0, stop_rad=TURN_TOL_RAD)
                finally:
                    TIMING["corner_s"] += time.monotonic() - turn_started
                    if dog_watch is not None:
                        dog_watch.turning = False
        walk_started = time.monotonic()
        _follow_segment(nav, segment, timeout_s)
        TIMING["walking_s"] += time.monotonic() - walk_started
        if stop < len(path) - 1:
            nxt = path[stop + 1]
            here = path[stop]
            dog_watch = _watchdog(nav)
            if dog_watch is not None:
                dog_watch.turning = True
            turn_started = time.monotonic()
            try:
                nav.turn_to(_heading(here, nxt), timeout_s=8.0, stop_rad=TURN_TOL_RAD)
            finally:
                TIMING["corner_s"] += time.monotonic() - turn_started
                if dog_watch is not None:
                    dog_watch.turning = False
        start = stop


def _follow_segment(nav: Navigator, path: list[tuple[float, float]], timeout_s: float) -> None:
    goal = path[-1]
    started = time.monotonic()
    last_pulse = 0.0
    _STRAIGHT["fast"] = False
    _STRAIGHT["counted"] = False
    _STRAIGHT["last_count"] = 0
    dog_watch = _watchdog(nav)
    if dog_watch is not None:
        dog_watch.walking = True
        if len(path) >= 2:
            dog_watch.path_yaw = _heading(path[0], path[-1])
    try:
        while True:
            if getattr(nav, "motion", None) is not None and nav.motion.fell_failed:
                from finder.motion_loop import RobotFell

                raise RobotFell("robot fell")
            if getattr(nav, "motion", None) is not None and (
                nav.motion.fallen or nav.motion.recovering
            ):
                nav.hard_stop()
                time.sleep(CONTROL_DT_S)
                continue
            if dog_watch is not None and dog_watch.tripped.is_set():
                raise RuntimeError(dog_watch.reason or "watchdog")
            if time.monotonic() - started > timeout_s:
                raise TimeoutError("path follow timed out")
            pose = nav.pose()
            yaw = yaw_from_quaternion(pose["rotation"])
            predicted = None
            if getattr(nav, "motion", None) is not None:
                predicted = nav.motion.predicted_xy()
            if predicted is None:
                x, y = float(pose["position"]["x"]), float(pose["position"]["y"])
            else:
                x, y = predicted
            remain = math.hypot(goal[0] - x, goal[1] - y)
            speed_now = SPEED_MPS
            if getattr(nav, "motion", None) is not None:
                measured = nav.motion.speed_mps()
                if measured > 0.05:
                    speed_now = measured
            motion = getattr(nav, "motion", None)
            end_mps = 0.15 if motion is None else float(motion.brake_end_mps)
            brake_s = 0.7 if motion is None else float(motion.brake_time_s)
            brake_m = brake_distance_m(speed_now, end_mps, brake_s)
            if remain <= max(ARRIVE_M, brake_m):
                nav.brake()
                _wait_stopped(nav)
                return
            px, py, side = nearest_on_path(path, x, y)
            limit = DOOR_LINE_M if near_door(x, y) else LINE_M
            if side > limit:
                nav.hard_stop()
                if dog_watch is not None:
                    dog_watch.recovering = True
                    dog_watch.turning = True
                    dog_watch.walking = False
                corr_started = time.monotonic()
                try:
                    nav.turn_to(_heading((x, y), (px, py)), timeout_s=8.0, stop_rad=TURN_TOL_RAD)
                    back_until = time.monotonic() + 4.0
                    while time.monotonic() < back_until:
                        pose = nav.pose()
                        x = float(pose["position"]["x"])
                        y = float(pose["position"]["y"])
                        px, py, side = nearest_on_path(path, x, y)
                        if side <= limit:
                            break
                        nav._send_walk(SPEED_MPS, 0.0)
                        time.sleep(CONTROL_DT_S)
                    nav.brake()
                    _wait_stopped(nav)
                finally:
                    TIMING["correction_s"] += time.monotonic() - corr_started
                    if dog_watch is not None:
                        dog_watch.turning = False
                        dog_watch.recovering = False
                        dog_watch.walking = True
                continue
            target = point_ahead(path, x, y, LOOKAHEAD_M)
            want = _heading((x, y), target)
            if dog_watch is not None:
                dog_watch.path_yaw = _heading(path[0], path[-1]) if len(path) >= 2 else want
            error = wrap_angle(want - yaw)
            now = time.monotonic()
            if abs(error) > PULSE_ERROR_RAD and now - last_pulse >= PULSE_GAP_S:
                duration = min(PULSE_MAX_S, max(PULSE_MIN_S, abs(error) / PULSE_RATE * 0.9))
                command = "turn_left" if error > 0 else "turn_right"
                pulse_until = now + duration
                while time.monotonic() < pulse_until:
                    nav._send_walk(SPEED_MPS, 0.0)
                    nav._send_turn_pulse(command, PULSE_RATE)
                    time.sleep(CONTROL_DT_S)
                last_pulse = time.monotonic()
            else:
                nav._send_walk(SPEED_MPS, 0.0)
                time.sleep(CONTROL_DT_S)
            _count_straight_stop(nav, pulsing=abs(error) > PULSE_ERROR_RAD)
    finally:
        if dog_watch is not None:
            dog_watch.walking = False
        nav.brake()
        _wait_stopped(nav)


def _wait_stopped(nav: Navigator, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        motion = getattr(nav, "motion", None)
        if motion is None or motion.stopped():
            return
        time.sleep(CONTROL_DT_S)


_STRAIGHT = {"fast": False, "counted": False, "last_count": 0}


def _count_straight_stop(nav: Navigator, *, pulsing: bool) -> None:
    motion = getattr(nav, "motion", None)
    if motion is None or pulsing:
        return
    count = int(getattr(motion, "new_pose_count", 0))
    if count == _STRAIGHT["last_count"]:
        return
    _STRAIGHT["last_count"] = count
    speed = motion.speed_mps()
    if speed >= STRAIGHT_STOP_MPS:
        _STRAIGHT["fast"] = True
        _STRAIGHT["counted"] = False
        return
    if _STRAIGHT["fast"] and not _STRAIGHT["counted"] and speed < STRAIGHT_STOP_MPS:
        TIMING["straight_stops"] += 1
        _STRAIGHT["counted"] = True
        _STRAIGHT["fast"] = False
