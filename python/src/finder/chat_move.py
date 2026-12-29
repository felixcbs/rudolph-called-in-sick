"""Small chat moves. Forward and back stay on the navigation map."""

from __future__ import annotations

import math
from typing import Any

from finder.hall_io import hall_bounds
from finder.hall_map import current_hall
from finder.hall_walk import clearance_m
from finder.navigation import MARGIN_M

MAX_STEP_M = 3.0


def step_xy(pose: dict[str, float], distance_m: float) -> tuple[float, float]:
    heading = math.radians(float(pose.get("yaw_deg") or 0.0))
    return (
        float(pose["x"]) + distance_m * math.cos(heading),
        float(pose["y"]) + distance_m * math.sin(heading),
    )


def path_free(
    start: tuple[float, float],
    goal: tuple[float, float],
) -> tuple[bool, str]:
    hall = current_hall()
    bounds = hall_bounds(hall)
    span = math.hypot(goal[0] - start[0], goal[1] - start[1])
    steps = max(4, int(span / 0.1) + 1)
    for index in range(steps + 1):
        t = index / steps
        x = start[0] + (goal[0] - start[0]) * t
        y = start[1] + (goal[1] - start[1]) * t
        if not (
            bounds["min_x"] + MARGIN_M <= x <= bounds["max_x"] - MARGIN_M
            and bounds["min_y"] + MARGIN_M <= y <= bounds["max_y"] - MARGIN_M
        ):
            return False, "the target is outside the hall"
        if clearance_m(hall, x, y) < MARGIN_M:
            if index == steps:
                return False, "the target is not free"
            return False, "the way is not free"
    return True, ""


def heading_after_turn(pose: dict[str, Any], direction: str) -> float:
    yaw = float(pose.get("yaw_deg") or 0.0)
    name = direction.strip().lower()
    if name in {"left", "links"}:
        return yaw + 90.0
    if name in {"right", "rechts"}:
        return yaw - 90.0
    return yaw + 180.0
