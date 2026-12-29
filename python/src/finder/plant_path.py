"""Planned plant walk on the marked walkways. No true crate or barrel poses."""

from __future__ import annotations

import math

from finder.navigation import Box
from finder.hall_map import racks, start_xy, walls
from finder.plant_scene import EXIT_WAYPOINTS
from finder.plant_views import area_entry
from finder.plant_walkways import nearest_on_walkway, on_walkway, walkway_path


def path_blockers():
    return [*walls(), *racks()]


def _same(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-6


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _clean(pose: tuple[float, float], points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    last = pose
    for point in points:
        if not _same(last, point):
            cleaned.append(point)
            last = point
    return cleaned


def approach_waypoints(
    area: str,
    pose: tuple[float, float],
) -> list[tuple[float, float]]:
    return _clean(pose, walkway_path(pose, area_entry(area)))


def exit_waypoints(area: str) -> list[tuple[float, float]]:
    return [EXIT_WAYPOINTS[area][-1]]


def path_to_area(
    area: str,
    pose: tuple[float, float],
) -> list[tuple[float, float]]:
    return [pose, *approach_waypoints(area, pose)]


def path_to_transit(
    area: str,
    pose: tuple[float, float],
) -> list[tuple[float, float]]:
    target = EXIT_WAYPOINTS[area][-1]
    return [pose, *_clean(pose, walkway_path(pose, target))]


def published_path(
    pose: tuple[float, float],
    *,
    path_kind: str,
    current_area: str | None,
    next_area: str | None,
) -> list[tuple[float, float]]:
    """Path from the live pose along the walkways. Leave on the same line."""
    if path_kind == "none":
        return []
    points: list[tuple[float, float]] = [pose]
    cursor = pose
    leaving = current_area if current_area and current_area != next_area else None
    if path_kind == "transit":
        leaving = current_area
    if leaving:
        for point in walkway_path(cursor, EXIT_WAYPOINTS[leaving][-1]):
            if not _same(points[-1], point):
                points.append(point)
                cursor = point
    if next_area and (path_kind == "area" or path_kind == "transit"):
        if path_kind == "transit" and next_area == current_area:
            next_area = None
        if next_area:
            for point in approach_waypoints(next_area, cursor):
                if not _same(points[-1], point):
                    points.append(point)
                    cursor = point
    if path_kind == "transit" and current_area and len(points) == 1:
        for point in walkway_path(pose, EXIT_WAYPOINTS[current_area][-1]):
            if not _same(points[-1], point):
                points.append(point)
    return points


def planned_walk(
    areas: list[str],
    start: tuple[float, float] | None = None,
) -> list[tuple[float, float]]:
    start = start if start is not None else start_xy()
    path = [start]
    pose = start
    for area in areas:
        for point in approach_waypoints(area, pose):
            path.append(point)
            pose = point
        target = EXIT_WAYPOINTS[area][-1]
        for point in walkway_path(pose, target):
            if not _same(pose, point):
                path.append(point)
                pose = point
    return path


def segment_hits_box(
    start: tuple[float, float],
    end: tuple[float, float],
    box: Box,
    *,
    step_m: float = 0.05,
) -> bool:
    distance = math.hypot(end[0] - start[0], end[1] - start[1])
    steps = max(1, int(math.ceil(distance / step_m)))
    for index in range(steps + 1):
        t = index / steps
        x = start[0] + (end[0] - start[0]) * t
        y = start[1] + (end[1] - start[1]) * t
        if box.min_x <= x <= box.max_x and box.min_y <= y <= box.max_y:
            return True
    return False


def path_crosses_wall_or_rack(path: list[tuple[float, float]]) -> str | None:
    snapped = []
    for point in path:
        if on_walkway(*point, 0.20):
            hit = nearest_on_walkway(*point)
            snapped.append((hit.x, hit.y))
        else:
            snapped.append(point)
    for start, end in zip(snapped, snapped[1:], strict=False):
        for box in path_blockers():
            if segment_hits_box(start, end, box):
                return box.name
    return None


def path_leaves_walkway(path: list[tuple[float, float]], tolerance_m: float = 0.20) -> bool:
    for start, end in zip(path, path[1:], strict=False):
        distance = _dist(start, end)
        steps = max(1, int(math.ceil(distance / 0.05)))
        for index in range(steps + 1):
            t = index / steps
            x = start[0] + (end[0] - start[0]) * t
            y = start[1] + (end[1] - start[1]) * t
            if not on_walkway(x, y, tolerance_m):
                return True
    return False
