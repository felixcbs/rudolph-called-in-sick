"""Walkways come from the hall file. Search walks only on those lines."""

from __future__ import annotations

from finder.hall_map import (
    nearest_on_walkway as hall_nearest,
    walkway_length_m as hall_length,
    walkway_path as hall_path,
    walkways,
)
from finder.plant_scene import FURNITURE, box_distance

ON_LINE_M = 0.08


class WalkwayHit:
    def __init__(self, name: str, x: float, y: float, distance_m: float) -> None:
        self.name = name
        self.x = x
        self.y = y
        self.distance_m = distance_m


def nearest_on_walkway(x: float, y: float) -> WalkwayHit:
    px, py, dist = hall_nearest(x, y)
    return WalkwayHit("walkway", px, py, dist)


def on_walkway(x: float, y: float, tolerance_m: float = ON_LINE_M) -> bool:
    return nearest_on_walkway(x, y).distance_m <= tolerance_m


def walkway_path(start: tuple[float, float], goal: tuple[float, float]) -> list[tuple[float, float]]:
    return hall_path(start, goal)


def walkway_length_m(start: tuple[float, float], goal: tuple[float, float]) -> float:
    return hall_length(start, goal)


def line_furniture_distances() -> dict[str, list[tuple[str, float]]]:
    distances: dict[str, list[tuple[str, float]]] = {}
    for walk in walkways():
        name = str(walk.get("name") or "walkway")
        rows: list[tuple[str, float]] = []
        for box in FURNITURE:
            nearest = 1e9
            for t_i in range(21):
                t = t_i / 20.0
                x = float(walk["x1"]) + t * (float(walk["x2"]) - float(walk["x1"]))
                y = float(walk["y1"]) + t * (float(walk["y2"]) - float(walk["y1"]))
                nearest = min(nearest, box_distance(x, y, box))
            rows.append((box.name, round(nearest, 3)))
        rows.sort(key=lambda item: item[1])
        distances[name] = rows
    return distances


def walkway_lines() -> dict[str, dict]:
    return {
        str(walk.get("name") or f"walk{index}"): walk
        for index, walk in enumerate(walkways())
    }


WALKWAY_LINES = walkway_lines()
