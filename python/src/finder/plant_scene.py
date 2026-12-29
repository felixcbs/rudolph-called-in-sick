"""Hall map for search. Geometry comes from the hall file, not from constants."""

from __future__ import annotations

import math

from finder.hall_map import (
    area_entry,
    area_exit,
    area_names,
    areas,
    current_hall,
    furniture,
    hall_rect,
    racks,
    standing_barrels,
    start_heading_deg,
    start_xy,
    walls,
)
from finder.navigation import Box

SCENE_NAME = "north-pole-plant"
BARREL_MARGIN_M = 0.50
CLEARANCE_M = 0.55


HALL: dict[str, float] = {}
START_XY: tuple[float, float] = (0.0, 0.0)
START_YAW_RAD = 0.0
FLOOR_TEST_GOAL = (0.0, -1.0)
AREAS: dict[str, dict[str, float]] = {}
WALLS: list[Box] = []
FURNITURE: list[Box] = []
STANDING_BARRELS: list[Box] = []
OBSTACLES: list[Box] = []
OBSTACLE_MARGINS: dict[str, float] = {}
TRANSIT: dict[str, tuple[float, float]] = {}
AREA_TRANSIT: dict[str, str] = {}
EXIT_WAYPOINTS: dict[str, list[tuple[float, float]]] = {}
PHOTO_VIEWPOINTS: dict[str, tuple[float, float, float]] = {}
KNOWN_LANDMARKS: dict[str, tuple[str, tuple[float, float]]] = {}


def refresh_scene() -> None:
    hall = current_hall()
    HALL.clear()
    HALL.update(hall_rect())
    global START_XY, START_YAW_RAD
    START_XY = start_xy()
    START_YAW_RAD = math.radians(start_heading_deg())
    AREAS.clear()
    AREAS.update(
        {
            name: {
                "min_x": info["min_x"],
                "max_x": info["max_x"],
                "min_y": info["min_y"],
                "max_y": info["max_y"],
            }
            for name, info in areas().items()
        }
    )
    WALLS[:] = walls()
    FURNITURE[:] = furniture()
    STANDING_BARRELS[:] = standing_barrels()
    OBSTACLES[:] = [*WALLS, *FURNITURE]
    OBSTACLE_MARGINS.clear()
    OBSTACLE_MARGINS.update({box.name: BARREL_MARGIN_M for box in STANDING_BARRELS})
    TRANSIT.clear()
    TRANSIT.update({name: area_exit(name) for name in area_names()})
    if "staging" in TRANSIT:
        TRANSIT.setdefault("centre", TRANSIT["staging"])
    if "rework" in TRANSIT:
        TRANSIT.setdefault("west", area_exit("rework"))
    if "goods receipt" in TRANSIT:
        TRANSIT.setdefault("east", area_exit("goods receipt"))
    AREA_TRANSIT.clear()
    AREA_TRANSIT.update({name: name for name in area_names()})
    EXIT_WAYPOINTS.clear()
    EXIT_WAYPOINTS.update({name: [area_exit(name)] for name in area_names()})
    _ = hall, racks, area_entry


refresh_scene()


def box_distance(x: float, y: float, box: Box) -> float:
    dx = 0.0 if box.min_x <= x <= box.max_x else min(abs(x - box.min_x), abs(x - box.max_x))
    dy = 0.0 if box.min_y <= y <= box.max_y else min(abs(y - box.min_y), abs(y - box.max_y))
    if box.min_x <= x <= box.max_x and box.min_y <= y <= box.max_y:
        return 0.0
    if box.min_x <= x <= box.max_x:
        return dy
    if box.min_y <= y <= box.max_y:
        return dx
    return math.hypot(dx, dy)


def clearance_m(x: float, y: float) -> float:
    refresh_scene()
    return min(box_distance(x, y, box) for box in OBSTACLES)
