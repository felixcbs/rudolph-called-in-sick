"""Hall geometry loaded from a hall file. Search keeps no hall constants."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from finder.hall_io import ROOT, hall_bounds, load_hall
from finder.navigation import Box

DEFAULT_HALL_FILE = ROOT / "halls" / "original.json"
_CURRENT: dict[str, Any] | None = None
_CURRENT_PATH: Path | None = None


def hall_file() -> Path:
    if _CURRENT_PATH is not None:
        return _CURRENT_PATH
    raw = os.environ.get("FINDER_HALL_FILE", "").strip()
    if raw:
        path = Path(raw)
        return path if path.is_absolute() else (ROOT / path)
    return DEFAULT_HALL_FILE


def set_hall_file(path: str | Path) -> dict[str, Any]:
    global _CURRENT, _CURRENT_PATH
    hall_path = Path(path)
    if not hall_path.is_absolute():
        hall_path = (ROOT / hall_path).resolve()
    _CURRENT_PATH = hall_path
    _CURRENT = load_hall(_CURRENT_PATH)
    os.environ["FINDER_HALL_FILE"] = str(_CURRENT_PATH)
    return _CURRENT


def current_hall() -> dict[str, Any]:
    global _CURRENT, _CURRENT_PATH
    path = hall_file()
    if _CURRENT is None or _CURRENT_PATH != path:
        _CURRENT_PATH = path
        _CURRENT = load_hall(path)
    return _CURRENT


def hall_box(item: dict[str, Any], name: str | None = None) -> Box:
    return Box(
        str(name or item.get("name") or "box"),
        float(item["min_x"]),
        float(item["min_y"]),
        float(item["max_x"]),
        float(item["max_y"]),
    )


def walls() -> list[Box]:
    return [hall_box(wall) for wall in current_hall().get("walls") or []]


def furniture() -> list[Box]:
    return [hall_box(item) for item in current_hall().get("furniture") or []]


def standing_barrels() -> list[Box]:
    return [
        box
        for box in furniture()
        if box.name.startswith("barrel-") or box.name.startswith("standing-barrel")
    ]


def racks() -> list[Box]:
    return [box for box in furniture() if "rack" in box.name]


def areas() -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for area in current_hall().get("areas") or []:
        name = str(area["name"])
        rows[name] = {
            "min_x": float(area["min_x"]),
            "min_y": float(area["min_y"]),
            "max_x": float(area["max_x"]),
            "max_y": float(area["max_y"]),
            "entry": area.get("entry"),
            "end": area.get("end"),
            "via": area.get("via"),
            "door": area.get("door"),
            "front": area.get("front"),
            "photos": area.get("photos") or [],
        }
    return rows


def area_names() -> list[str]:
    return list(areas())


def start_xy() -> tuple[float, float]:
    start = current_hall().get("start") or [0.0, 0.0, 0.0]
    return (float(start[0]), float(start[1]))


def start_heading_deg() -> float:
    start = current_hall().get("start") or [0.0, 0.0, 0.0]
    return float(start[2]) if len(start) > 2 else 0.0


def hall_rect() -> dict[str, float]:
    return hall_bounds(current_hall())


def walkways() -> list[dict[str, Any]]:
    return list(current_hall().get("walkways") or [])


def _key(x: float, y: float) -> tuple[float, float]:
    return (round(float(x), 3), round(float(y), 3))


def _on_walk(x: float, y: float, x1: float, y1: float, x2: float, y2: float) -> bool:
    if abs(x1 - x2) < 1e-6:
        return abs(x - x1) <= 0.08 and min(y1, y2) - 0.08 <= y <= max(y1, y2) + 0.08
    if abs(y1 - y2) < 1e-6:
        return abs(y - y1) <= 0.08 and min(x1, x2) - 0.08 <= x <= max(x1, x2) + 0.08
    return False


def _photo_nodes() -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for info in areas().values():
        for photo in info.get("photos") or []:
            points.append(_key(photo[0], photo[1]))
    return points


def walk_graph() -> dict[tuple[float, float], list[tuple[float, float]]]:
    graph: dict[tuple[float, float], list[tuple[float, float]]] = {}
    photos = _photo_nodes()
    for walk in walkways():
        x1, y1 = float(walk["x1"]), float(walk["y1"])
        x2, y2 = float(walk["x2"]), float(walk["y2"])
        points = [_key(x1, y1), _key(x2, y2)]
        for photo in photos:
            if _on_walk(photo[0], photo[1], x1, y1, x2, y2):
                points.append(photo)
        unique: list[tuple[float, float]] = []
        for point in points:
            if point not in unique:
                unique.append(point)
        unique.sort(key=lambda point: (point[0] - x1) * (x2 - x1) + (point[1] - y1) * (y2 - y1))
        for first, second in zip(unique, unique[1:], strict=False):
            graph.setdefault(first, []).append(second)
            graph.setdefault(second, []).append(first)
    return graph


def nearest_node(x: float, y: float) -> tuple[float, float]:
    graph = walk_graph()
    if not graph:
        return (x, y)
    return min(graph, key=lambda node: math.hypot(node[0] - x, node[1] - y))


def nearest_on_walkway(x: float, y: float) -> tuple[float, float, float]:
    best = (x, y, 1e9)
    for walk in walkways():
        x1, y1, x2, y2 = float(walk["x1"]), float(walk["y1"]), float(walk["x2"]), float(walk["y2"])
        dx, dy = x2 - x1, y2 - y1
        length2 = dx * dx + dy * dy
        if length2 <= 1e-12:
            px, py = x1, y1
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / length2))
            px, py = x1 + t * dx, y1 + t * dy
        dist = math.hypot(x - px, y - py)
        if dist < best[2]:
            best = (px, py, dist)
    return best


def shortest_nodes(
    start: tuple[float, float], goal: tuple[float, float]
) -> list[tuple[float, float]]:
    graph = walk_graph()
    source = nearest_node(*start)
    target = nearest_node(*goal)
    if source == target:
        return [source]
    prev: dict[tuple[float, float], tuple[float, float] | None] = {source: None}
    queue = [source]
    while queue:
        node = queue.pop(0)
        for nxt in graph.get(node, []):
            if nxt in prev:
                continue
            prev[nxt] = node
            if nxt == target:
                path = [target]
                while path[-1] != source:
                    parent = prev[path[-1]]
                    assert parent is not None
                    path.append(parent)
                path.reverse()
                return path
            queue.append(nxt)
    return [source, target]


MAX_STEP_M = 2.0
DOOR_OFFSET_M = 0.6


def _round_pt(x: float, y: float) -> tuple[float, float]:
    return (round(float(x), 3), round(float(y), 3))


def _walk_direction_at(x: float, y: float) -> tuple[float, float]:
    best = (1.0, 0.0)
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
            length = math.sqrt(length2)
            best = (dx / length, dy / length)
            best_d = dist
    return best


def door_line_points() -> list[tuple[float, float]]:
    """One point 0.6 m before and one 0.6 m behind every door, on the walkway."""
    points: list[tuple[float, float]] = []
    for x0, y0, x1, y1 in door_openings():
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        px, py, _dist = nearest_on_walkway(cx, cy)
        ux, uy = _walk_direction_at(px, py)
        for sign in (-1.0, 1.0):
            qx, qy, _ = nearest_on_walkway(px + sign * DOOR_OFFSET_M * ux, py + sign * DOOR_OFFSET_M * uy)
            points.append(_round_pt(qx, qy))
    return points


def walkway_path(start: tuple[float, float], goal: tuple[float, float]) -> list[tuple[float, float]]:
    nodes = shortest_nodes(start, goal)
    path: list[tuple[float, float]] = []
    snapped_start = nearest_on_walkway(*start)
    if math.hypot(start[0] - snapped_start[0], start[1] - snapped_start[1]) > 0.10:
        path.append(_round_pt(snapped_start[0], snapped_start[1]))
    for node in nodes:
        if not path or math.hypot(path[-1][0] - node[0], path[-1][1] - node[1]) > 1e-3:
            path.append(node)
    snapped_goal = nearest_on_walkway(*goal)
    goal_pt = _round_pt(snapped_goal[0], snapped_goal[1])
    if not path or math.hypot(path[-1][0] - goal_pt[0], path[-1][1] - goal_pt[1]) > 1e-3:
        path.append(goal_pt)
    origin = _round_pt(snapped_start[0], snapped_start[1])
    while len(path) >= 2:
        index = 0
        while index < len(path) and math.hypot(path[index][0] - origin[0], path[index][1] - origin[1]) < 1e-3:
            index += 1
        if index + 1 >= len(path):
            break
        first = (path[index][0] - origin[0], path[index][1] - origin[1])
        second = (path[index + 1][0] - origin[0], path[index + 1][1] - origin[1])
        if first[0] * second[0] + first[1] * second[1] < 0.0:
            path.pop(index)
            continue
        break
    return path


def walkway_length_m(start: tuple[float, float], goal: tuple[float, float]) -> float:
    points = [start, *walkway_path(start, goal)]
    total = 0.0
    for first, second in zip(points, points[1:], strict=False):
        total += math.hypot(second[0] - first[0], second[1] - first[1])
    return total


def area_photos(area: str, current_heading_deg: float = 90.0) -> list[tuple[float, float, float]]:
    photos = [
        (float(row[0]), float(row[1]), float(row[2]))
        for row in areas().get(area, {}).get("photos") or []
    ]
    if areas().get(area, {}).get("door"):
        return photos
    same_spot = len({(photo[0], photo[1]) for photo in photos}) == 1
    if not same_spot or len(photos) < 2:
        return photos
    from itertools import permutations

    def delta(first: float, second: float) -> float:
        return abs((second - first + 180.0) % 360.0 - 180.0)

    headings = [photo[2] for photo in photos]
    best: tuple[float, tuple[float, ...]] | None = None
    for order in permutations(headings):
        cost = 0.0
        cursor = current_heading_deg
        for heading in order:
            cost += delta(cursor, heading)
            cursor = heading
        if best is None or cost < best[0]:
            best = (cost, order)
    chosen = best[1] if best is not None else tuple(headings)
    by_heading = {photo[2]: photo for photo in photos}
    return [by_heading[heading] for heading in chosen]


def area_entry(area: str) -> tuple[float, float]:
    info = areas()[area]
    photos = area_photos(area, 90.0)
    if photos:
        return (photos[0][0], photos[0][1])
    if info.get("entry"):
        return (float(info["entry"][0]), float(info["entry"][1]))
    if info.get("front"):
        return (float(info["front"][0]), float(info["front"][1]))
    return (
        0.5 * (info["min_x"] + info["max_x"]),
        0.5 * (info["min_y"] + info["max_y"]),
    )


def area_exit(area: str) -> tuple[float, float]:
    info = areas()[area]
    if info.get("entry"):
        return (float(info["entry"][0]), float(info["entry"][1]))
    if info.get("front"):
        return (float(info["front"][0]), float(info["front"][1]))
    return area_entry(area)


def point_in_area(x: float, y: float, area: str) -> bool:
    bounds = areas()[area]
    return bounds["min_x"] <= x <= bounds["max_x"] and bounds["min_y"] <= y <= bounds["max_y"]


def area_at(x: float, y: float) -> str | None:
    for name in area_names():
        if point_in_area(x, y, name):
            return name
    return None


def door_openings() -> list[tuple[float, float, float, float]]:
    doors = []
    for info in areas().values():
        door = info.get("door")
        if door and len(door) >= 4:
            doors.append((float(door[0]), float(door[1]), float(door[2]), float(door[3])))
    return doors


def in_door(x: float, y: float, pad: float = 0.12) -> bool:
    for x0, y0, x1, y1 in door_openings():
        min_x, max_x = min(x0, x1) - pad, max(x0, x1) + pad
        min_y, max_y = min(y0, y1) - pad, max(y0, y1) + pad
        if min_x <= x <= max_x and min_y <= y <= max_y:
            return True
    return False


def via_on_way(start_area: str | None, goal: str, inspected: list[str]) -> str | None:
    info = areas().get(goal) or {}
    via = info.get("via")
    if via and via not in inspected:
        return str(via)
    return None
