"""Pure hall checker. The only judge of a hall. Uses the reference functions."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

from finder.hall_io import (
    REQUIRED_AREAS,
    hall_size,
    load_hall,
    official_plan,
)
from finder.overhead_camera import place_overhead_camera

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hall_check_reference as ref  # noqa: E402

CLEARANCE_M = 0.8
ORIGINAL_CLEARANCE_M = 0.55
TOUR_LIMIT_S = 300.0
VISIBILITY_RATE = 0.85
MAX_SIZE_M = (16.0, 11.0)
SCHEMA_KEYS = ("units", "outer", "walls", "furniture", "areas", "edges", "start")
SNAP_M = 0.08


def _schema_errors(hall: dict[str, Any], schema: dict[str, Any] | None) -> list[str]:
    errors: list[str] = []
    schema = schema or hall.get("schema")
    if not isinstance(schema, dict):
        errors.append("schema is missing")
    else:
        for key in SCHEMA_KEYS:
            if key not in schema:
                errors.append(f"schema is missing {key}")
    for key in ("outer", "walls", "furniture", "areas", "edges", "start"):
        if key not in hall or hall.get(key) in (None, []):
            if key == "furniture" and hall.get("furniture") == []:
                continue
            errors.append(f"hall is missing {key}")
    names = [str(area.get("name")) for area in hall.get("areas") or []]
    if sorted(names) != sorted(REQUIRED_AREAS):
        errors.append("hall must have exactly the five named areas")
    size_x, size_y = hall_size(hall)
    if size_x > MAX_SIZE_M[0] + 1e-6 or size_y > MAX_SIZE_M[1] + 1e-6:
        errors.append("hall is larger than 16 x 11 m")
    outer = hall.get("outer") or []
    for first, second in zip(outer, outer[1:] + outer[:1], strict=False):
        if abs(float(first[0]) - float(second[0])) > 1e-6 and abs(
            float(first[1]) - float(second[1])
        ) > 1e-6:
            errors.append("outer wall is not axis-parallel")
            break
    for wall in hall.get("walls") or []:
        if abs(float(wall["max_x"]) - float(wall["min_x"])) < 1e-9 or abs(
            float(wall["max_y"]) - float(wall["min_y"])
        ) < 1e-9:
            errors.append("wall rectangle is empty")
    areas = list(hall.get("areas") or [])
    for i, first in enumerate(areas):
        for second in areas[i + 1 :]:
            if _overlap(first, second):
                errors.append(
                    f"rooms overlap: {first.get('name')} and {second.get('name')}"
                )
    return errors


def _overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return not (
        float(a["max_x"]) <= float(b["min_x"]) + 1e-6
        or float(b["max_x"]) <= float(a["min_x"]) + 1e-6
        or float(a["max_y"]) <= float(b["min_y"]) + 1e-6
        or float(b["max_y"]) <= float(a["min_y"]) + 1e-6
    )


def _point_in_rect(x: float, y: float, rect: list[float], pad: float = 0.03) -> bool:
    return (
        float(rect[0]) - pad <= x <= float(rect[2]) + pad
        and float(rect[1]) - pad <= y <= float(rect[3]) + pad
    )


def _door_rects(hall: dict[str, Any]) -> list[list[float]]:
    doors = []
    for area in hall.get("areas") or []:
        door = area.get("door")
        if door:
            doors.append([float(v) for v in door])
    return doors


def _walls_closed(hall: dict[str, Any]) -> list[str]:
    outer = hall.get("outer") or []
    if len(outer) < 3:
        return ["walls are not closed"]
    walls = [
        [float(w["min_x"]), float(w["min_y"]), float(w["max_x"]), float(w["max_y"])]
        for w in hall.get("walls") or []
    ]
    doors = _door_rects(hall)
    misses = 0
    samples = 0
    for first, second in zip(outer, outer[1:] + outer[:1], strict=False):
        x1, y1 = float(first[0]), float(first[1])
        x2, y2 = float(second[0]), float(second[1])
        length = math.hypot(x2 - x1, y2 - y1)
        steps = max(1, int(math.ceil(length / 0.10)))
        for i in range(steps + 1):
            t = i / steps
            x = x1 + (x2 - x1) * t
            y = y1 + (y2 - y1) * t
            samples += 1
            covered = any(_point_in_rect(x, y, wall, 0.06) for wall in walls) or any(
                _point_in_rect(x, y, door, 0.06) for door in doors
            )
            if not covered:
                misses += 1
    if misses:
        return [f"walls are not closed ({misses} of {samples} outer samples open)"]
    return []


def _segment_hits_rect(
    x1: float, y1: float, x2: float, y2: float, rect: list[float]
) -> bool:
    steps = max(1, int(math.ceil(math.hypot(x2 - x1, y2 - y1) / 0.04)))
    hits = 0
    for i in range(steps + 1):
        t = i / steps
        x = x1 + (x2 - x1) * t
        y = y1 + (y2 - y1) * t
        if (
            float(rect[0]) + 0.01 < x < float(rect[2]) - 0.01
            and float(rect[1]) + 0.01 < y < float(rect[3]) - 0.01
        ):
            hits += 1
    return hits >= 2


def _door_errors(hall: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    walls = [
        [float(w["min_x"]), float(w["min_y"]), float(w["max_x"]), float(w["max_y"])]
        for w in hall.get("walls") or []
    ]
    doors = _door_rects(hall)
    for index, edge in enumerate(hall.get("edges") or []):
        (x1, y1), (x2, y2) = edge
        for wall_i, wall in enumerate(walls):
            if not _segment_hits_rect(float(x1), float(y1), float(x2), float(y2), wall):
                continue
            mx = 0.5 * (float(x1) + float(x2))
            my = 0.5 * (float(y1) + float(y2))
            in_door = any(_point_in_rect(mx, my, door, 0.15) for door in doors)
            # A crossing is allowed only when the walkway goes through a door gap,
            # which means it should not hit a remaining wall rectangle at all.
            if not in_door:
                errors.append(
                    f"walkway edge{index} crosses wall{wall_i} with no door"
                )
            else:
                errors.append(
                    f"walkway edge{index} crosses wall{wall_i} with no door"
                )
    return errors


def _node_key(x: float, y: float) -> tuple[float, float]:
    return (round(float(x), 3), round(float(y), 3))


def _graph(hall: dict[str, Any]) -> dict[tuple[float, float], set[tuple[float, float]]]:
    graph: dict[tuple[float, float], set[tuple[float, float]]] = {}
    photos = []
    for area in hall.get("areas") or []:
        for photo in area.get("photos") or []:
            photos.append(_node_key(photo[0], photo[1]))
    for edge in hall.get("edges") or []:
        x1, y1 = float(edge[0][0]), float(edge[0][1])
        x2, y2 = float(edge[1][0]), float(edge[1][1])
        points = [_node_key(x1, y1), _node_key(x2, y2)]
        for photo in photos:
            if _on_segment(photo[0], photo[1], x1, y1, x2, y2):
                points.append(photo)
        unique: list[tuple[float, float]] = []
        for point in points:
            if point not in unique:
                unique.append(point)
        unique.sort(key=lambda point: (point[0] - x1) * (x2 - x1) + (point[1] - y1) * (y2 - y1))
        for first, second in zip(unique, unique[1:], strict=False):
            graph.setdefault(first, set()).add(second)
            graph.setdefault(second, set()).add(first)
    # Join endpoints that sit on another segment.
    nodes = list(graph)
    for edge in hall.get("edges") or []:
        x1, y1 = float(edge[0][0]), float(edge[0][1])
        x2, y2 = float(edge[1][0]), float(edge[1][1])
        for node in nodes:
            if _on_segment(node[0], node[1], x1, y1, x2, y2):
                a = _node_key(x1, y1)
                b = _node_key(x2, y2)
                graph.setdefault(node, set()).update({a, b})
                graph.setdefault(a, set()).add(node)
                graph.setdefault(b, set()).add(node)
    return graph


def _on_segment(x: float, y: float, x1: float, y1: float, x2: float, y2: float) -> bool:
    if abs(x1 - x2) < 1e-6:
        return abs(x - x1) <= SNAP_M and min(y1, y2) - SNAP_M <= y <= max(y1, y2) + SNAP_M
    if abs(y1 - y2) < 1e-6:
        return abs(y - y1) <= SNAP_M and min(x1, x2) - SNAP_M <= x <= max(x1, x2) + SNAP_M
    return False


def _nearest(
    graph: dict[tuple[float, float], set[tuple[float, float]]], x: float, y: float
) -> tuple[tuple[float, float] | None, float]:
    best = None
    best_d = 1e9
    for node in graph:
        dist = math.hypot(node[0] - x, node[1] - y)
        if dist < best_d:
            best_d = dist
            best = node
    return best, best_d


def _reachable(
    graph: dict[tuple[float, float], set[tuple[float, float]]],
    start: tuple[float, float],
    goal: tuple[float, float],
) -> bool:
    if start not in graph or goal not in graph:
        return False
    seen = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        if node == goal:
            return True
        for nxt in graph.get(node, ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return False


def _area_point(area: dict[str, Any]) -> tuple[float, float]:
    if area.get("front"):
        return (float(area["front"][0]), float(area["front"][1]))
    if area.get("entry"):
        return (float(area["entry"][0]), float(area["entry"][1]))
    rect = area["rect"]
    return (0.5 * (float(rect[0]) + float(rect[2])), 0.5 * (float(rect[1]) + float(rect[3])))


def _in_area(area: dict[str, Any], x: float, y: float, pad: float = 0.15) -> bool:
    rect = area["rect"]
    return (
        float(rect[0]) - pad <= x <= float(rect[2]) + pad
        and float(rect[1]) - pad <= y <= float(rect[3]) + pad
    )


def _reach_errors(hall: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    graph = _graph(hall)
    start = hall.get("start") or [0.0, 0.0]
    start_node, start_d = _nearest(graph, float(start[0]), float(start[1]))
    if start_node is None or start_d > 0.25:
        errors.append("start is not on a walkway")
        return errors
    for area in hall.get("areas") or []:
        name = str(area["name"])
        px, py = _area_point(area)
        node, dist = _nearest(graph, px, py)
        if node is None or dist > 0.35 or not _reachable(graph, start_node, node):
            errors.append(f"{name} is not reachable")
        for photo in area.get("photos") or []:
            pnode, pdist = _nearest(graph, float(photo[0]), float(photo[1]))
            if (
                pnode is None
                or pdist > 0.35
                or not _reachable(graph, start_node, pnode)
            ):
                errors.append(f"photo in {name} is not reachable")
                break
    return errors


def _via_errors(hall: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    areas = {str(area["name"]): area for area in hall.get("areas") or []}
    graph = _graph(hall)
    start = hall.get("start") or [0.0, 0.0]
    start_node, _ = _nearest(graph, float(start[0]), float(start[1]))
    if start_node is None:
        return errors
    for name, area in areas.items():
        via = area.get("via")
        if not via:
            continue
        if via not in areas:
            errors.append(f"{name} via {via} is unknown")
            continue
        if via == name:
            errors.append(f"{name} via is itself")
            continue
        goal, dist = _nearest(graph, *_area_point(area))
        if goal is None or dist > 0.35 or not _reachable(graph, start_node, goal):
            continue
        # Every path from the start to the room must enter the via area.
        if _reachable_avoiding(graph, start_node, goal, areas[via], area):
            errors.append(f"{name} via {via} is wrong")
        # The via room itself must be reachable.
        via_node, via_dist = _nearest(graph, *_area_point(areas[via]))
        if via_node is None or via_dist > 0.35 or not _reachable(graph, start_node, via_node):
            errors.append(f"{name} via {via} is not reachable")
    return errors


def _reachable_avoiding(
    graph: dict[tuple[float, float], set[tuple[float, float]]],
    start: tuple[float, float],
    goal: tuple[float, float],
    via_area: dict[str, Any],
    target: dict[str, Any],
) -> bool:
    """True when the goal can be reached without entering the via area."""
    seen = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        if node == goal:
            return True
        for nxt in graph.get(node, ()):
            if nxt in seen:
                continue
            if _in_area(via_area, nxt[0], nxt[1]) and not _in_area(target, nxt[0], nxt[1]):
                continue
            seen.add(nxt)
            stack.append(nxt)
    return False


def photo_errors(hall: dict[str, Any]) -> list[str]:
    """Photo positions may come only from photo_rule()."""
    errors: list[str] = []
    plan = official_plan(hall)
    for area in plan.get("areas") or []:
        name = str(area.get("name"))
        photos = area.get("photos")
        if not photos:
            errors.append(f"{name} has no photo positions")
            continue
        expected = ref.photo_rule(area)
        if photos != expected:
            errors.append(f"{name} photo positions are not photo_rule()")
    return errors


def _apply_photos(plan: dict[str, Any]) -> dict[str, Any]:
    for area in plan["areas"]:
        area["photos"] = ref.photo_rule(area)
    return plan


def check_hall(
    hall_file: str | Path,
    *,
    original_exception: bool = False,
    plan_id: str | None = None,
) -> dict[str, Any]:
    hall = load_hall(hall_file, plan_id=plan_id)
    hall_id = str(hall.get("id") or hall.get("name") or "")
    if hall_id == "original":
        original_exception = True
    schema = hall.get("schema")
    errors = _schema_errors(hall, schema if isinstance(schema, dict) else None)
    errors.extend(_walls_closed(hall))
    errors.extend(_door_errors(hall))
    plan = official_plan(hall)
    photo_problems = photo_errors(hall)
    errors.extend(photo_problems)
    if photo_problems:
        return {
            "accepted": False,
            "errors": errors,
            "clearance_m": None,
            "tour": None,
            "visibility": {},
            "camera": None,
        }
    plan = _apply_photos(plan)
    hall["areas"] = plan["areas"]
    errors.extend(_reach_errors(hall))
    errors.extend(_via_errors(hall))
    clear = ref.clearance(plan)
    limit = ORIGINAL_CLEARANCE_M if original_exception else CLEARANCE_M
    if float(clear["walk_min"]) + 1e-6 < limit:
        errors.append(
            f"clearance {clear['walk_min']:.2f} m is under {limit:.2f} m"
            f" ({clear['walk_at']})"
        )
    try:
        timed = ref.times(plan)
        if float(timed["worst_s"]) >= TOUR_LIMIT_S:
            errors.append(f"tour {timed['worst_s']} s is not under 300 s")
    except Exception:
        timed = {"worst_s": None, "error": "tour path is missing"}
        errors.append("photo or area is not reachable")
    try:
        vis = ref.visibility(plan)
        rates = {name: float(row["ge28"]) for name, row in vis.items()}
        for area, rate in rates.items():
            if rate < VISIBILITY_RATE:
                errors.append(f"{area} visibility {rate:.2f} is under 0.85")
    except Exception:
        vis = {}
        rates = {}
        errors.append("visibility could not be measured")
    camera: dict[str, Any]
    try:
        placed = place_overhead_camera(hall_file, plan_id=plan_id)
        camera = placed.get("check") or {}
        camera_ok = bool(camera.get("passed"))
    except Exception as exc:
        camera = {"error": str(exc)}
        camera_ok = False
    if not camera_ok:
        errors.append("overhead camera check failed")
    photos = {
        str(area["name"]): [tuple(p) for p in area.get("photos") or []]
        for area in plan["areas"]
    }
    return {
        "accepted": not errors,
        "errors": errors,
        "clearance_m": float(clear["walk_min"]),
        "clearance": clear,
        "tour": timed,
        "visibility": {k: round(v, 3) for k, v in rates.items()},
        "visibility_detail": vis,
        "photos": photos,
        "camera": camera,
        "original_exception": original_exception,
        "hall": hall_id,
    }
