"""Load a hall file used by the overhead camera, checker, designer, and builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_AREAS = ("staging", "rework", "goods receipt", "blocked stock", "packing")
WALL_HEIGHT_M = 2.4
WALL_THICKNESS_M = 0.1


def _rect_box(rect: list[float] | tuple[float, ...], name: str, height_m: float) -> dict[str, Any]:
    return {
        "name": name,
        "min_x": float(rect[0]),
        "min_y": float(rect[1]),
        "max_x": float(rect[2]),
        "max_y": float(rect[3]),
        "height_m": height_m,
        "rect": [float(v) for v in rect],
    }


def normalize_hall(hall: dict[str, Any]) -> dict[str, Any]:
    """Keep the official plan fields and add boxes the camera and builder use."""
    data = dict(hall)
    data["name"] = str(data.get("name") or data.get("id") or "hall")
    data["id"] = str(data.get("id") or data["name"])
    data["wall_height_m"] = float(data.get("wall_height_m") or WALL_HEIGHT_M)
    data["wall_thickness_m"] = float(data.get("wall_thickness_m") or WALL_THICKNESS_M)
    walls_in = data.get("walls") or []
    walls: list[dict[str, Any]] = []
    for index, wall in enumerate(walls_in):
        if isinstance(wall, dict):
            walls.append(wall)
        else:
            walls.append(_rect_box(wall, f"wall{index}", data["wall_height_m"]))
    data["walls"] = walls
    furniture: list[dict[str, Any]] = []
    for item in data.get("furniture") or []:
        if isinstance(item, dict) and "rect" in item:
            furniture.append(
                _rect_box(item["rect"], str(item.get("name") or "furniture"), 1.0)
            )
        elif isinstance(item, dict) and "min_x" in item:
            furniture.append(item)
    data["furniture"] = furniture
    if data.get("edges") and not data.get("walkways"):
        walkways = []
        for index, edge in enumerate(data["edges"]):
            (x1, y1), (x2, y2) = edge
            walkways.append(
                {
                    "name": f"edge{index}",
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2),
                }
            )
        data["walkways"] = walkways
    start = data.get("start")
    if isinstance(start, list) and len(start) >= 2:
        data["start_xy"] = [float(start[0]), float(start[1])]
        data["start_heading"] = float(start[2]) if len(start) > 2 else 0.0
    elif isinstance(start, dict):
        data["start_xy"] = [float(start["x"]), float(start["y"])]
        data["start_heading"] = float(start.get("yaw_deg") or start.get("heading") or 0.0)
        data["start"] = [data["start_xy"][0], data["start_xy"][1], data["start_heading"]]
    areas = []
    for area in data.get("areas") or []:
        item = dict(area)
        if "rect" in item:
            x0, y0, x1, y1 = [float(v) for v in item["rect"]]
            item["min_x"], item["min_y"], item["max_x"], item["max_y"] = x0, y0, x1, y1
        elif "min_x" in item:
            item["rect"] = [
                float(item["min_x"]),
                float(item["min_y"]),
                float(item["max_x"]),
                float(item["max_y"]),
            ]
        areas.append(item)
    data["areas"] = areas
    if data.get("outer"):
        xs = [float(p[0]) for p in data["outer"]]
        ys = [float(p[1]) for p in data["outer"]]
        data["outline"] = {
            "min_x": min(xs),
            "max_x": max(xs),
            "min_y": min(ys),
            "max_y": max(ys),
        }
    return data


def load_hall(path: str | Path, plan_id: str | None = None) -> dict[str, Any]:
    hall_path = Path(path)
    if not hall_path.is_absolute():
        hall_path = (ROOT / hall_path).resolve()
    data = json.loads(hall_path.read_text())
    if not isinstance(data, dict):
        raise ValueError("hall file must contain a JSON object")
    if "plans" in data:
        wanted = plan_id or data.get("id")
        if not wanted:
            raise ValueError("plans file needs a plan id")
        for plan in data.get("plans") or []:
            if str(plan.get("id")) == str(wanted):
                hall = dict(plan)
                hall["schema"] = data.get("schema")
                hall["_path"] = str(hall_path)
                return normalize_hall(hall)
        raise KeyError(f"plan {wanted} is not in {hall_path.name}")
    data["_path"] = str(hall_path)
    return normalize_hall(data)


def hall_bounds(hall: dict[str, Any]) -> dict[str, float]:
    hall = hall if hall.get("outline") or hall.get("walls") else normalize_hall(hall)
    outline = hall.get("outline") or {}
    if outline:
        return {
            "min_x": float(outline["min_x"]),
            "max_x": float(outline["max_x"]),
            "min_y": float(outline["min_y"]),
            "max_y": float(outline["max_y"]),
        }
    walls = hall.get("walls") or []
    if not walls:
        raise ValueError("hall has no outline or walls")
    if isinstance(walls[0], dict):
        return {
            "min_x": min(float(w["min_x"]) for w in walls),
            "max_x": max(float(w["max_x"]) for w in walls),
            "min_y": min(float(w["min_y"]) for w in walls),
            "max_y": max(float(w["max_y"]) for w in walls),
        }
    return {
        "min_x": min(float(w[0]) for w in walls),
        "max_x": max(float(w[2]) for w in walls),
        "min_y": min(float(w[1]) for w in walls),
        "max_y": max(float(w[3]) for w in walls),
    }


def hall_size(hall: dict[str, Any]) -> tuple[float, float]:
    bounds = hall_bounds(hall)
    return (bounds["max_x"] - bounds["min_x"], bounds["max_y"] - bounds["min_y"])


def hall_centre(hall: dict[str, Any]) -> tuple[float, float]:
    bounds = hall_bounds(hall)
    return (
        0.5 * (bounds["min_x"] + bounds["max_x"]),
        0.5 * (bounds["min_y"] + bounds["max_y"]),
    )


def point_in_outer(hall: dict[str, Any], x: float, y: float) -> bool:
    outer = hall.get("outer") or []
    if len(outer) < 3:
        bounds = hall_bounds(hall)
        return (
            bounds["min_x"] <= x <= bounds["max_x"] and bounds["min_y"] <= y <= bounds["max_y"]
        )
    inside = False
    j = len(outer) - 1
    for i, point in enumerate(outer):
        xi, yi = float(point[0]), float(point[1])
        xj, yj = float(outer[j][0]), float(outer[j][1])
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def official_plan(hall: dict[str, Any]) -> dict[str, Any]:
    """Return the official plan dict expected by the reference functions."""
    walls = []
    for wall in hall.get("walls") or []:
        if isinstance(wall, dict):
            walls.append(
                [
                    float(wall["min_x"]),
                    float(wall["min_y"]),
                    float(wall["max_x"]),
                    float(wall["max_y"]),
                ]
            )
        else:
            walls.append([float(v) for v in wall])
    furniture = []
    for item in hall.get("furniture") or []:
        if isinstance(item, dict):
            rect = item.get("rect") or [
                item["min_x"],
                item["min_y"],
                item["max_x"],
                item["max_y"],
            ]
            furniture.append({"name": item.get("name"), "rect": [float(v) for v in rect]})
    areas = []
    for area in hall.get("areas") or []:
        item = dict(area)
        if "rect" not in item:
            item["rect"] = [item["min_x"], item["min_y"], item["max_x"], item["max_y"]]
        areas.append(item)
    edges = hall.get("edges")
    if not edges:
        edges = [
            [[walk["x1"], walk["y1"]], [walk["x2"], walk["y2"]]]
            for walk in hall.get("walkways") or []
        ]
    start = hall.get("start")
    if isinstance(start, dict):
        start = [start["x"], start["y"], start.get("yaw_deg") or 0.0]
    return {
        "id": hall.get("id") or hall.get("name"),
        "title": hall.get("title") or hall.get("name"),
        "outer": hall.get("outer"),
        "walls": walls,
        "furniture": furniture,
        "areas": areas,
        "edges": edges,
        "start": start,
    }
