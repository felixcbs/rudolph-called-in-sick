"""Build one private Cyberwave hall from a hall file. Never logs scene IDs."""

from __future__ import annotations

import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from cyberwave.rest.models.environment_create_schema import EnvironmentCreateSchema
from dotenv import load_dotenv

from finder.hall_io import ROOT, hall_bounds, load_hall, point_in_outer
from finder.overhead_camera import place_overhead_camera
from finder.profile import NORTH_POLE_PLANT, scene_ids
from finder.scene_admin import add_overhead_camera, clone_environment, client, save_ids

WALL_COLOR = "#D3D3D3"
RACK_COLOR = "#37474F"
SIGN_COLORS = {
    "staging": "#C9A227",
    "rework": "#F57C00",
    "goods receipt": "#388E3C",
    "blocked stock": "#8B0000",
    "packing": "#81D4FA",
}
FURNITURE_STYLE = {
    "conveyor": ("#424242", "metal", 0.8),
    "cage": ("#B0BEC5", "metal", 1.0),
    "desk": ("#A97642", "wood", 0.9),
    "bench": ("#A97642", "wood", 0.9),
    "table": ("#A97642", "wood", 0.9),
    "pallet": ("#B5824B", "cardboard", 0.4),
    "scale": ("#9E9E9E", "metal", 0.4),
    "cabinet": ("#9E9E9E", "metal", 1.0),
    "boxes": ("#B5824B", "cardboard", 0.8),
    "santa": ("#D32F2F", "matte", 1.1),
    "tree": ("#238B45", "matte", 1.5),
    "standing-barrel": ("#F57C00", "metal", 0.8),
}
CRATE_SPECS = (
    ("crate-right", "#1565C0", "#FFFFFF", "white"),
    ("crate-wrong", "#1565C0", "#FFC107", "gold"),
    ("crate-red", "#D32F2F", "#FFC107", "gold"),
)
BARREL_ORANGE = "#F57C00"
BARREL_RING = "#000000"
WALK_CLEAR_M = 0.8
READBACK_TOL_M = 0.02
ROBOT_Z = 0.46


def _yaw_quat(heading_deg: float) -> dict[str, float]:
    yaw = math.radians(heading_deg)
    return {
        "w": math.cos(yaw / 2.0),
        "x": 0.0,
        "y": 0.0,
        "z": math.sin(yaw / 2.0),
    }


def _hex_ok(value: str) -> str:
    text = str(value).strip()
    if not text.startswith("#") or len(text) != 7:
        raise ValueError(f"bad color {value}")
    return text.upper()


def _compiled_box(
    *,
    cx: float,
    cy: float,
    floor_z: float,
    sx: float,
    sy: float,
    sz: float,
    color: str,
    material: str,
) -> dict[str, Any]:
    half = sz / 2.0
    return {
        "bbox": {
            "min": {"x": cx - sx / 2.0, "y": cy - sy / 2.0, "z": floor_z},
            "max": {"x": cx + sx / 2.0, "y": cy + sy / 2.0, "z": floor_z + sz},
        },
        "pose": {
            "position": {"x": cx, "y": cy, "z": floor_z},
            "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
        },
        "visual": {
            "boxes": [
                {
                    "size": {"x": sx, "y": sy, "z": sz},
                    "center": {"x": 0.0, "y": 0.0, "z": half},
                }
            ],
            "color": _hex_ok(color),
            "shape": "box",
            "backend": "inline_primitive",
            "material": material,
            "box_count": 1,
        },
        "anchors": [
            {"name": "center", "position": {"x": cx, "y": cy, "z": floor_z + half}},
            {"name": "floor_center", "position": {"x": cx, "y": cy, "z": floor_z}},
            {"name": "top_center", "position": {"x": cx, "y": cy, "z": floor_z + sz}},
        ],
        "physics": {"fixed_base": True, "body_type": "static"},
        "summary": {
            "kind": "box",
            "template": "cyberwave/box@1.0.0",
            "bbox_size": {"x": sx, "y": sy, "z": sz},
            "box_count": 1,
            "spatial_traits": [],
            "generator_backend": "inline_primitive",
        },
    }


def _box_primitive(
    name: str,
    *,
    cx: float,
    cy: float,
    floor_z: float,
    sx: float,
    sy: float,
    sz: float,
    color: str,
    material: str = "matte",
) -> dict[str, Any]:
    color = _hex_ok(color)
    return {
        "id": name,
        "name": name,
        "primitive_type": "box",
        "template_key": "cyberwave/box",
        "template_version": "1.0.0",
        "fixed_base": True,
        "locked": False,
        "visible": True,
        "size": {"x": sx, "y": sy, "z": sz},
        "position": {"x": cx, "y": cy, "z": floor_z},
        "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
        "parameters": {
            "color": color,
            "width": sx,
            "depth": sy,
            "height": sz,
            "fixed": True,
            "material": material,
            "body_type": "static",
        },
        "metadata": {"physics": {"fixed_base": True, "body_type": "static"}},
        "compiled": _compiled_box(
            cx=cx,
            cy=cy,
            floor_z=floor_z,
            sx=sx,
            sy=sy,
            sz=sz,
            color=color,
            material=material,
        ),
    }


def _cylinder_primitive(
    name: str,
    *,
    cx: float,
    cy: float,
    radius: float,
    height: float,
    color: str,
    fallen: bool = False,
    ring: bool = False,
    material: str = "metal",
) -> dict[str, Any]:
    color = _hex_ok(color)
    rotation = (
        {"w": 0.7071067811865476, "x": 0.0, "y": 0.7071067811865475, "z": 0.0}
        if fallen
        else {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}
    )
    if fallen:
        size = {"x": height if not ring else 0.08, "y": radius * 2.0, "z": radius * 2.0}
        # Original fallen barrel pose sits at the west end, centre is 0.4 m east.
        pose_x = cx - (0.0 if ring else height / 2.0)
        pose_z = radius
        bbox = {
            "min": {"x": cx - size["x"] / 2.0, "y": cy - radius, "z": 0.0},
            "max": {"x": cx + size["x"] / 2.0, "y": cy + radius, "z": radius * 2.0},
        }
        visual_size = {"x": radius * 2.0, "y": radius * 2.0, "z": size["x"]}
    else:
        size = {"x": radius * 2.0, "y": radius * 2.0, "z": height}
        pose_x = cx
        pose_z = 0.0
        bbox = {
            "min": {"x": cx - radius, "y": cy - radius, "z": 0.0},
            "max": {"x": cx + radius, "y": cy + radius, "z": height},
        }
        visual_size = {"x": radius * 2.0, "y": radius * 2.0, "z": height}
    return {
        "id": name,
        "name": name,
        "primitive_type": "cylinder",
        "template_key": "cyberwave/cylinder",
        "template_version": "1.0.0",
        "fixed_base": True,
        "locked": False,
        "visible": True,
        "size": size,
        "position": {
            "x": pose_x,
            "y": cy,
            "z": pose_z if fallen else 0.0,
        },
        "rotation": rotation,
        "parameters": {
            "color": color,
            "radius": radius,
            "height": height if not ring else 0.08,
            "fixed": True,
            "material": material,
            "body_type": "static",
        },
        "metadata": {"physics": {"fixed_base": True, "body_type": "static"}},
        "compiled": {
            "bbox": bbox,
            "pose": {
                "position": {"x": pose_x, "y": cy, "z": pose_z if fallen else 0.0},
                "rotation": rotation,
            },
            "visual": {
                "boxes": [
                    {
                        "size": visual_size,
                        "center": {"x": 0.0, "y": 0.0, "z": visual_size["z"] / 2.0},
                    }
                ],
                "color": color,
                "shape": "cylinder",
                "backend": "inline_primitive",
                "material": material,
                "box_count": 1,
            },
            "anchors": [
                {
                    "name": "center",
                    "position": {
                        "x": cx,
                        "y": cy,
                        "z": radius if fallen else pose_z + height / 2.0,
                    },
                },
                {"name": "floor_center", "position": {"x": cx, "y": cy, "z": 0.0 if fallen else pose_z}},
                {
                    "name": "top_center",
                    "position": {
                        "x": cx,
                        "y": cy,
                        "z": radius * 2.0 if fallen else pose_z + height,
                    },
                },
            ],
            "physics": {"fixed_base": True, "body_type": "static"},
            "summary": {
                "kind": "cylinder",
                "template": "cyberwave/cylinder@1.0.0",
                "bbox_size": size,
                "box_count": 1,
                "spatial_traits": [],
                "generator_backend": "inline_primitive",
            },
        },
    }


def furniture_style(name: str) -> tuple[str, str, float]:
    lowered = name.lower()
    if "rack" in lowered:
        return RACK_COLOR, "metal", 1.8
    for key, style in FURNITURE_STYLE.items():
        if key in lowered:
            return style
    return "#A97642", "wood", 0.9


def _rect_center(item: dict[str, Any]) -> tuple[float, float, float, float]:
    min_x = float(item["min_x"])
    min_y = float(item["min_y"])
    max_x = float(item["max_x"])
    max_y = float(item["max_y"])
    return (
        0.5 * (min_x + max_x),
        0.5 * (min_y + max_y),
        max_x - min_x,
        max_y - min_y,
    )


def _segment_distance(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    length2 = dx * dx + dy * dy
    if length2 <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def walkway_distance(hall: dict[str, Any], x: float, y: float) -> float:
    best = 1e9
    for walk in hall.get("walkways") or []:
        best = min(
            best,
            _segment_distance(
                x, y, float(walk["x1"]), float(walk["y1"]), float(walk["x2"]), float(walk["y2"])
            ),
        )
    return best


def _occupied(hall: dict[str, Any], x: float, y: float, radius: float) -> bool:
    for wall in hall.get("walls") or []:
        if (
            float(wall["min_x"]) - radius <= x <= float(wall["max_x"]) + radius
            and float(wall["min_y"]) - radius <= y <= float(wall["max_y"]) + radius
        ):
            return True
    for item in hall.get("furniture") or []:
        if (
            float(item["min_x"]) - radius <= x <= float(item["max_x"]) + radius
            and float(item["min_y"]) - radius <= y <= float(item["max_y"]) + radius
        ):
            return True
    return False


def _in_named_area(hall: dict[str, Any], area_name: str, x: float, y: float) -> bool:
    for area in hall.get("areas") or []:
        if str(area.get("name")) != area_name:
            continue
        return (
            float(area["min_x"]) <= x <= float(area["max_x"])
            and float(area["min_y"]) <= y <= float(area["max_y"])
        )
    return False


def place_movable_objects(
    hall: dict[str, Any],
    seed: int,
    *,
    crate_right_area: str | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    bounds = hall_bounds(hall)
    placed: list[dict[str, Any]] = []
    specs = [
        {
            "name": name,
            "kind": "crate",
            "color": color,
            "radius": 0.28,
            "ribbon": True,
            "ribbon_color": ribbon_color,
            "ribbon_name": ribbon_name,
        }
        for name, color, ribbon_color, ribbon_name in CRATE_SPECS
    ]
    specs.append(
        {
            "name": "barrel-fallen",
            "kind": "barrel",
            "color": BARREL_ORANGE,
            "radius": 0.42,
            "ribbon": False,
        }
    )
    for spec in specs:
        found = None
        for _ in range(4000):
            x = rng.uniform(bounds["min_x"] + 0.45, bounds["max_x"] - 0.45)
            y = rng.uniform(bounds["min_y"] + 0.45, bounds["max_y"] - 0.45)
            if not point_in_outer(hall, x, y):
                continue
            if not any(
                _in_named_area(hall, str(area.get("name")), x, y)
                for area in hall.get("areas") or []
            ):
                continue
            if (
                spec["name"] == "crate-right"
                and crate_right_area
                and not _in_named_area(hall, crate_right_area, x, y)
            ):
                continue
            if (
                spec["name"] == "crate-right"
                and not crate_right_area
                and _in_named_area(hall, "staging", x, y)
            ):
                continue
            if _occupied(hall, x, y, spec["radius"] + 0.08):
                continue
            if walkway_distance(hall, x, y) < WALK_CLEAR_M + spec["radius"]:
                continue
            if any(math.hypot(x - other["x"], y - other["y"]) < spec["radius"] + other["radius"] + 0.15 for other in placed):
                continue
            found = {
                "name": spec["name"],
                "kind": spec["kind"],
                "color": spec["color"],
                "x": x,
                "y": y,
                "radius": spec["radius"],
                "ribbon": spec["ribbon"],
                "ribbon_color": spec.get("ribbon_color"),
                "ribbon_name": spec.get("ribbon_name"),
            }
            break
        if found is None:
            raise RuntimeError(f"no free place for {spec['name']}")
        placed.append(found)
    return placed


DECORATION_TEMPLATE = ROOT / "halls" / "decoration_template.json"
_WORLD_XY_PATHS = (
    ("position",),
    ("compiled", "pose", "position"),
    ("compiled", "bbox", "min"),
    ("compiled", "bbox", "max"),
)


def _shift_xy(node: Any, dx: float, dy: float) -> None:
    if not isinstance(node, dict):
        return
    if "x" in node and isinstance(node["x"], (int, float)):
        node["x"] = float(node["x"]) + dx
    if "y" in node and isinstance(node["y"], (int, float)):
        node["y"] = float(node["y"]) + dy


def _shift_world_xy(prim: dict[str, Any], dx: float, dy: float) -> None:
    for path in _WORLD_XY_PATHS:
        node: Any = prim
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        _shift_xy(node, dx, dy)
    compiled = prim.get("compiled") or {}
    for anchor in compiled.get("anchors") or []:
        _shift_xy(anchor.get("position"), dx, dy)
    for surface in compiled.get("surfaces") or []:
        bbox = surface.get("bbox") or {}
        _shift_xy(bbox.get("min"), dx, dy)
        _shift_xy(bbox.get("max"), dx, dy)
    for box in ((compiled.get("collision") or {}).get("boxes") or []):
        _shift_xy(box.get("center"), dx, dy)


def _decoration_origin(parts: list[dict[str, Any]]) -> tuple[float, float]:
    body = next(
        (
            item
            for item in parts
            if str(item.get("name") or "") in {"santa-body", "tree-trunk", "barrel-1", "barrel-2"}
        ),
        parts[0],
    )
    pose = ((body.get("compiled") or {}).get("pose") or {}).get("position") or body.get("position") or {}
    return float(pose["x"]), float(pose["y"])


def _decoration_primitives(name: str, cx: float, cy: float) -> list[dict[str, Any]]:
    """Copy original Santa, tree, and standing-barrel primitives. Shift only x and y."""
    if name not in {"santa", "tree", "standing-barrel-1", "standing-barrel-2"}:
        return []
    template = json.loads(DECORATION_TEMPLATE.read_text())
    parts = deepcopy((template.get("groups") or {}).get(name) or [])
    if not parts:
        raise RuntimeError(f"decoration template is missing {name}")
    origin_x, origin_y = _decoration_origin(parts)
    dx = float(cx) - origin_x
    dy = float(cy) - origin_y
    copied: list[dict[str, Any]] = []
    for item in parts:
        old = str(item.get("name") or "")
        new = old.replace("barrel-1", "standing-barrel-1").replace("barrel-2", "standing-barrel-2")
        item["name"] = new
        item["id"] = new
        _shift_world_xy(item, dx, dy)
        copied.append(item)
    return copied


def hall_primitives(hall: dict[str, Any], objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prims: list[dict[str, Any]] = []
    wall_h = float(hall.get("wall_height_m") or 2.4)
    for index, wall in enumerate(hall.get("walls") or []):
        cx, cy, sx, sy = _rect_center(wall)
        prims.append(
            _box_primitive(
                str(wall.get("name") or f"wall{index}"),
                cx=cx,
                cy=cy,
                floor_z=0.0,
                sx=sx,
                sy=sy,
                sz=wall_h,
                color=WALL_COLOR,
            )
        )
    for index, item in enumerate(hall.get("furniture") or []):
        cx, cy, sx, sy = _rect_center(item)
        fname = str(item.get("name") or f"furniture{index}")
        decorated = _decoration_primitives(fname, cx, cy)
        if decorated:
            prims.extend(decorated)
            continue
        color, material, default_h = furniture_style(fname)
        height = float(item.get("height_m") or default_h)
        prims.append(
            _box_primitive(
                fname,
                cx=cx,
                cy=cy,
                floor_z=0.0,
                sx=sx,
                sy=sy,
                sz=height,
                color=color,
                material=material,
            )
        )
    bounds = hall_bounds(hall)
    for area in hall.get("areas") or []:
        name = str(area["name"])
        cx = 0.5 * (float(area["min_x"]) + float(area["max_x"]))
        cy = 0.5 * (float(area["min_y"]) + float(area["max_y"]))
        # Put the sign on the nearest outer wall of the area.
        candidates = [
            (abs(float(area["min_x"]) - bounds["min_x"]), float(area["min_x"]) + 0.08, cy, 0.04, 1.2),
            (abs(float(area["max_x"]) - bounds["max_x"]), float(area["max_x"]) - 0.08, cy, 0.04, 1.2),
            (abs(float(area["min_y"]) - bounds["min_y"]), cx, float(area["min_y"]) + 0.08, 1.2, 0.04),
            (abs(float(area["max_y"]) - bounds["max_y"]), cx, float(area["max_y"]) - 0.08, 1.2, 0.04),
        ]
        _dist, sx, sy, wx, wy = min(candidates, key=lambda row: row[0])
        prims.append(
            _box_primitive(
                f"sign-{name.replace(' ', '-')}",
                cx=sx,
                cy=sy,
                floor_z=1.7,
                sx=wx,
                sy=wy,
                sz=0.4,
                color=SIGN_COLORS.get(name, "#EEEEEE"),
            )
        )
    for obj in objects:
        if obj["kind"] == "crate":
            prims.append(
                _box_primitive(
                    obj["name"],
                    cx=obj["x"],
                    cy=obj["y"],
                    floor_z=0.0,
                    sx=0.4,
                    sy=0.4,
                    sz=0.4,
                    color=obj["color"],
                )
            )
            if obj.get("ribbon"):
                ribbon = str(obj.get("ribbon_color") or "#FFFFFF")
                prims.append(
                    _box_primitive(
                        f"{obj['name']}-ribbon-x",
                        cx=obj["x"],
                        cy=obj["y"],
                        floor_z=0.0,
                        sx=0.46,
                        sy=0.08,
                        sz=0.43,
                        color=ribbon,
                    )
                )
                prims.append(
                    _box_primitive(
                        f"{obj['name']}-ribbon-y",
                        cx=obj["x"],
                        cy=obj["y"],
                        floor_z=0.0,
                        sx=0.08,
                        sy=0.46,
                        sz=0.43,
                        color=ribbon,
                    )
                )
        else:
            prims.append(
                _cylinder_primitive(
                    obj["name"],
                    cx=obj["x"],
                    cy=obj["y"],
                    radius=0.17,
                    height=0.8,
                    color=BARREL_ORANGE,
                    fallen=True,
                )
            )
            prims.append(
                _cylinder_primitive(
                    f"{obj['name']}-ring",
                    cx=obj["x"],
                    cy=obj["y"],
                    radius=0.175,
                    height=0.08,
                    color=BARREL_RING,
                    fallen=True,
                    ring=True,
                )
            )
    return prims


def _primitive_xy_size(prim: dict[str, Any]) -> tuple[float, float, float, float]:
    pos = prim.get("position") or {}
    size = prim.get("size") or {}
    compiled = prim.get("compiled") or {}
    bbox = compiled.get("bbox") or {}
    if bbox.get("min") and bbox.get("max"):
        min_x = float(bbox["min"]["x"])
        max_x = float(bbox["max"]["x"])
        min_y = float(bbox["min"]["y"])
        max_y = float(bbox["max"]["y"])
        return 0.5 * (min_x + max_x), 0.5 * (min_y + max_y), max_x - min_x, max_y - min_y
    return float(pos["x"]), float(pos["y"]), float(size["x"]), float(size["y"])


def compare_readback(
    hall: dict[str, Any],
    objects: list[dict[str, Any]],
    primitives: list[dict[str, Any]],
    *,
    tolerance_m: float = READBACK_TOL_M,
) -> dict[str, Any]:
    by_name = {str(item.get("name")): item for item in primitives}
    errors: list[str] = []
    checked = 0
    for wall in hall.get("walls") or []:
        name = str(wall.get("name"))
        prim = by_name.get(name)
        if prim is None:
            errors.append(f"missing {name}")
            continue
        cx, cy, sx, sy = _rect_center(wall)
        rx, ry, rsx, rsy = _primitive_xy_size(prim)
        checked += 1
        if max(abs(cx - rx), abs(cy - ry), abs(sx - rsx), abs(sy - rsy)) > tolerance_m:
            errors.append(f"{name} differs by more than {tolerance_m} m")
    for item in hall.get("furniture") or []:
        name = str(item.get("name"))
        cx, cy, sx, sy = _rect_center(item)
        if name in {"santa", "tree"} or name.startswith("standing-barrel"):
            marker = {"santa": "santa-body", "tree": "tree-lower"}.get(name, name)
            prim = by_name.get(marker)
            if prim is None:
                errors.append(f"missing {name}")
                continue
            rx, ry, _rsx, _rsy = _primitive_xy_size(prim)
            checked += 1
            if math.hypot(cx - rx, cy - ry) > tolerance_m:
                errors.append(f"{name} differs by more than {tolerance_m} m")
            continue
        prim = by_name.get(name)
        if prim is None:
            errors.append(f"missing {name}")
            continue
        rx, ry, rsx, rsy = _primitive_xy_size(prim)
        checked += 1
        if max(abs(cx - rx), abs(cy - ry), abs(sx - rsx), abs(sy - rsy)) > tolerance_m:
            errors.append(f"{name} differs by more than {tolerance_m} m")
    for obj in objects:
        prim = by_name.get(obj["name"])
        if prim is None:
            errors.append(f"missing {obj['name']}")
            continue
        rx, ry, _sx, _sy = _primitive_xy_size(prim)
        checked += 1
        if math.hypot(obj["x"] - rx, obj["y"] - ry) > tolerance_m:
            errors.append(f"{obj['name']} differs by more than {tolerance_m} m")
        if walkway_distance(hall, rx, ry) + 1e-6 < WALK_CLEAR_M:
            errors.append(f"{obj['name']} is closer than 0.8 m to a walkway")
        color = ((prim.get("compiled") or {}).get("visual") or {}).get("color") or (
            prim.get("parameters") or {}
        ).get("color")
        if str(color or "").upper() != str(obj["color"]).upper():
            errors.append(f"{obj['name']} color is {color}")
        if obj["kind"] == "barrel":
            rot = prim.get("rotation") or {}
            size = prim.get("size") or {}
            if abs(float(rot.get("y") or 0.0)) < 0.5:
                errors.append("fallen barrel is not lying on its side")
            if float(size.get("z") or 0.0) > 0.5:
                errors.append("fallen barrel still stands upright")
            ring = by_name.get(f"{obj['name']}-ring")
            if ring is None:
                errors.append("fallen barrel has no black ring")
    for prim in primitives:
        compiled = prim.get("compiled") or {}
        visual = compiled.get("visual") or {}
        if not visual.get("color"):
            errors.append(f"{prim.get('name')} has no compiled color")
    return {"ok": not errors, "checked": checked, "errors": errors, "tolerance_m": tolerance_m}


def update_environment_settings(cw: Any, environment_id: str, settings: dict[str, Any]) -> None:
    env = cw.environments.get(environment_id)
    cw.api.src_app_api_environments_update_environment(
        environment_id,
        EnvironmentCreateSchema(
            name=env.name,
            description=env.description or env.name,
            settings=settings,
        ),
    )


def read_environment_settings(cw: Any, environment_id: str) -> dict[str, Any]:
    env = cw.environments.get(environment_id)
    return dict(env.settings or {})


def write_fresh_primitives(
    cw: Any,
    environment_id: str,
    primitives: list[dict[str, Any]],
    *,
    areas: list[Any] | None = None,
) -> dict[str, Any]:
    """Read settings from the server and change only primitives and areas."""
    settings = read_environment_settings(cw, environment_id)
    settings["procedural_primitives"] = primitives
    if areas is not None:
        settings["areas"] = areas
    update_environment_settings(cw, environment_id, settings)
    return settings


def set_robot_start(cw: Any, robot_uuid: str, hall: dict[str, Any]) -> None:
    start = hall.get("start") or [0.0, 0.0, 0.0]
    quat = _yaw_quat(float(start[2]))
    cw.twins.update_state(
        robot_uuid,
        {
            "position_x": float(start[0]),
            "position_y": float(start[1]),
            "position_z": ROBOT_Z,
            "rotation_w": quat["w"],
            "rotation_x": quat["x"],
            "rotation_y": quat["y"],
            "rotation_z": quat["z"],
        },
    )


def build_hall(
    hall_file: str | Path,
    *,
    name: str,
    seed: int,
    ids_name: str,
    crate_right_area: str | None = None,
    places: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    load_dotenv(ROOT / ".env")
    hall = load_hall(hall_file)
    from finder.hall_check import photo_errors

    missing_photos = photo_errors(hall)
    if missing_photos:
        raise ValueError("; ".join(missing_photos))
    if places is not None:
        objects = [dict(item) for item in places]
    else:
        objects = place_movable_objects(hall, seed, crate_right_area=crate_right_area)
    empty_primitives = hall_primitives(hall, [])
    primitives = hall_primitives(hall, objects)
    placement = place_overhead_camera(hall_file, width=1280, height=720)
    cw = client()
    original_id, _twin = scene_ids(NORTH_POLE_PLANT)
    cloned = clone_environment(cw, original_id, name)
    env_id = str(cloned.uuid)
    settings = dict(cloned.settings or {})
    settings["procedural_primitives"] = empty_primitives
    settings["areas"] = []
    update_environment_settings(cw, env_id, settings)
    twins = cw.environments.get_twins(env_id)
    robot = next(twin for twin in twins if getattr(twin, "name", "") == "jarvis")
    set_robot_start(cw, str(robot.uuid), hall)
    from finder.nav_map import generate_hall_map, navigation_section, require_navigation_unchanged
    from finder.scene_admin import IDS_DIR

    map_image = IDS_DIR / f"{Path(ids_name).stem}_nav_map.png"
    map_started = time.monotonic()
    nav_map = generate_hall_map(cw, env_id, str(robot.uuid), image_path=map_image)
    nav_map["generation_s"] = round(time.monotonic() - map_started, 2)
    navigation_after_map = navigation_section(read_environment_settings(cw, env_id))
    if navigation_after_map is None:
        raise RuntimeError("navigation section is missing")
    write_fresh_primitives(cw, env_id, primitives, areas=[])
    navigation_after_place = navigation_section(read_environment_settings(cw, env_id))
    require_navigation_unchanged(navigation_after_map, navigation_after_place)
    camera = add_overhead_camera(cw, env_id, placement)
    read_env = cw.environments.get(env_id)
    read_prims = (read_env.settings or {}).get("procedural_primitives") or []
    comparison = compare_readback(hall, objects, read_prims)
    payload = {
        "hall_file": str(hall_file),
        "hall_id": hall.get("id") or hall.get("name"),
        "environment_id": env_id,
        "robot_twin_id": str(robot.uuid),
        "camera_twin_id": str(camera.uuid),
        "objects": objects,
        "placement": {
            key: placement[key]
            for key in (
                "x",
                "y",
                "z",
                "yaw_deg",
                "pitch_deg",
                "roll_deg",
                "long_axis",
                "width",
                "height",
                "vfov_rad",
                "hfov_rad",
                "vfov_deg",
                "hfov_deg",
                "fx",
                "fy",
                "margin",
                "look",
                "check",
            )
            if key in placement
        },
        "readback": comparison,
        "primitive_count": len(read_prims),
        "nav_map": nav_map,
        "navigation_after_map": navigation_after_map,
        "navigation_after_place": navigation_after_place,
    }
    save_ids(ids_name, payload)
    if not comparison["ok"]:
        raise RuntimeError("hall read-back failed: " + "; ".join(comparison["errors"][:6]))
    return payload
