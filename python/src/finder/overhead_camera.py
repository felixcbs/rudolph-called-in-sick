"""Place a fixed overhead camera from a hall file. No hand-set pose."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from finder.hall_io import hall_bounds, hall_centre, hall_size, load_hall, point_in_outer

MARGIN = 0.05
MIN_FLOOR_VISIBLE = 0.95
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_VFOV_RAD = 1.0248573367710703
DEFAULT_WALL_HEIGHT_M = 2.4
MAX_RAISE_STEPS = 24
FLOOR_STEP_M = 0.20
WALK_STEP_M = 0.20
MIN_VFOV_RAD = 0.2617993877991494  # 15 deg
FOV_SEARCH_STEPS = 18


def hfov_from_vfov(vfov_rad: float, width: int, height: int) -> float:
    return 2.0 * math.atan(math.tan(vfov_rad / 2.0) * (width / float(height)))


def camera_model(
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    vfov_rad: float = DEFAULT_VFOV_RAD,
) -> dict[str, float | int]:
    return {
        "width": int(width),
        "height": int(height),
        "vfov_rad": float(vfov_rad),
        "hfov_rad": hfov_from_vfov(float(vfov_rad), int(width), int(height)),
        "vfov_deg": math.degrees(float(vfov_rad)),
        "hfov_deg": math.degrees(hfov_from_vfov(float(vfov_rad), int(width), int(height))),
    }


def _height_for_coverage(
    long_m: float,
    short_m: float,
    hfov_rad: float,
    vfov_rad: float,
    wall_height_m: float,
) -> float:
    need_long = long_m * (1.0 + MARGIN)
    need_short = short_m * (1.0 + MARGIN)
    # Looking straight down: image long side covers the hall long side.
    half_long = need_long / 2.0
    half_short = need_short / 2.0
    height_long = half_long / math.tan(hfov_rad / 2.0)
    height_short = half_short / math.tan(vfov_rad / 2.0)
    # Outer wall-top corners sit closer to the camera than the floor.
    return max(height_long, height_short) + wall_height_m


def _project(
    px: float,
    py: float,
    pz: float,
    cam: dict[str, float],
) -> tuple[float, float] | None:
    dx = px - cam["x"]
    dy = py - cam["y"]
    dz = pz - cam["z"]
    # Camera looks straight down. Image +x follows world +x or +y from yaw.
    if cam["long_axis"] == "x":
        cam_x, cam_y, cam_z = dx, dy, -dz
    else:
        cam_x, cam_y, cam_z = dy, -dx, -dz
    if cam_z <= 1e-6:
        return None
    u = cam["cx"] + cam["fx"] * (cam_x / cam_z)
    v = cam["cy"] - cam["fy"] * (cam_y / cam_z)
    return (u, v)


def _inside_image(uv: tuple[float, float] | None, width: int, height: int) -> bool:
    if uv is None:
        return False
    u, v = uv
    return 0.0 <= u <= (width - 1) and 0.0 <= v <= (height - 1)


def _ray_hits_box(
    origin: tuple[float, float, float],
    target: tuple[float, float, float],
    box: dict[str, float],
) -> bool:
    ox, oy, oz = origin
    tx, ty, tz = target
    dx, dy, dz = tx - ox, ty - oy, tz - oz
    tmin, tmax = 0.0, 1.0
    for o, d, lo, hi in (
        (ox, dx, box["min_x"], box["max_x"]),
        (oy, dy, box["min_y"], box["max_y"]),
        (oz, dz, 0.0, box["height_m"]),
    ):
        if abs(d) < 1e-12:
            if o < lo or o > hi:
                return False
            continue
        t1 = (lo - o) / d
        t2 = (hi - o) / d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return False
    return tmin < 0.999 and tmax > 0.001


def _box(item: dict[str, Any], default_height: float) -> dict[str, float]:
    return {
        "min_x": float(item["min_x"]),
        "max_x": float(item["max_x"]),
        "min_y": float(item["min_y"]),
        "max_y": float(item["max_y"]),
        "height_m": float(item.get("height_m") or default_height),
    }


def _contains_xy(box: dict[str, float], x: float, y: float) -> bool:
    return box["min_x"] <= x <= box["max_x"] and box["min_y"] <= y <= box["max_y"]


def _occluders(hall: dict[str, Any], *, racks_only: bool) -> list[dict[str, float]]:
    boxes: list[dict[str, float]] = []
    wall_h = float(hall.get("wall_height_m") or DEFAULT_WALL_HEIGHT_M)
    for wall in hall.get("walls") or []:
        boxes.append(_box(wall, wall_h))
    for item in hall.get("furniture") or []:
        name = str(item.get("name") or "")
        if name.startswith("sign-"):
            continue
        if racks_only and "rack" not in name:
            continue
        boxes.append(_box(item, 1.0))
    return boxes


def _occupied(hall: dict[str, Any]) -> list[dict[str, float]]:
    wall_h = float(hall.get("wall_height_m") or DEFAULT_WALL_HEIGHT_M)
    boxes = [_box(wall, wall_h) for wall in hall.get("walls") or []]
    for item in hall.get("furniture") or []:
        boxes.append(_box(item, 1.0))
    return boxes


def _hidden(
    cam: dict[str, float],
    x: float,
    y: float,
    occluders: list[dict[str, float]],
) -> bool:
    origin = (cam["x"], cam["y"], cam["z"])
    target = (x, y, 0.02)
    return any(_ray_hits_box(origin, target, box) for box in occluders)


def _sample_line(
    x1: float, y1: float, x2: float, y2: float, step: float
) -> list[tuple[float, float]]:
    length = math.hypot(x2 - x1, y2 - y1)
    n = max(1, int(math.ceil(length / step)))
    return [(x1 + (x2 - x1) * i / n, y1 + (y2 - y1) * i / n) for i in range(n + 1)]


def check_overhead_view(hall: dict[str, Any], placement: dict[str, Any]) -> dict[str, Any]:
    bounds = hall_bounds(hall)
    wall_h = float(hall.get("wall_height_m") or DEFAULT_WALL_HEIGHT_M)
    width = int(placement["width"])
    height = int(placement["height"])
    cam = {
        "x": float(placement["x"]),
        "y": float(placement["y"]),
        "z": float(placement["z"]),
        "long_axis": str(placement["long_axis"]),
        "fx": float(placement["fx"]),
        "fy": float(placement["fy"]),
        "cx": (width - 1) / 2.0,
        "cy": (height - 1) / 2.0,
    }
    corners = []
    outer = hall.get("outer") or [
        [bounds["min_x"], bounds["min_y"]],
        [bounds["max_x"], bounds["min_y"]],
        [bounds["max_x"], bounds["max_y"]],
        [bounds["min_x"], bounds["max_y"]],
    ]
    for point in outer:
        for z in (0.0, wall_h):
            corners.append((float(point[0]), float(point[1]), z))
    corners_ok = all(
        _inside_image(_project(x, y, z, cam), width, height) for x, y, z in corners
    )
    walk_occluders = _occluders(hall, racks_only=False)
    floor_occluders = _occluders(hall, racks_only=True)
    occupied = _occupied(hall)
    walk_ok = True
    walk_misses: list[str] = []
    for walk in hall.get("walkways") or []:
        for x, y in _sample_line(
            float(walk["x1"]), float(walk["y1"]), float(walk["x2"]), float(walk["y2"]), WALK_STEP_M
        ):
            visible = _inside_image(_project(x, y, 0.0, cam), width, height) and not _hidden(
                cam, x, y, walk_occluders
            )
            if not visible:
                walk_ok = False
                walk_misses.append(str(walk.get("name") or "walkway"))
                break
    floor_total = 0
    floor_seen = 0
    x = bounds["min_x"] + FLOOR_STEP_M
    while x < bounds["max_x"]:
        y = bounds["min_y"] + FLOOR_STEP_M
        while y < bounds["max_y"]:
            if not point_in_outer(hall, x, y):
                y += FLOOR_STEP_M
                continue
            if any(_contains_xy(box, x, y) for box in occupied):
                y += FLOOR_STEP_M
                continue
            floor_total += 1
            if _inside_image(_project(x, y, 0.0, cam), width, height) and not _hidden(
                cam, x, y, floor_occluders
            ):
                floor_seen += 1
            y += FLOOR_STEP_M
        x += FLOOR_STEP_M
    floor_ratio = floor_seen / float(floor_total or 1)
    passed = corners_ok and walk_ok and floor_ratio >= MIN_FLOOR_VISIBLE
    return {
        "passed": passed,
        "corners_inside": corners_ok,
        "walkways_visible": walk_ok,
        "walkway_misses": sorted(set(walk_misses)),
        "floor_visible_ratio": round(floor_ratio, 4),
        "floor_samples": floor_total,
    }


def _placement_at(
    *,
    cx: float,
    cy: float,
    z: float,
    yaw_deg: float,
    long_axis: str,
    width: int,
    height: int,
    vfov_rad: float,
) -> dict[str, Any]:
    current = camera_model(width=width, height=height, vfov_rad=vfov_rad)
    fx = ((width - 1) / 2.0) / math.tan(float(current["hfov_rad"]) / 2.0)
    fy = ((height - 1) / 2.0) / math.tan(float(current["vfov_rad"]) / 2.0)
    return {
        "x": cx,
        "y": cy,
        "z": z,
        "yaw_deg": yaw_deg,
        "pitch_deg": -90.0,
        "roll_deg": 0.0,
        "long_axis": long_axis,
        "width": width,
        "height": height,
        "vfov_rad": float(current["vfov_rad"]),
        "hfov_rad": float(current["hfov_rad"]),
        "vfov_deg": float(current["vfov_deg"]),
        "hfov_deg": float(current["hfov_deg"]),
        "fx": fx,
        "fy": fy,
        "margin": MARGIN,
        "look": "straight down",
    }


def _try_vfov(
    hall: dict[str, Any],
    *,
    cx: float,
    cy: float,
    yaw_deg: float,
    long_axis: str,
    long_m: float,
    short_m: float,
    wall_h: float,
    width: int,
    height: int,
    vfov_rad: float,
    attempts: list[dict[str, Any]],
) -> dict[str, Any] | None:
    model = camera_model(width=width, height=height, vfov_rad=vfov_rad)
    z = _height_for_coverage(
        long_m, short_m, float(model["hfov_rad"]), float(model["vfov_rad"]), wall_h
    )
    for _step in range(MAX_RAISE_STEPS):
        placement = _placement_at(
            cx=cx,
            cy=cy,
            z=z,
            yaw_deg=yaw_deg,
            long_axis=long_axis,
            width=width,
            height=height,
            vfov_rad=vfov_rad,
        )
        check = check_overhead_view(hall, placement)
        attempts.append(
            {
                "step": len(attempts),
                "z": round(z, 3),
                "vfov_deg": round(float(placement["vfov_deg"]), 3),
                "hfov_deg": round(float(placement["hfov_deg"]), 3),
                "check": check,
            }
        )
        if check["passed"]:
            return {**placement, "check": check}
        z *= 1.08
    return None


def place_overhead_camera(
    hall_file: str | Path,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    vfov_rad: float = DEFAULT_VFOV_RAD,
    fov_settable: bool = True,
    plan_id: str | None = None,
) -> dict[str, Any]:
    """Return the overhead camera pose and the projection check for one hall.

    Uses the smallest field of view that still shows the whole hall with a
    5 % margin and keeps the floor, corner, and walkway checks.
    """
    hall = load_hall(hall_file, plan_id=plan_id)
    size_x, size_y = hall_size(hall)
    cx, cy = hall_centre(hall)
    wall_h = float(hall.get("wall_height_m") or DEFAULT_WALL_HEIGHT_M)
    long_axis = "x" if size_x >= size_y else "y"
    long_m = max(size_x, size_y)
    short_m = min(size_x, size_y)
    yaw_deg = 0.0 if long_axis == "x" else 90.0
    attempts: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None
    if fov_settable:
        lo = MIN_VFOV_RAD
        hi = float(vfov_rad)
        for _ in range(FOV_SEARCH_STEPS):
            mid = 0.5 * (lo + hi)
            found = _try_vfov(
                hall,
                cx=cx,
                cy=cy,
                yaw_deg=yaw_deg,
                long_axis=long_axis,
                long_m=long_m,
                short_m=short_m,
                wall_h=wall_h,
                width=width,
                height=height,
                vfov_rad=mid,
                attempts=attempts,
            )
            if found is not None:
                chosen = found
                hi = mid
            else:
                lo = mid
        if chosen is None:
            chosen = _try_vfov(
                hall,
                cx=cx,
                cy=cy,
                yaw_deg=yaw_deg,
                long_axis=long_axis,
                long_m=long_m,
                short_m=short_m,
                wall_h=wall_h,
                width=width,
                height=height,
                vfov_rad=float(vfov_rad),
                attempts=attempts,
            )
    else:
        chosen = _try_vfov(
            hall,
            cx=cx,
            cy=cy,
            yaw_deg=yaw_deg,
            long_axis=long_axis,
            long_m=long_m,
            short_m=short_m,
            wall_h=wall_h,
            width=width,
            height=height,
            vfov_rad=float(vfov_rad),
            attempts=attempts,
        )
    if chosen is None:
        last = attempts[-1] if attempts else {"z": 0.0, "check": {"floor_visible_ratio": 0.0}}
        raise RuntimeError(
            "overhead camera check failed after raising: "
            f"z={last['z']} floor={last['check']['floor_visible_ratio']}"
        )
    chosen["attempts"] = attempts
    chosen["hall"] = hall.get("name")
    chosen["hall_file"] = str(hall.get("_path"))
    chosen["size_m"] = [round(size_x, 3), round(size_y, 3)]
    return chosen


def scale_placement(
    placement: dict[str, Any], frame_width: int, frame_height: int
) -> dict[str, float]:
    src_w = float(placement["width"])
    src_h = float(placement["height"])
    sx = frame_width / src_w
    sy = frame_height / src_h
    return {
        "x": float(placement["x"]),
        "y": float(placement["y"]),
        "z": float(placement["z"]),
        "long_axis": str(placement["long_axis"]),
        "fx": float(placement["fx"]) * sx,
        "fy": float(placement["fy"]) * sy,
        "cx": (frame_width - 1) / 2.0,
        "cy": (frame_height - 1) / 2.0,
    }


def overhead_crop_box(
    hall: dict[str, Any],
    placement: dict[str, Any],
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    """Pixel crop of the hall plus a 5 % margin, from the camera projection."""
    bounds = hall_bounds(hall)
    size_x, size_y = hall_size(hall)
    pad_x = MARGIN * size_x
    pad_y = MARGIN * size_y
    wall_h = float(hall.get("wall_height_m") or DEFAULT_WALL_HEIGHT_M)
    cam = scale_placement(placement, frame_width, frame_height)
    xs = (bounds["min_x"] - pad_x, bounds["max_x"] + pad_x)
    ys = (bounds["min_y"] - pad_y, bounds["max_y"] + pad_y)
    us: list[float] = []
    vs: list[float] = []
    for x in xs:
        for y in ys:
            for z in (0.0, wall_h):
                uv = _project(x, y, z, cam)
                if uv is None:
                    continue
                us.append(uv[0])
                vs.append(uv[1])
    if not us or not vs:
        return (0, 0, frame_width, frame_height)
    x0 = max(0, int(math.floor(min(us))))
    y0 = max(0, int(math.floor(min(vs))))
    x1 = min(frame_width, int(math.ceil(max(us))) + 1)
    y1 = min(frame_height, int(math.ceil(max(vs))) + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return (0, 0, frame_width, frame_height)
    return (x0, y0, x1, y1)
