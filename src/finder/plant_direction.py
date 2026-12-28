"""Object direction from a photo. Uses the hall file, not object poses."""

from __future__ import annotations

import math

from finder.hall_map import area_at, areas, door_openings, in_door, point_in_area, racks, walls
from finder.navigation import Box
from finder.plant_policy import label_color
from finder.plant_vision import PlantObservedObject

IMAGE_WIDTH_PX = 640.0
FOCAL_PX = 185.0
DOOR_TOLERANCE_DEG = 5.0


def object_direction_deg(heading_deg: float, image_x: float) -> float:
    offset_deg = math.degrees(
        math.atan((float(image_x) - 0.5) * IMAGE_WIDTH_PX / FOCAL_PX)
    )
    return float(heading_deg) - offset_deg


def _ray_box_distance(x: float, y: float, dx: float, dy: float, box: Box) -> float | None:
    tmin = 0.0
    tmax = 1.0e9
    for origin, direction, low, high in (
        (x, dx, box.min_x, box.max_x),
        (y, dy, box.min_y, box.max_y),
    ):
        if abs(direction) < 1e-12:
            if origin < low or origin > high:
                return None
            continue
        t1 = (low - origin) / direction
        t2 = (high - origin) / direction
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return None
    if tmax < 0.0:
        return None
    if tmin > 1e-6:
        return tmin
    if tmin <= 1e-6 <= tmax:
        return 0.0
    return None


def first_wall_or_rack(
    x: float,
    y: float,
    direction_deg: float,
) -> tuple[float, str]:
    rad = math.radians(direction_deg)
    dx = math.cos(rad)
    dy = math.sin(rad)
    best = 20.0
    name = "none"
    for box in [*walls(), *racks()]:
        hit = _ray_box_distance(x, y, dx, dy, box)
        if hit is None or hit < 0.0 or hit >= best:
            continue
        hx = x + dx * hit
        hy = y + dy * hit
        if in_door(hx, hy):
            continue
        best = hit
        name = box.name
    return best, name


def ray_areas(
    x: float,
    y: float,
    heading_deg: float,
    image_x: float,
) -> list[str]:
    direction = object_direction_deg(heading_deg, image_x)
    distance, _hit = first_wall_or_rack(x, y, direction)
    rad = math.radians(direction)
    dx = math.cos(rad)
    dy = math.sin(rad)
    seen: list[str] = []
    steps = max(2, int(distance / 0.02) + 1)
    for index in range(steps + 1):
        travel = distance * index / steps
        name = area_at(x + dx * travel, y + dy * travel)
        if name and name not in seen:
            seen.append(name)
    return seen


def ray_passes_through_area(
    x: float,
    y: float,
    heading_deg: float,
    image_x: float,
    area: str,
) -> bool:
    return area in ray_areas(x, y, heading_deg, image_x)


def _wrap_deg(delta: float) -> float:
    return (float(delta) + 180.0) % 360.0 - 180.0


def _bearing_deg(x: float, y: float, px: float, py: float) -> float:
    return math.degrees(math.atan2(py - y, px - x))


def _door_side_areas(door: tuple[float, float, float, float]) -> tuple[str | None, str | None]:
    x0, y0, x1, y1 = door
    mx = 0.5 * (x0 + x1)
    my = 0.5 * (y0 + y1)
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / length, dx / length
    first = area_at(mx + 0.25 * nx, my + 0.25 * ny)
    second = area_at(mx - 0.25 * nx, my - 0.25 * ny)
    return first, second


def neighbouring_door_areas(area: str) -> list[tuple[tuple[float, float, float, float], str]]:
    found: list[tuple[tuple[float, float, float, float], str]] = []
    for door in door_openings():
        left, right = _door_side_areas(door)
        if area == left and right and right != area:
            found.append((door, right))
        elif area == right and left and left != area:
            found.append((door, left))
    return found


def _direction_near_door(
    x: float,
    y: float,
    direction_deg: float,
    door: tuple[float, float, float, float],
    *,
    tolerance_deg: float = DOOR_TOLERANCE_DEG,
) -> bool:
    first = _bearing_deg(x, y, door[0], door[1])
    second = _bearing_deg(x, y, door[2], door[3])
    span = _wrap_deg(second - first)
    start = first
    if span < 0.0:
        start = second
        span = -span
    relative = _wrap_deg(direction_deg - start)
    if -tolerance_deg <= relative <= span + tolerance_deg:
        return True
    return (
        abs(_wrap_deg(direction_deg - first)) <= tolerance_deg
        or abs(_wrap_deg(direction_deg - second)) <= tolerance_deg
    )


def _wall_touches_door(wall: Box, door: tuple[float, float, float, float]) -> bool:
    edges = ((door[0], door[1]), (door[2], door[3]))
    corners = (
        (wall.min_x, wall.min_y),
        (wall.min_x, wall.max_y),
        (wall.max_x, wall.min_y),
        (wall.max_x, wall.max_y),
    )
    for ex, ey in edges:
        if wall.min_x - 0.06 <= ex <= wall.max_x + 0.06 and wall.min_y - 0.06 <= ey <= wall.max_y + 0.06:
            return True
        for cx, cy in corners:
            if math.hypot(cx - ex, cy - ey) <= 0.12:
                return True
    return False


def door_areas_near_direction(
    x: float,
    y: float,
    heading_deg: float,
    image_x: float,
    area: str,
) -> list[str]:
    direction = object_direction_deg(heading_deg, image_x)
    _distance, hit_name = first_wall_or_rack(x, y, direction)
    hit_wall = next((box for box in walls() if box.name == hit_name), None)
    found: list[str] = []
    for door, neighbour in neighbouring_door_areas(area):
        near = _direction_near_door(x, y, direction, door)
        jamb = hit_wall is not None and _wall_touches_door(hit_wall, door)
        if (near or jamb) and neighbour not in found:
            found.append(neighbour)
    return found


def object_in_photographed_area(
    obj: PlantObservedObject,
    *,
    x: float,
    y: float,
    heading_deg: float,
    area: str,
) -> bool:
    if object_is_unresolved(obj, x=x, y=y, heading_deg=heading_deg, area=area):
        return False
    seen = ray_areas(x, y, heading_deg, obj.image_x)
    if len(seen) > 1:
        return False
    return ray_passes_through_area(x, y, heading_deg, obj.image_x, area)


def object_is_unresolved(
    obj: PlantObservedObject,
    *,
    x: float,
    y: float,
    heading_deg: float,
    area: str,
) -> bool:
    seen = ray_areas(x, y, heading_deg, obj.image_x)
    if area in seen and len(seen) > 1:
        return True
    return bool(door_areas_near_direction(x, y, heading_deg, obj.image_x, area))


def other_areas_on_ray(
    obj: PlantObservedObject,
    *,
    x: float,
    y: float,
    heading_deg: float,
    area: str,
) -> list[str]:
    found = [name for name in ray_areas(x, y, heading_deg, obj.image_x) if name != area]
    for name in door_areas_near_direction(x, y, heading_deg, obj.image_x, area):
        if name not in found:
            found.append(name)
    return found


def ignored_object_label(obj: PlantObservedObject) -> str:
    if obj.type == "crate":
        color = (obj.box_color or "unclear").strip().lower() or "unclear"
        return f"{color} crate"
    if obj.type == "barrel" and obj.barrel_state == "lying":
        if label_color(obj.box_color) in {"orange", "brown", "none", "unclear", ""}:
            return "fallen barrel"
        return "barrel"
    if obj.type == "barrel":
        return "barrel"
    return obj.type


_ = areas, point_in_area
