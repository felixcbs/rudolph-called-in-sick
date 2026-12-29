"""Where a thing on a photo stands, estimated from the photo alone, and one entry per thing.

Used are the robot pose, the photo heading and the position in the image. The hall map
only gives the borders of the area and its doorways, never the place of an object.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from finder.hall_map import area_at, areas
from finder.plant_direction import (
    FOCAL_PX,
    IMAGE_WIDTH_PX,
    neighbouring_door_areas,
    object_direction_deg,
    object_in_photographed_area,
)
from finder.plant_vision import LookResult, SceneObject, look_as_object

IMAGE_HEIGHT_PX = 360.0
CAMERA_HEIGHT_M = 0.4
CAMERA_FORWARD_M = 0.3
HORIZON_Y = 0.48
FAR_M = 6.0
WALL_GAP_M = 0.2
DOOR_GAP_M = 1.0
SAME_SPOT_M = 0.6
SAME_THING_M = 1.0
SAME_BEARING_DEG = 10.0
SAME_STAND_M = 0.5
XY = tuple[float, float]


@dataclass
class Sighting:
    """One thing in one area, however many photos show it."""

    name: str
    color: str
    state: str
    area: str
    xy: XY
    stand: XY
    bearing: float
    offset: float
    photos: list[int] = field(default_factory=list)
    hit: bool = False
    told: bool = False

    def text(self) -> str:
        return describe(self.name, self.color, self.state)

    def label(self) -> str:
        """Short text for the map: a special state counts more than a ribbon or stripe."""
        color = self.color.partition(" with ")[0] if self.state else self.color
        return describe(self.name, color, self.state)


def describe(name: str, color: str, state: str) -> str:
    sure = name.removeprefix("probably ")
    before = "probably " if sure != name else ""
    main, _with, extra = color.partition(" with ")
    rows = f"{before}{main} {sure}".strip() + (f" with {extra}" if extra else "")
    return rows + (f", {state}" if state else "")


def ground_distance_m(image_x: float, bottom_y: float) -> float:
    """Distance from the lowest visible point, as if it stood on the floor."""
    below = (bottom_y - 0.5) * IMAGE_HEIGHT_PX
    if below <= 1.0:
        return FAR_M
    ahead = FOCAL_PX * CAMERA_HEIGHT_M / below
    aside = ahead * (image_x - 0.5) * IMAGE_WIDTH_PX / FOCAL_PX
    return min(FAR_M, math.hypot(ahead + CAMERA_FORWARD_M, aside))


def _point(item: dict[str, Any], bearing: float, distance: float) -> XY:
    rad = math.radians(bearing)
    return (
        float(item["x"]) + distance * math.cos(rad),
        float(item["y"]) + distance * math.sin(rad),
    )


def estimate_xy(item: dict[str, Any], image_x: float, bottom_y: float, area: str) -> XY:
    """The direction is measured, the distance is a guess that never leaves the area."""
    bearing = object_direction_deg(float(item["heading_deg"]), image_x)
    wanted = ground_distance_m(image_x, bottom_y)
    bounds = areas()[area]
    low = (bounds["min_x"] + WALL_GAP_M, bounds["min_y"] + WALL_GAP_M)
    high = (bounds["max_x"] - WALL_GAP_M, bounds["max_y"] - WALL_GAP_M)
    best: XY | None = None
    for step in range(int(FAR_M / 0.05) + 1):
        point = _point(item, bearing, step * 0.05)
        inside = low[0] <= point[0] <= high[0] and low[1] <= point[1] <= high[1]
        if best is not None and (not inside or step * 0.05 > wanted):
            return best
        if inside:
            best = point
    if best is None:
        x, y = _point(item, bearing, wanted)
        return min(max(x, low[0]), high[0]), min(max(y, low[1]), high[1])
    return best


def _door_distance_m(point: XY, area: str) -> float:
    rows = [20.0]
    for (x0, y0, x1, y1), _name in neighbouring_door_areas(area):
        length = (x1 - x0) ** 2 + (y1 - y0) ** 2 or 1.0
        along = ((point[0] - x0) * (x1 - x0) + (point[1] - y0) * (y1 - y0)) / length
        along = max(0.0, min(1.0, along))
        rows.append(
            math.hypot(point[0] - x0 - along * (x1 - x0), point[1] - y0 - along * (y1 - y0))
        )
    return min(rows)


def stands_here(thing: SceneObject, item: dict[str, Any], area: str) -> bool:
    """Not through a doorway and not above a wall: the model and the door rule decide."""
    if thing.where != "here" or thing.bottom_y < HORIZON_Y:
        return False
    view = {
        "x": float(item["x"]),
        "y": float(item["y"]),
        "heading_deg": float(item["heading_deg"]),
        "area": area,
    }
    seen = look_as_object(LookResult(image_x=thing.image_x))
    if object_in_photographed_area(seen, **view):
        return True
    # the direction points at a doorway, but the thing clearly stands in front of it
    bearing = object_direction_deg(view["heading_deg"], thing.image_x)
    point = _point(item, bearing, ground_distance_m(thing.image_x, thing.bottom_y))
    return area_at(*point) == area and _door_distance_m(point, area) >= DOOR_GAP_M


def seen_thing(thing: SceneObject, item: dict[str, Any], area: str, photo: int) -> Sighting:
    return Sighting(
        name=thing.name,
        color=thing.color,
        state=thing.state,
        area=area,
        xy=estimate_xy(item, thing.image_x, thing.bottom_y, area),
        stand=(float(item["x"]), float(item["y"])),
        bearing=object_direction_deg(float(item["heading_deg"]), thing.image_x),
        offset=abs(thing.image_x - 0.5) + (1.0 if thing.cut_off else 0.0),
        photos=[photo],
    )


def _main_color(color: str) -> set[str]:
    words = re.split(r"[^a-z]+", color.lower().partition(" with ")[0])
    return {word for word in words if word and word not in {"and", "light", "dark"}}


def same_thing(known: Sighting, new: Sighting) -> bool:
    if known.area != new.area or set(known.photos) & set(new.photos):
        return False
    apart = math.dist(known.xy, new.xy)
    if apart <= SAME_SPOT_M:
        return True
    first, second = _main_color(known.color), _main_color(new.color)
    if not (first & second or (known.name == new.name and not (first and second))):
        return False
    turned = abs((known.bearing - new.bearing + 180.0) % 360.0 - 180.0)
    one_stand = math.dist(known.stand, new.stand) <= SAME_STAND_M
    return apart <= SAME_THING_M or (one_stand and turned <= SAME_BEARING_DEG)


def merge(known: Sighting, new: Sighting) -> None:
    """The photo that shows the thing best gives its name and place."""
    if new.offset < known.offset:
        known.name, known.color, known.xy = new.name, new.color, new.xy
        known.stand, known.bearing, known.offset = new.stand, new.bearing, new.offset
        known.state = new.state or known.state
    known.state = known.state or new.state
    known.photos.extend(number for number in new.photos if number not in known.photos)
