"""Seen floor from photo poses. Crates and barrels are not used."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from finder.navigation import Box
from finder.hall_map import areas as hall_areas
from finder.plant_scene import FURNITURE, STANDING_BARRELS, WALLS, refresh_scene
from finder.plant_views import area_photos

CELL_M = 0.1
HEADING_STEP_DEG = 15.0
CLEARANCE_M = 0.5
VIEW_FOV_DEG = 100.0
VIEW_RANGE_M = 3.0

def blockers() -> list[Box]:
    refresh_scene()
    seen: set[str] = set()
    rows: list[Box] = []
    for box in [*WALLS, *FURNITURE, *STANDING_BARRELS]:
        if box.name in seen:
            continue
        seen.add(box.name)
        rows.append(box)
    return rows


@dataclass
class AreaModel:
    area: str
    xs: np.ndarray
    ys: np.ndarray
    floor: np.ndarray
    visible: np.ndarray
    candidates: list[tuple[float, float]]
    los: dict[tuple[float, float], np.ndarray] = field(default_factory=dict)


_MODELS: dict[str, AreaModel] = {}


def _inside(x: float, y: float, box: Box) -> bool:
    return box.min_x <= x <= box.max_x and box.min_y <= y <= box.max_y


def under_blocker(x: float, y: float) -> bool:
    return any(_inside(x, y, box) for box in blockers())


def segment_hits_box(x0: float, y0: float, x1: float, y1: float, box: Box) -> bool:
    dx = x1 - x0
    dy = y1 - y0
    p = (-dx, dx, -dy, dy)
    q = (x0 - box.min_x, box.max_x - x0, y0 - box.min_y, box.max_y - y0)
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q, strict=True):
        if abs(pi) < 1e-12:
            if qi < 0.0:
                return False
            continue
        t = qi / pi
        if pi < 0.0:
            u1 = max(u1, t)
        else:
            u2 = min(u2, t)
        if u1 > u2:
            return False
    return True


def line_clear(x0: float, y0: float, x1: float, y1: float) -> bool:
    for box in blockers():
        if segment_hits_box(x0, y0, x1, y1, box):
            return False
    return True


_MODEL_HALL: str | None = None


def area_model(area: str) -> AreaModel:
    global _MODEL_HALL
    from finder.hall_map import hall_file

    current = str(hall_file())
    if _MODEL_HALL != current:
        _MODELS.clear()
        _MODEL_HALL = current
    cached = _MODELS.get(area)
    if cached is not None:
        return cached
    bounds = hall_areas()[area]
    xs = np.arange(bounds["min_x"] + CELL_M / 2.0, bounds["max_x"], CELL_M)
    ys = np.arange(bounds["min_y"] + CELL_M / 2.0, bounds["max_y"], CELL_M)
    floor = np.zeros((len(ys), len(xs)), dtype=bool)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            floor[iy, ix] = not under_blocker(float(x), float(y))
    photos = area_photos(area, 90.0)
    candidates = [(x, y) for x, y, _heading in photos]
    model = AreaModel(
        area=area,
        xs=xs,
        ys=ys,
        floor=floor,
        visible=np.zeros_like(floor),
        candidates=candidates,
    )
    visible = np.zeros_like(floor)
    for x, y, heading in photos:
        visible |= visible_cells(model, x, y, heading)
    model.visible = visible & floor
    _MODELS[area] = model
    return model


def _los_mask(model: AreaModel, x: float, y: float) -> np.ndarray:
    key = (round(x, 3), round(y, 3))
    cached = model.los.get(key)
    if cached is not None:
        return cached
    mask = np.zeros_like(model.floor)
    for iy, cy in enumerate(model.ys):
        for ix, cx in enumerate(model.xs):
            if not model.floor[iy, ix]:
                continue
            dist = math.hypot(float(cx) - x, float(cy) - y)
            if dist > VIEW_RANGE_M or dist < 1e-6:
                continue
            if line_clear(x, y, float(cx), float(cy)):
                mask[iy, ix] = True
    model.los[key] = mask
    return mask


def visible_cells(
    model: AreaModel,
    x: float,
    y: float,
    heading_deg: float | None,
) -> np.ndarray:
    los = _los_mask(model, x, y)
    if heading_deg is None:
        seen = np.zeros_like(los)
        for step in range(int(360 / HEADING_STEP_DEG)):
            seen |= visible_cells(model, x, y, step * HEADING_STEP_DEG)
        return seen
    seen = np.zeros_like(los)
    half = VIEW_FOV_DEG / 2.0
    grid_x, grid_y = np.meshgrid(model.xs, model.ys)
    angle = np.degrees(np.arctan2(grid_y - y, grid_x - x))
    delta = np.abs((angle - heading_deg + 180.0) % 360.0 - 180.0)
    seen[los & (delta <= half)] = True
    return seen


def cover_fraction(seen: np.ndarray, floor: np.ndarray) -> float:
    total = int(floor.sum())
    if total == 0:
        return 1.0
    return float((seen & floor).sum()) / float(total)
