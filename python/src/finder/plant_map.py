"""Known-map image for plant search updates. No true crate or barrel poses."""

from __future__ import annotations

import math

import cv2
import numpy as np

from finder.hall_map import start_heading_deg, start_xy, walkways
from finder.plant_scene import AREAS, HALL, OBSTACLES, WALLS, refresh_scene
from finder.vision import encode_jpeg

MAX_WIDTH = 1400
MAX_HEIGHT = 1160
FONT = cv2.FONT_HERSHEY_SIMPLEX
THICKNESS = 3
NAME_SCALE = 1.5
NOTE_SCALE = 1.1
SMALL_SCALE = 0.85

STATE_LABELS = {
    "next": "next",
    "now": "now",
    "empty": "empty",
    "similar crate": "similar crate",
    "found": "found",
    "not checked": "not checked",
}


def visit_label(name: str, visits: list[str]) -> str:
    order: dict[str, int] = {}
    for index, area in enumerate(visits, start=1):
        order.setdefault(area, index)
    visit = order.get(name)
    return f"{name} {visit}" if visit is not None else name


def shows_finding_icon(name: str, finding_areas: list[str], empty: list[str]) -> bool:
    return name in finding_areas and name not in empty


def area_state(
    name: str,
    *,
    current: str | None,
    next_area: str | None,
    empty: list[str],
    similar: list[str],
    found: list[str],
    not_checked: list[str],
    not_needed: list[str],
    show_states: bool,
) -> str | None:
    if not show_states:
        return None
    if name in found:
        return "found"
    if name in similar:
        return "similar crate"
    if name in empty:
        return "empty"
    if name in not_checked:
        return "not checked"
    if name == current:
        return "now"
    if name == next_area:
        return "next"
    return None


def render_search_map(
    *,
    priorities: dict[str, float] | None = None,
    checked: list[str] | None = None,
    planned: list[str] | None = None,
    path_points: list[tuple[float, float]] | None = None,
    driven: list[tuple[float, float]] | None = None,
    findings: list[str] | None = None,
    pose: dict[str, float] | None = None,
    visits: list[str] | None = None,
    current: str | None = None,
    next_area: str | None = None,
    empty: list[str] | None = None,
    similar: list[str] | None = None,
    found: list[str] | None = None,
    not_checked: list[str] | None = None,
    not_needed: list[str] | None = None,
    finding_areas: list[str] | None = None,
    finding_labels: dict[str, str] | None = None,
    finding_xy: dict[str, tuple[float, float] | None] | None = None,
    show_states: bool = False,
    seen_cells: dict[str, list[tuple[float, float]]] | None = None,
    area_coverage: dict[str, float] | None = None,
    area_labels: dict[str, str] | None = None,
    markers: list[tuple[str, str, tuple[float, float] | None]] | None = None,
    sightings: list[tuple[str, str, tuple[float, float]]] | None = None,
) -> bytes:
    del priorities, planned
    checked = checked or []
    path_points = path_points or []
    driven = driven or []
    findings = findings or []
    visits = visits or []
    empty = empty if empty is not None else list(checked)
    similar = similar or []
    found = found or []
    not_checked = not_checked or []
    not_needed = not_needed or []
    finding_areas = finding_areas or []
    finding_labels = finding_labels or {}
    finding_xy = finding_xy or {}
    seen_cells = seen_cells or {}
    area_coverage = area_coverage or {}
    area_labels = area_labels or {}
    refresh_scene()
    pad = 2
    min_x, max_x = HALL["min_x"] - 0.15, HALL["max_x"] + 0.15
    min_y, max_y = HALL["min_y"] - 0.15, HALL["max_y"] + 0.15
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    # the image has the proportions of the hall, so there are no grey margins
    scale = min(MAX_WIDTH / span_x, MAX_HEIGHT / span_y)
    width = int(round(span_x * scale)) + 2 * pad + 1
    height = int(round(span_y * scale)) + 2 * pad + 1
    image = np.full((height, width, 3), 220, dtype=np.uint8)
    taken: list[tuple[int, int, int, int]] = []

    def to_px(x: float, y: float) -> tuple[int, int]:
        px = int(round(pad + (x - min_x) * scale))
        py = int(round(pad + (max_y - y) * scale))
        return px, py

    for _name, bounds in AREAS.items():
        p1 = to_px(bounds["min_x"], bounds["max_y"])
        p2 = to_px(bounds["max_x"], bounds["min_y"])
        cv2.rectangle(image, p1, p2, (220, 220, 220), -1)
        cv2.rectangle(image, p1, p2, (80, 80, 80), 1)

    for walk in walkways():
        cv2.line(
            image,
            to_px(float(walk["x1"]), float(walk["y1"])),
            to_px(float(walk["x2"]), float(walk["y2"])),
            (196, 196, 170),
            2,
        )

    for name, cells in seen_cells.items():
        del name
        for x, y in cells:
            p1 = to_px(x - 0.05, y + 0.05)
            p2 = to_px(x + 0.05, y - 0.05)
            cv2.rectangle(image, p1, p2, (186, 214, 186), -1)

    wall_names = {box.name for box in WALLS}
    for box in OBSTACLES:
        if box.name not in wall_names:
            continue
        cv2.rectangle(
            image,
            to_px(box.min_x, box.max_y),
            to_px(box.max_x, box.min_y),
            (30, 30, 30),
            -1,
        )

    for name, bounds in AREAS.items():
        p1 = to_px(bounds["min_x"], bounds["max_y"])
        p2 = to_px(bounds["max_x"], bounds["min_y"])
        state = area_state(
            name,
            current=current,
            next_area=next_area,
            empty=empty,
            similar=similar,
            found=found,
            not_checked=not_checked,
            not_needed=not_needed,
            show_states=show_states,
        )
        room_w = max(24, p2[0] - p1[0] - 16)
        origin = (p1[0] + 8, p1[1] + 8)
        box = _text_block(image, visit_label(name, visits), origin, room_w, NAME_SCALE)
        taken.append(box)
        label = area_labels.get(name)
        if state in {"empty", "similar crate", "found"} or (state is not None and not label):
            label = STATE_LABELS[state]
        if label:
            taken.append(
                _text_block(image, label, (origin[0], box[3] + 4), room_w, NOTE_SCALE)
            )

    planned_px = [to_px(x, y) for x, y in path_points]
    for start, end in zip(planned_px, planned_px[1:], strict=False):
        _dashed_line(image, start, end, (0, 140, 255), 4)

    driven_px = [to_px(x, y) for x, y in driven]
    for start, end in zip(driven_px, driven_px[1:], strict=False):
        cv2.line(image, start, end, (200, 80, 0), 4)

    spots = list(markers or [])
    spots.extend(
        (finding_labels.get(name) or "!", name, finding_xy.get(name))
        for name in dict.fromkeys(finding_areas)
        if name in AREAS and shows_finding_icon(name, finding_areas, empty)
    )
    unplaced: dict[str, int] = {}
    placed: list[tuple[str, tuple[int, int]]] = []
    for text, name, point in spots:
        bounds = AREAS.get(name)
        if point is not None:
            cx, cy = to_px(float(point[0]), float(point[1]))
        elif bounds is not None:
            cx, cy = to_px(
                0.5 * (bounds["min_x"] + bounds["max_x"]), 0.5 * (bounds["min_y"] + bounds["max_y"])
            )
            cy += (0, 110, -110)[unplaced.get(name, 0) % 3]
            unplaced[name] = unplaced.get(name, 0) + 1
        else:
            continue
        placed.append((text.strip() or "!", (cx, cy)))
        taken.append((cx - 20, cy - 20, cx + 20, cy + 20))
    small = [(text, short, to_px(*point)) for text, short, point in sightings or []]
    taken.extend((cx - 8, cy - 8, cx + 8, cy + 8) for _text, _short, (cx, cy) in small)
    rooms = [
        (*to_px(row["min_x"], row["max_y"]), *to_px(row["max_x"], row["min_y"]))
        for row in AREAS.values()
    ]
    for text, center in placed:
        _marker_text(image, text, center, taken, rooms)
    for text, short, center in small:
        if not _marker_text(image, text, center, taken, rooms, SMALL_SCALE):
            _marker_text(image, short, center, taken, rooms, SMALL_SCALE)
    for _text, _short, center in small:
        cv2.circle(image, center, 8, (120, 90, 60), -1)
    for _text, center in placed:
        cv2.circle(image, center, 20, (255, 255, 255), -1)
        cv2.circle(image, center, 17, (0, 140, 255), -1)

    robot = pose or {"x": start_xy()[0], "y": start_xy()[1], "yaw_deg": start_heading_deg()}
    _draw_arrow(image, to_px(robot["x"], robot["y"]), float(robot.get("yaw_deg", 90.0)))
    del findings
    return encode_jpeg(image)


def _wrap(text: str, max_width: int, scale: float, max_lines: int) -> tuple[list[str], float]:
    """Break at spaces. A word that is still too wide makes the font smaller."""

    def width(row: str, size: float) -> int:
        return cv2.getTextSize(row, FONT, size, THICKNESS)[0][0]

    words = text.replace("…", "...").split() or [text]
    widest = max(width(word, scale) for word in words)
    if widest > max_width:
        scale = max(0.4, scale * max_width / widest)
    lines = [words[0]]
    for word in words[1:]:
        if width(f"{lines[-1]} {word}", scale) <= max_width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    if len(lines) > max_lines:
        lines = [*lines[: max_lines - 1], lines[max_lines - 1] + " ..."]
    return lines, scale


def _block_size(lines: list[str], scale: float) -> tuple[int, int, int]:
    sizes = [cv2.getTextSize(row, FONT, scale, THICKNESS)[0] for row in lines]
    step = max(size[1] for size in sizes) + 12
    return max(size[0] for size in sizes) + 8, step * len(lines) + 4, step


def _text_block(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    max_width: int,
    scale: float,
    max_lines: int = 3,
) -> tuple[int, int, int, int]:
    """Draw wrapped text with its top left corner at origin. Returns the used box."""
    lines, scale = _wrap(text, max_width - 8, scale, max_lines)
    width, height, step = _block_size(lines, scale)
    x, y = origin
    cv2.rectangle(image, (x, y), (x + width, y + height), (245, 245, 245), -1)
    for index, row in enumerate(lines):
        base = (x + 4, y + step * (index + 1) - 5)
        cv2.putText(image, row, base, FONT, scale, (20, 20, 20), THICKNESS, cv2.LINE_AA)
    return (x, y, x + width, y + height)


def _marker_text(
    image: np.ndarray,
    text: str,
    center: tuple[int, int],
    taken: list[tuple[int, int, int, int]],
    rooms: list[tuple[int, int, int, int]],
    size: float = NOTE_SCALE,
) -> bool:
    """Place the text next to its marker. Without a free spot nearby it is left out."""
    lines, scale = _wrap(text, 230, size, 2)
    width, height, _step = _block_size(lines, scale)
    cx, cy = center
    rows, columns = image.shape[:2]
    spots = []
    for gap in (22, 40, 62, 90):
        for shift in (0, width // 3, -(width // 3)):
            spots.append((cx - width // 2 + shift, cy + gap))
            spots.append((cx - width // 2 + shift, cy - gap - height))
        for shift in (0, height // 2, -(height // 2)):
            spots.append((cx + gap, cy - height // 2 + shift))
            spots.append((cx - gap - width, cy - height // 2 + shift))
    fitted = [
        (min(max(4, x), columns - width - 4), min(max(4, y), rows - height - 4)) for x, y in spots
    ]

    def free(spot: tuple[int, int]) -> bool:
        x, y = spot
        return all(
            x + width < box[0] or x > box[2] or y + height < box[1] or y > box[3] for box in taken
        )

    room = next((r for r in rooms if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]), None)

    def in_room(spot: tuple[int, int]) -> bool:
        x, y = spot
        return room is None or (
            room[0] <= x and x + width <= room[2] and room[1] <= y and y + height <= room[3]
        )

    open_spots = [row for row in fitted if free(row)]
    spot = next((row for row in open_spots if in_room(row)), next(iter(open_spots), None))
    if spot is None:
        return False
    taken.append(_text_block(image, text, spot, 238, size, max_lines=2))
    return True


def _dashed_line(
    image: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    length = math.hypot(end[0] - start[0], end[1] - start[1])
    if length < 1:
        return
    dash = 12
    gap = 8
    drawn = 0.0
    while drawn < length:
        t0 = drawn / length
        t1 = min(1.0, (drawn + dash) / length)
        p0 = (
            int(start[0] + (end[0] - start[0]) * t0),
            int(start[1] + (end[1] - start[1]) * t0),
        )
        p1 = (
            int(start[0] + (end[0] - start[0]) * t1),
            int(start[1] + (end[1] - start[1]) * t1),
        )
        cv2.line(image, p0, p1, color, thickness)
        drawn += dash + gap


def _draw_arrow(
    image: np.ndarray,
    origin: tuple[int, int],
    yaw_deg: float,
) -> None:
    yaw = math.radians(yaw_deg)
    tip = (
        int(origin[0] + 30 * math.cos(yaw)),
        int(origin[1] - 30 * math.sin(yaw)),
    )
    left = (
        int(origin[0] + 20 * math.cos(yaw + 2.5)),
        int(origin[1] - 20 * math.sin(yaw + 2.5)),
    )
    right = (
        int(origin[0] + 20 * math.cos(yaw - 2.5)),
        int(origin[1] - 20 * math.sin(yaw - 2.5)),
    )
    cv2.fillConvexPoly(image, np.array([tip, left, right]), (0, 90, 200))
