"""Photo positions come from the hall file."""

from __future__ import annotations

from finder.hall_map import area_entry as hall_entry
from finder.hall_map import area_photos as hall_photos


def area_photos(area: str, current_heading_deg: float = 90.0) -> list[tuple[float, float, float]]:
    return hall_photos(area, current_heading_deg)


def area_entry(area: str) -> tuple[float, float]:
    return hall_entry(area)
