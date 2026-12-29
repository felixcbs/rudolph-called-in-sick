"""Occupancy map for a generated hall, built without crates or the barrel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cyberwave.rest.models.environment_occupancy_map_generate_schema import (
    EnvironmentOccupancyMapGenerateSchema,
)

MOVABLE_PREFIXES = ("crate-", "barrel-")


class MapNotReady(RuntimeError):
    """The search must not start with this navigation map."""


def is_movable(name: str) -> bool:
    return str(name).startswith(MOVABLE_PREFIXES)


def movable_names(primitives: list[dict[str, Any]]) -> list[str]:
    return [str(item.get("name") or "") for item in primitives if is_movable(str(item.get("name") or ""))]


def require_map_without_movables(ids: dict[str, Any]) -> dict[str, Any]:
    meta = ids.get("nav_map")
    if not isinstance(meta, dict):
        raise MapNotReady("navigation map was not generated")
    if meta.get("generated_without_movables") is not True:
        raise MapNotReady("navigation map was generated with crates or barrel in the scene")
    names = meta.get("movable_names_at_generation") or []
    if names:
        raise MapNotReady("navigation map was generated with crates or barrel in the scene")
    if not meta.get("has_map"):
        raise MapNotReady("navigation map is missing")
    return meta


def navigation_section(settings: dict[str, Any] | None) -> dict[str, Any] | None:
    nav = (settings or {}).get("navigation")
    return nav if isinstance(nav, dict) and nav else None


def require_navigation_unchanged(
    expected: dict[str, Any] | None,
    actual: dict[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(expected, dict) or not expected:
        raise MapNotReady("navigation section is missing")
    if not isinstance(actual, dict) or not actual:
        raise MapNotReady("navigation section is missing")
    if actual != expected:
        raise MapNotReady("navigation section changed")
    return actual


def generate_hall_map(
    cw: Any,
    environment_id: str,
    twin_id: str,
    *,
    image_path: Path | None = None,
) -> dict[str, Any]:
    env = cw.environments.get(environment_id)
    primitives = list((env.settings or {}).get("procedural_primitives") or [])
    present = movable_names(primitives)
    if present:
        raise MapNotReady("navigation map was generated with crates or barrel in the scene")
    schema = EnvironmentOccupancyMapGenerateSchema(
        twin_uuid=twin_id,
        margin_m=1,
        write_nav_settings=True,
    )
    generated = cw.api.src_app_api_environments_generate_environment_occupancy_map_endpoint(
        environment_id, schema
    )
    dump = generated.to_dict() if hasattr(generated, "to_dict") else dict(generated)
    nav = cw.api.src_app_api_twins_get_twin_navigation_map(twin_id)
    nav_dump = nav.to_dict() if hasattr(nav, "to_dict") else dict(nav)
    nav_map = nav_dump.get("map") or {}
    if not nav_map:
        raise MapNotReady("navigation-map returned no map")
    map_uuid = str(nav_map.get("uuid") or (dump.get("map") or {}).get("uuid") or "")
    saved = None
    if image_path is not None and map_uuid:
        response = cw.api.src_app_api_maps_get_map_image_without_preload_content(map_uuid)
        data = response.data if hasattr(response, "data") else response.read()
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(data)
        saved = str(image_path)
    return {
        "generated_without_movables": True,
        "movable_names_at_generation": [],
        "has_map": True,
        "warnings": list(dump.get("warnings") or []),
        "nav_warnings": list(nav_dump.get("warnings") or []),
        "image_width": nav_map.get("image_width"),
        "image_height": nav_map.get("image_height"),
        "resolution": nav_map.get("resolution"),
        "image_path": saved,
    }
