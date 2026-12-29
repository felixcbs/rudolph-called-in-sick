"""Select the present-finder or north-pole-plant scene from the environment."""

from __future__ import annotations

import os

PRESENT_FINDER = "present-finder"
NORTH_POLE_PLANT = "north-pole-plant"
PROFILES = (PRESENT_FINDER, NORTH_POLE_PLANT)


def current_profile() -> str:
    value = os.environ.get("FINDER_PROFILE", PRESENT_FINDER).strip() or PRESENT_FINDER
    if value not in PROFILES:
        raise RuntimeError(f"Unknown FINDER_PROFILE: {value}")
    return value


def scene_ids(profile: str | None = None) -> tuple[str, str]:
    """Return environment and twin IDs for the selected profile."""
    name = current_profile() if profile is None else profile
    if name == PRESENT_FINDER:
        return _require("CYBERWAVE_ENVIRONMENT_ID"), _require("CYBERWAVE_TWIN_ID")
    if name == NORTH_POLE_PLANT:
        return (
            _require("CYBERWAVE_PLANT_ENVIRONMENT_ID"),
            _require("CYBERWAVE_PLANT_TWIN_ID"),
        )
    raise RuntimeError(f"Unknown FINDER_PROFILE: {name}")


def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value
