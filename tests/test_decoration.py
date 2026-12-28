"""Decoration is known furniture and never creates a finding."""

from __future__ import annotations

from pathlib import Path

import pytest

from finder.hall_build import hall_primitives
from finder.hall_io import load_hall
from finder.hall_map import set_hall_file
from finder.nav_map import is_movable, movable_names
from finder.plant_scene import refresh_scene
from finder.plant_search import FakePlantRobot, PlantSearch
from finder.plant_vision import PlantObservedObject, PlantVisionResult
from test_hall_search import ORDER
from test_plant_search import MapVision, _photos, _vision_map

ROOT = Path(__file__).resolve().parents[1]
HALLS = [
    ROOT / "halls" / "nested.json",
    ROOT / "halls" / "generated" / "corridor-side" / "accepted.json",
    ROOT / "halls" / "generated" / "rooms-behind" / "accepted.json",
    ROOT / "halls" / "test-series" / "corridor-side" / "accepted.json",
    ROOT / "halls" / "test-series" / "rooms-behind" / "accepted.json",
    ROOT / "halls" / "test-series" / "u-or-t" / "accepted.json",
    ROOT / "halls" / "test-series" / "free-different" / "accepted.json",
]
NEEDED = {"santa", "tree", "standing-barrel-1", "standing-barrel-2"}


def test_decorations_are_in_the_hall_and_navigation_primitives() -> None:
    for path in HALLS:
        hall = load_hall(path)
        names = {str(item.get("name")) for item in hall.get("furniture") or []}
        assert NEEDED <= names, path
        assert not any(name.startswith(("barrel-", "crate-")) for name in NEEDED)
        primitives = hall_primitives(hall, [])
        prim_names = {str(item.get("name")) for item in primitives}
        assert "santa-body" in prim_names
        assert "tree-lower" in prim_names
        assert "standing-barrel-1" in prim_names
        assert "standing-barrel-2" in prim_names
        assert movable_names(primitives) == []
        assert not is_movable("standing-barrel-1")
        for area in hall.get("areas") or []:
            assert len(area.get("photos") or []) == 3, (path, area.get("name"))


def _figure() -> PlantObservedObject:
    return PlantObservedObject(
        type="figure",
        box_color="none",
        ribbon="none",
        barrel_state="none",
        partly_hidden=False,
        confidence=0.9,
        evidence="red and white humanoid shape, santa-like",
    )


def _tree() -> PlantObservedObject:
    return PlantObservedObject(
        type="furniture",
        box_color="none",
        ribbon="none",
        barrel_state="none",
        partly_hidden=False,
        confidence=0.8,
        evidence="green christmas tree",
    )


def _standing_barrel() -> PlantObservedObject:
    return PlantObservedObject(
        type="barrel",
        box_color="none",
        ribbon="none",
        barrel_state="standing",
        partly_hidden=False,
        confidence=0.9,
        evidence="orange standing barrel",
    )


@pytest.mark.asyncio
async def test_santa_tree_and_standing_barrels_never_create_a_finding() -> None:
    set_hall_file(ROOT / "halls" / "nested.json")
    refresh_scene()
    photos = _photos()
    mapping = _vision_map(photos)
    for frames in photos.values():
        for frame in frames:
            mapping[frame.tobytes()] = PlantVisionResult(
                objects=[_figure(), _tree(), _standing_barrel()]
            )
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(mapping), approve=True)
    result = await search.run(ORDER, ["Probably in rework."])
    findings = [
        event["payload"].get("sentence") or event["payload"].get("text") or ""
        for event in result["events"]
        if event["type"] == "finding"
    ]
    joined = " ".join(findings).lower()
    assert "santa" not in joined
    assert "tree" not in joined
    assert "standing" not in joined
    assert not any("fallen barrel" in text.lower() for text in findings)
    set_hall_file(ROOT / "halls" / "original.json")
    refresh_scene()
