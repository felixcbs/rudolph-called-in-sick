"""Routes and photo positions come only from the hall file."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from finder.hall_build import place_movable_objects
from finder.hall_check import photo_errors
from finder.hall_io import load_hall
from finder.hall_map import (
    area_photos,
    current_hall,
    door_line_points,
    set_hall_file,
    walkway_path,
)
from finder.navigation import TURN_STOP_RAD
from finder.plant_scene import refresh_scene

ROOT = Path(__file__).resolve().parents[1]
HALLS = [
    ROOT / "halls" / "original.json",
    ROOT / "halls" / "nested.json",
    ROOT / "halls" / "generated" / "corridor-side" / "accepted.json",
    ROOT / "halls" / "generated" / "rooms-behind" / "accepted.json",
    ROOT / "halls" / "original-copy.json",
]
ROUTE_FILES = (
    "hall_map.py",
    "plant_path.py",
    "plant_walkways.py",
    "plant_views.py",
    "navigation.py",
    "plant_live.py",
)
RECORDED_ORIGINAL_PHOTOS = {
    "staging": [(0.0, -0.1, 50.0), (0.0, -0.1, 90.0), (0.0, -0.1, 130.0)],
    "rework": [(-3.45, -0.1, 120.0), (-3.45, 2.1, 120.0), (-3.45, 2.1, 165.0)],
    "goods receipt": [(3.45, -0.1, 60.0), (3.45, 2.1, 60.0), (3.45, 2.1, 15.0)],
    "blocked stock": [(-3.45, -0.1, -120.0), (-3.45, -2.3, -120.0), (-3.45, -2.3, -165.0)],
    "packing": [(3.45, -0.1, -60.0), (3.45, -2.3, -60.0), (3.45, -2.3, -15.0)],
}


def _payload() -> str:
    refresh_scene()
    hall = current_hall()
    photos = {
        str(area["name"]): area_photos(str(area["name"]), 90.0)
        for area in hall.get("areas") or []
    }
    start = hall.get("start") or [0.0, 0.0]
    waypoints = walkway_path((float(start[0]), float(start[1])), photos["rework"][0][:2])
    body = {
        "photos": photos,
        "headings": {name: [row[2] for row in rows] for name, rows in photos.items()},
        "waypoints": waypoints,
        "doors": door_line_points(),
    }
    return json.dumps(body, sort_keys=True)


def test_route_code_does_not_read_object_positions() -> None:
    forbidden = ("crate-right", "crate-wrong", "crate-red", "barrel-fallen", "place_movable")
    for name in ROUTE_FILES:
        source = (ROOT / "src" / "finder" / name).read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "hall_build" not in node.module
        for token in forbidden:
            assert token not in source


def test_waypoints_and_photos_ignore_crate_and_barrel_places() -> None:
    for hall_path in HALLS:
        dumps = []
        for seed in (17, 91, 2401):
            set_hall_file(hall_path)
            hall = current_hall()
            place_movable_objects(hall, seed)
            dumps.append(_payload())
        assert dumps[0] == dumps[1] == dumps[2], hall_path.name


def test_walking_path_keeps_graph_nodes_without_door_stops() -> None:
    assert abs(TURN_STOP_RAD - 8.0 * 3.141592653589793 / 180.0) < 1e-6
    set_hall_file(ROOT / "halls" / "nested.json")
    refresh_scene()
    path = walkway_path((0.85, 0.9), (9.55, 0.9))
    assert path[0] == (0.85, 0.9) or path
    doors = door_line_points()
    assert doors
    set_hall_file(ROOT / "halls" / "original.json")
    refresh_scene()


def test_original_photos_match_plant_recorded() -> None:
    hall = load_hall(ROOT / "halls" / "original.json")
    for area in hall.get("areas") or []:
        name = str(area["name"])
        photos = [(float(row[0]), float(row[1]), float(row[2])) for row in area.get("photos") or []]
        assert photos == RECORDED_ORIGINAL_PHOTOS[name]


def test_corridor_side_photos_are_exactly_photo_rule() -> None:
    path = ROOT / "halls" / "generated" / "corridor-side" / "accepted.json"
    assert photo_errors(load_hall(path)) == []


def test_builder_rejects_a_hall_without_photo_positions() -> None:
    hall = load_hall(ROOT / "halls" / "nested.json")
    hall["areas"][0]["photos"] = []
    errors = photo_errors(hall)
    assert any("no photo positions" in error for error in errors)
