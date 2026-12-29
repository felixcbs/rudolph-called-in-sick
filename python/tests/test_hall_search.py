"""Search in any hall. No simulation and no true crate poses."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from finder.hall_map import set_hall_file, via_on_way, walkway_path
from finder.plant_direction import object_is_unresolved, ray_areas
from finder.plant_path import approach_waypoints, planned_walk
from finder.plant_planner import PlantPlanner
from finder.plant_scene import refresh_scene
from finder.plant_search import FakePlantRobot, PlantSearch, needs_second_look
from finder.plant_views import area_photos
from finder.plant_vision import LookResult, PlantObservedObject, PlantVisionResult
from test_plant_search import MapVision, _crate, _photos, _vision_map

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_HINT = ["Probably in rework, otherwise still in goods receipt."]
ORDER = "Find the blue crate with white ribbon for order 2412. Record says staging."


def test_search_code_keeps_no_hall_geometry() -> None:
    names = (
        "plant_scene.py",
        "plant_walkways.py",
        "plant_views.py",
        "plant_path.py",
        "plant_direction.py",
        "plant_map.py",
        "hall_map.py",
    )
    forbidden = ("-3.45", "3.45, -0.1", "rack-nw", "north-pole-plant walls")
    for name in names:
        source = (ROOT / "src" / "finder" / name).read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "eval_truth" not in node.module
        if name != "hall_map.py":
            for token in forbidden:
                assert token not in source


def test_original_hall_routes_and_photos_match_plant_recorded() -> None:
    set_hall_file(ROOT / "halls" / "original.json")
    refresh_scene()
    assert area_photos("staging", 90.0) == [
        (0.0, -0.1, 50.0),
        (0.0, -0.1, 90.0),
        (0.0, -0.1, 130.0),
    ]
    assert area_photos("rework", 90.0) == [
        (-3.45, -0.1, 120.0),
        (-3.45, 2.1, 120.0),
        (-3.45, 2.1, 165.0),
    ]
    assert area_photos("goods receipt", 90.0) == [
        (3.45, -0.1, 60.0),
        (3.45, 2.1, 60.0),
        (3.45, 2.1, 15.0),
    ]
    path = planned_walk(["staging", "rework", "goods receipt"], start=(0.0, -3.0))
    assert (0.0, -0.1) in path
    assert (-3.45, -0.1) in path
    assert (3.45, -0.1) in path
    rework = approach_waypoints("rework", (0.0, -0.1))
    assert rework[-1] == (-3.45, -0.1) or rework[-1] == (-3.45, 2.1)


def test_planner_scores_every_unchecked_area_and_prefers_the_shorter_walk() -> None:
    planner = PlantPlanner()
    planner.priorities = {area: 0.22 for area in planner.priorities}
    order = planner.plan(["staging"], start=(0.0, -0.1)).order
    assert set(order) == {"rework", "goods receipt", "blocked stock", "packing"}
    assert len(order) == 4


@pytest.mark.asyncio
async def test_original_hint_keeps_the_recorded_visit_order() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(_vision_map(photos)), approve=True)
    result = await search.run(ORDER, ORIGINAL_HINT)
    assert robot.visits == ["staging", "rework", "goods receipt"]
    assert result["record_place"] == "goods receipt"


@pytest.mark.asyncio
async def test_no_hint_is_logged() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(_vision_map(photos)), approve=True)
    result = await search.run(ORDER, [])
    logs = [
        event["payload"].get("text") or ""
        for event in result["events"]
        if event["type"] == "robot_log"
    ]
    assert any("No hint was given." in line for line in logs)


def test_nested_room_behind_room_is_checked_first() -> None:
    set_hall_file(ROOT / "halls" / "nested.json")
    refresh_scene()
    assert via_on_way("staging", "packing", ["staging"]) == "rework"
    path = walkway_path((0.85, 1.8), (9.55, 5.2))
    assert path
    set_hall_file(ROOT / "halls" / "original.json")
    refresh_scene()


@pytest.mark.asyncio
async def test_hint_that_names_a_room_behind_another_checks_the_front_room() -> None:
    set_hall_file(ROOT / "halls" / "nested.json")
    refresh_scene()
    photos = _photos()
    mapping = _vision_map(photos)
    for frames in photos.values():
        for frame in frames:
            mapping[frame.tobytes()] = PlantVisionResult(objects=[])
    for frame in photos["packing"]:
        mapping[frame.tobytes()] = PlantVisionResult(objects=[_crate("blue", "white")])
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(mapping), approve=True)
    result = await search.run(ORDER, ["Probably in packing."])
    logs = [
        event["payload"].get("text") or ""
        for event in result["events"]
        if event["type"] == "robot_log"
    ]
    assert any("Checking rework first, it is on the way to packing" in line for line in logs)
    assert robot.visits[0] == "staging"
    assert "rework" in robot.visits
    assert robot.visits.index("rework") < robot.visits.index("packing")
    set_hall_file(ROOT / "halls" / "original.json")
    refresh_scene()


def test_object_seen_through_a_door_is_unresolved() -> None:
    set_hall_file(ROOT / "halls" / "nested.json")
    refresh_scene()
    crate = PlantObservedObject(
        type="crate",
        box_color="blue",
        ribbon="white",
        barrel_state="none",
        partly_hidden=False,
        image_x=0.5,
        confidence=0.9,
        evidence="blue crate white strip",
    )
    seen = ray_areas(0.85, 3.45, 90.0, 0.5)
    assert seen == ["staging", "blocked stock"]
    assert object_is_unresolved(
        crate, x=0.85, y=3.45, heading_deg=90.0, area="staging"
    )
    set_hall_file(ROOT / "halls" / "original.json")
    refresh_scene()


@pytest.mark.asyncio
async def test_door_sighting_closes_after_the_other_area_has_three_photos() -> None:
    """Rooms-behind attempt 1: packing photos showed the crate, result was Not found."""
    set_hall_file(ROOT / "halls" / "generated" / "rooms-behind" / "accepted.json")
    refresh_scene()
    photos = _photos()
    mapping = _vision_map(photos)
    for area in mapping_areas(photos):
        for frame in photos[area]:
            mapping[frame.tobytes()] = PlantVisionResult(objects=[])
    crate = _crate("blue", "white")
    for frame in photos["packing"]:
        mapping[frame.tobytes()] = PlantVisionResult(objects=[crate])
    robot = FakePlantRobot(photos)
    search = PlantSearch(
        robot,
        MapVision(mapping),
        search_areas=["goods receipt", "packing"],
        approve=True,
    )
    search.unresolved = [
        {
            "area": "goods receipt",
            "other": "packing",
            "colors": ("blue", "white"),
            "object": crate,
            "look": LookResult(
                visible=True, confidence=0.9, why="blue crate with white ribbon"
            ),
        }
    ]
    search.request = "Find the blue crate with white ribbon"
    search.inspected = ["staging", "blocked stock", "rework", "goods receipt"]
    frame = photos["packing"][0]
    search.photo_evidence = [
        {
            "name": "packing_13.jpg",
            "area": "packing",
            "frame": frame,
            "jpeg": b"jpeg",
            "result": PlantVisionResult(objects=[]),
            "look": LookResult(
                visible=True, confidence=0.9, why="blue crate with white ribbon"
            ),
            "unresolved": [crate],
            "x": 4.25,
            "y": 6.0,
            "heading_deg": 90.0,
            "ignored": [],
        }
    ]
    await search._resolve_unresolved("packing", [PlantVisionResult(objects=[])])
    assert search.unresolved == []
    assert search.candidate is not None
    assert search.candidate["area"] == "packing"
    texts = [
        event.payload.get("text") or ""
        for event in search.events
        if event.type in {"finding", "chat_message"}
    ]
    assert any("packing" in text for text in texts)
    assert not any(text.startswith("Not found") for text in texts)
    set_hall_file(ROOT / "halls" / "original.json")
    refresh_scene()


def mapping_areas(photos: dict) -> list[str]:
    return list(photos)


def test_swapped_colors_need_a_second_look() -> None:
    swapped = _crate("gold", "blue")
    assert needs_second_look(swapped)
    small = _crate("red", "gold").model_copy(update={"type": "furniture", "confidence": 0.4})
    assert needs_second_look(small)


def test_map_scale_is_equal_in_both_directions() -> None:
    import cv2
    import numpy as np

    from finder.plant_map import render_search_map

    set_hall_file(ROOT / "halls" / "nested.json")
    refresh_scene()
    jpeg = render_search_map(pose={"x": 0.9, "y": 0.9, "yaw_deg": 180.0})
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    from finder.plant_scene import HALL

    hall_x = HALL["max_x"] - HALL["min_x"] + 0.3
    hall_y = HALL["max_y"] - HALL["min_y"] + 0.3
    assert abs(image.shape[1] / image.shape[0] - hall_x / hall_y) < 0.01
    set_hall_file(ROOT / "halls" / "original.json")
    refresh_scene()
