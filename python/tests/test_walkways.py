"""Walkway search rules. No network and no true crate poses."""

from __future__ import annotations

import ast
import asyncio
import time
from pathlib import Path

import pytest

from finder.plant_coverage import VIEW_FOV_DEG, VIEW_RANGE_M, area_model
from finder.plant_path import path_leaves_walkway, planned_walk
from finder.plant_scene import START_XY
from finder.plant_search import FakePlantRobot, PlantSearch, crate_is_clear, crate_is_unclear
from finder.plant_views import area_photos
from finder.plant_vision import PlantObservedObject, PlantVisionResult
from finder.plant_walkways import (
    WALKWAY_LINES,
    line_furniture_distances,
    on_walkway,
    walkway_path,
)
from finder.sim_status import CachedSimStatus
from test_plant_search import MapVision, _photos, _vision_map

ROOT = Path(__file__).resolve().parents[1]


def test_walkway_lines_match_the_specified_centre_lines() -> None:
    from finder.hall_io import load_hall

    hall = load_hall(ROOT / "halls" / "original.json")
    edges = {
        (
            round(float(walk["x1"]), 3),
            round(float(walk["y1"]), 3),
            round(float(walk["x2"]), 3),
            round(float(walk["y2"]), 3),
        )
        for walk in hall["walkways"]
    }
    assert (0.0, -3.0, 0.0, -0.1) in edges or (0.0, -0.1, 0.0, -3.0) in edges
    assert (0.0, -0.1, -3.45, -0.1) in edges or (-3.45, -0.1, 0.0, -0.1) in edges
    assert (0.0, -0.1, 3.45, -0.1) in edges or (3.45, -0.1, 0.0, -0.1) in edges
    distances = line_furniture_distances()
    nearest = min(row[1] for rows in distances.values() for row in rows)
    assert nearest >= 0.50
    assert WALKWAY_LINES


def test_all_walking_and_photo_positions_stay_on_walkways() -> None:
    path = planned_walk(["staging", "rework", "goods receipt"], start=START_XY)
    assert path_leaves_walkway(path) is False
    for area in ("staging", "rework", "goods receipt", "blocked stock", "packing"):
        photos = area_photos(area, 90.0)
        assert len(photos) == 3
        for x, y, _heading in photos:
            assert on_walkway(x, y)
        model = area_model(area)
        assert model.candidates
        assert all(on_walkway(x, y) for x, y in model.candidates)
        assert VIEW_FOV_DEG == 100.0
        assert VIEW_RANGE_M == 3.0


def test_fixed_side_pattern_is_mirrored() -> None:
    assert area_photos("goods receipt") == [
        (3.45, -0.1, 60.0),
        (3.45, 2.1, 60.0),
        (3.45, 2.1, 15.0),
    ]
    assert area_photos("rework") == [
        (-3.45, -0.1, 120.0),
        (-3.45, 2.1, 120.0),
        (-3.45, 2.1, 165.0),
    ]
    assert area_photos("packing")[1][1] == -2.3
    assert area_photos("blocked stock")[1][0] == -3.45


def test_motion_uses_turn_then_walk_without_a_line_follower() -> None:
    source = (ROOT / "src" / "finder" / "navigation.py").read_text()
    assert "follow_line" not in source
    assert "correcting to the line" not in source
    live = (ROOT / "src" / "finder" / "plant_live.py").read_text()
    assert "follow_line" not in live
    assert "can_turn_in_place" not in live
    assert "WAYPOINT_TIMEOUT_S = 15.0" in live
    assert "PHOTO_ARRIVE_M = 0.50" in live
    assert "steer_while_walking=False" in live


def test_one_clear_photo_is_enough_and_unclear_crates_are_not_findings() -> None:
    source = (ROOT / "src" / "finder" / "plant_search.py").read_text()
    assert "needed = 1 if len(parsed) < 2 else 2" not in source
    assert "taking one extra photo" not in source
    crate = PlantObservedObject(
        type="crate",
        box_color="blue",
        ribbon="white",
        barrel_state="none",
        partly_hidden=False,
        cut_off=False,
        image_x=0.5,
        confidence=0.70,
        evidence="blue crate white strip",
    )
    assert crate_is_clear(crate)
    hidden = crate.model_copy(update={"cut_off": True, "ribbon": "unclear", "box_color": "unclear"})
    assert crate_is_unclear(hidden)
    assert not crate_is_clear(hidden)


@pytest.mark.asyncio
async def test_blocked_view_does_not_end_the_mission() -> None:
    photos = _photos()

    class SkipRobot(FakePlantRobot):
        def go_to(self, x: float, y: float) -> None:
            if self.area == "staging" and self.captures == 0 and abs(x) < 0.2:
                raise RuntimeError("route blocked")
            super().go_to(x, y)

    robot = SkipRobot(photos)
    search = PlantSearch(robot, MapVision(_vision_map(photos)), approve=True)
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    texts = [
        event.payload.get("text", "")
        for event in search.events
        if event.type == "robot_log"
    ]
    assert any("not reached" in text or "blocked" in text.lower() for text in texts)
    assert result["record_place"] == "goods receipt"


@pytest.mark.asyncio
async def test_one_photo_does_not_mark_an_area_empty() -> None:
    photos = _photos()

    class OnePhotoRobot(FakePlantRobot):
        def capture(self):
            if self.area == "rework" and self.captures >= 4:
                raise RuntimeError("camera failed")
            return super().capture()

    mapping = _vision_map(photos)
    for frame in photos["rework"]:
        mapping[frame.tobytes()] = PlantVisionResult(objects=[])
    robot = OnePhotoRobot(photos)
    search = PlantSearch(robot, MapVision(mapping), approve=True)
    await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    assert "rework" not in search.empty_areas
    assert search.area_labels.get("rework", "").startswith("not fully checked")


def test_slow_simulation_check_does_not_block_snapshot() -> None:
    def slow() -> dict[str, object]:
        time.sleep(15.0)
        return {"running": True, "remaining_s": 10.0}

    cache = CachedSimStatus(slow, interval_s=10.0)
    cache.start()
    started = time.monotonic()
    first = cache.snapshot()
    elapsed = time.monotonic() - started
    cache.stop()
    assert elapsed < 0.2
    assert "running" in first


@pytest.mark.asyncio
async def test_photos_are_not_delayed_by_a_15s_status_check() -> None:
    def slow() -> dict[str, object]:
        time.sleep(15.0)
        return {"running": True, "remaining_s": 10.0}

    cache = CachedSimStatus(slow, interval_s=10.0)
    cache.start()
    photos = _photos()
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(_vision_map(photos), delay_s=0.05), approve=True)

    async def poll() -> None:
        for _ in range(8):
            cache.snapshot()
            await asyncio.sleep(0.02)

    started = time.monotonic()
    poll_task = asyncio.create_task(poll())
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    await poll_task
    elapsed = time.monotonic() - started
    cache.stop()
    assert result["record_place"] == "goods receipt"
    assert elapsed < 15.0
    vision = [
        event.payload["text"]
        for event in search.events
        if event.type == "robot_log" and event.payload.get("source") == "VISION"
    ]
    assert vision


def test_service_stops_simulation_on_mission_end_and_interrupt() -> None:
    source = (ROOT / "src" / "finder" / "service.py").read_text()
    assert "stopping simulation" in source or "_close_robot" in source
    assert "SIGINT" in source
    live = (ROOT / "src" / "finder" / "plant_live.py").read_text()
    assert "simulation stopped:" in live
    assert "get_active" in live
    close = live.split("def close", 1)[1]
    assert "get_active" in close


def test_search_code_does_not_use_object_positions_for_views() -> None:
    names = (
        "plant_coverage.py",
        "plant_walkways.py",
        "plant_path.py",
        "plant_views.py",
        "plant_search.py",
        "plant_live.py",
        "plant_direction.py",
    )
    for name in names:
        source = (ROOT / "src" / "finder" / name).read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "eval_truth" not in node.module
        assert "(4.8, 2.5)" not in source
        assert "(3.7, 3.55)" not in source
        assert "(-4.8, 1.8)" not in source
        assert "(-5.6, 2.6)" not in source


def test_walkway_path_from_start_to_rework_uses_junctions() -> None:
    path = walkway_path(START_XY, (-3.45, 2.1))
    assert (0.0, -0.1) in path
    assert (-3.45, -0.1) in path
    assert path[-1] == (-3.45, 2.1)
    for start, end in zip([START_XY, *path], path, strict=False):
        assert on_walkway(*start, 0.05) or start == START_XY
        del end
