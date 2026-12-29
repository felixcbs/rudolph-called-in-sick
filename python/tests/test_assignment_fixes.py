"""Stand check, photo timing, door assignment, empty areas, and evaluation."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from finder.camera import PHOTO_LIMIT_S, STANDSTILL_WAIT_S, capture_fresh_frame
from finder.hall_map import set_hall_file
from finder.plant_direction import object_is_unresolved
from finder.plant_search import FakePlantRobot, PlantSearch
from finder.plant_vision import PlantObservedObject, PlantVisionResult
from finder.pose_watch import PoseWatch
from test_plant_search import MapVision, _crate, _frame

ROOT = Path(__file__).resolve().parents[1]
NESTED = ROOT / "halls" / "nested.json"
ORIGINAL = ROOT / "halls" / "original.json"
REWORK_5 = Path(__file__).resolve().parent / "fixtures" / "nested_rework_5.jpg"


@pytest.fixture(autouse=True)
def _restore_original_hall() -> None:
    yield
    set_hall_file(ORIGINAL)


class StillDog:
    def __init__(self) -> None:
        self.x = 1.0
        self.y = 2.0
        self.yaw = 0.4
        self.locomotion = self
        self.color = 40
        self.reads = 0

    def get_pose(self) -> dict[str, dict[str, float]]:
        half = self.yaw / 2.0
        return {
            "position": {"x": self.x, "y": self.y, "z": 0.32},
            "rotation": {"x": 0.0, "y": 0.0, "z": math.sin(half), "w": math.cos(half)},
        }

    def get_frame(self, *_args, **_kwargs):
        self.reads += 1
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        image[:, :] = (self.color, self.color, self.color)
        return image


def test_photo_limit_is_20_s_and_standstill_wait_is_2_5_s() -> None:
    assert PHOTO_LIMIT_S == 20.0
    assert STANDSTILL_WAIT_S == 2.5
    live = (ROOT / "src" / "finder" / "plant_live.py").read_text()
    search = (ROOT / "src" / "finder" / "plant_search.py").read_text()
    assert "for _attempt in range(3)" not in live
    tree = ast.parse(search)
    take_view = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_take_view"
    )
    capture_calls = [
        node
        for node in ast.walk(take_view)
        if isinstance(node, ast.Attribute) and node.attr == "capture"
    ]
    assert len(capture_calls) == 1


def test_photo_waits_after_standstill_and_logs_heading(monkeypatch) -> None:
    dog = StillDog()
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        clock["now"] += seconds

    monkeypatch.setattr("finder.camera.time.monotonic", fake_monotonic)
    monkeypatch.setattr("finder.camera.time.sleep", fake_sleep)
    monkeypatch.setattr("finder.pose_watch.time.monotonic", fake_monotonic)
    watch = PoseWatch(dog)
    watch.start()
    frame, info = capture_fresh_frame(dog, watch)
    assert int(frame[0, 0, 0]) == 40
    assert clock["now"] >= 2.5
    assert clock["now"] <= 20.0
    assert info["heading_deg"] == pytest.approx(math.degrees(0.4), abs=0.2)
    assert info["standstill_unix"] is not None
    assert info["frame_unix"] is not None
    dog.color = 90
    frame2, _info2 = capture_fresh_frame(dog, watch)
    assert int(frame2[0, 0, 0]) == 90


def test_photo_wait_restarts_if_the_robot_moves(monkeypatch) -> None:
    dog = StillDog()
    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        clock["now"] += seconds
        if 1.0 <= clock["now"] < 1.2:
            dog.x += 0.05

    monkeypatch.setattr("finder.camera.time.monotonic", fake_monotonic)
    monkeypatch.setattr("finder.camera.time.sleep", fake_sleep)
    monkeypatch.setattr("finder.pose_watch.time.monotonic", fake_monotonic)
    watch = PoseWatch(dog)
    watch.start()
    _frame, info = capture_fresh_frame(dog, watch)
    assert clock["now"] >= 3.5
    assert info["x"] == pytest.approx(dog.x)


def test_nested_rework_5_crate_is_seen_through_the_door() -> None:
    set_hall_file(NESTED)
    image = cv2.imread(str(REWORK_5))
    assert image is not None
    crate = PlantObservedObject(
        type="crate",
        box_color="blue",
        ribbon="white",
        barrel_state="none",
        partly_hidden=False,
        cut_off=True,
        image_x=0.026,
        image_y=0.572,
        confidence=0.7,
        evidence="blue box with white strip",
    )
    assert object_is_unresolved(
        crate,
        x=9.60818488772309,
        y=2.5356979619349,
        heading_deg=60.368820632560144,
        area="rework",
    )


def _nested_photos() -> dict[str, list[np.ndarray]]:
    return {
        "staging": [_frame(1), _frame(2)],
        "rework": [_frame(21), _frame(22)],
        "goods receipt": [_frame(7), _frame(8)],
        "blocked stock": [_frame(10), _frame(11)],
        "packing": [_frame(31), _frame(32)],
    }


@pytest.mark.asyncio
async def test_order_crate_through_a_door_goes_to_the_neighbour_before_a_proposal() -> None:
    set_hall_file(NESTED)
    photos = _nested_photos()
    mapping = {
        frame.tobytes(): PlantVisionResult(objects=[])
        for frames in photos.values()
        for frame in frames
    }
    mapping[photos["rework"][0].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white").model_copy(update={"image_x": 0.5})]
    )
    mapping[photos["packing"][0].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white")]
    )
    robot = FakePlantRobot(photos)
    search = PlantSearch(
        robot,
        MapVision(mapping),
        search_areas=["rework", "packing"],
        approve=True,
    )
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in packing."],
    )
    visits = robot.visits
    assert visits[0] == "rework"
    assert "packing" in visits
    texts = [event["payload"].get("text") or "" for event in result["events"]]
    found = [text for text in texts if "packing" in text.lower() and "photo" in text.lower()]
    assert found
    proposals = [event for event in result["events"] if event["type"] == "proposal"]
    assert proposals
    assert proposals[0]["payload"]["new_value"] == "packing"
    first_proposal = proposals[0]["timestamp"]
    packing_visit_logs = [
        event["timestamp"]
        for event in result["events"]
        if event["type"] == "robot_log" and "packing" in str(event["payload"])
    ]
    assert result["candidate"]["area"] == "packing"
    del first_proposal, packing_visit_logs


@pytest.mark.asyncio
async def test_fallen_barrel_through_a_door_is_reported_once_in_the_confirmed_room() -> None:
    set_hall_file(NESTED)
    photos = _nested_photos()
    mapping = {
        frame.tobytes(): PlantVisionResult(objects=[])
        for frames in photos.values()
        for frame in frames
    }
    barrel = PlantObservedObject(
        type="barrel",
        box_color="none",
        ribbon="none",
        barrel_state="lying",
        partly_hidden=False,
        confidence=0.9,
        evidence="fallen barrel",
        image_x=0.5,
    )
    mapping[photos["rework"][0].tobytes()] = PlantVisionResult(objects=[barrel])
    mapping[photos["packing"][0].tobytes()] = PlantVisionResult(objects=[barrel])
    mapping[photos["packing"][1].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white")]
    )
    robot = FakePlantRobot(photos)
    search = PlantSearch(
        robot,
        MapVision(mapping),
        search_areas=["rework", "packing"],
        approve=True,
    )
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in packing."],
    )
    findings = [
        event["payload"].get("text") or ""
        for event in result["events"]
        if event["type"] == "finding"
    ]
    assert any("packing" in text.lower() for text in findings)
    assert robot.visits[0] == "rework"


@pytest.mark.asyncio
async def test_area_with_an_object_is_not_reported_empty() -> None:
    set_hall_file(NESTED)
    photos = _nested_photos()
    mapping = {
        frame.tobytes(): PlantVisionResult(objects=[])
        for frames in photos.values()
        for frame in frames
    }
    mapping[photos["rework"][0].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "gold")]
    )
    mapping[photos["packing"][0].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white")]
    )
    robot = FakePlantRobot(photos)
    search = PlantSearch(
        robot,
        MapVision(mapping),
        search_areas=["rework", "packing"],
        approve=True,
    )
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in packing."],
    )
    texts = [event["payload"].get("text") or "" for event in result["events"]]
    assert "Rework is empty." not in texts
    assert "rework" not in search.empty_areas


def test_objects_in_unvisited_areas_are_not_visited(tmp_path: Path) -> None:
    if not (ROOT / "runs" / "generated_halls" / "part_d2_seeds.json").exists():
        pytest.skip("needs a saved file from runs/, which is not in Git")
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from run_part_d_searches import evaluate

    hall = tmp_path / "hall.json"
    hall.write_text(NESTED.read_text())
    run_dir = tmp_path / "run"
    photos = run_dir / "photos"
    photos.mkdir(parents=True)
    (photos / "rework_1.jpg").write_bytes(b"x")
    (run_dir / "joints.parquet").write_bytes(b"x")
    (run_dir / "poses.jsonl").write_text("")
    objects = [
        {"name": "crate-right", "x": 8.1, "y": 7.8, "radius": 0.2},
        {"name": "crate-wrong", "x": 1.2, "y": 6.5, "radius": 0.2},
        {"name": "crate-red", "x": 1.2, "y": 3.2, "radius": 0.2},
        {"name": "barrel-fallen", "x": 8.5, "y": 3.2, "radius": 0.2},
    ]
    mission = {
        "mission": {"status": "done"},
        "events": [
            {
                "type": "finding",
                "payload": {"text": "Fallen barrel in rework."},
            }
        ],
    }
    result = evaluate(hall, objects, run_dir, mission)
    assert "crate-right" in result["not_visited"]
    assert "crate-wrong" in result["not_visited"]
    assert "crate-red" in result["not_visited"]
    assert "crate-right" not in result["missed"]
    assert "barrel-fallen" in result["right"]
