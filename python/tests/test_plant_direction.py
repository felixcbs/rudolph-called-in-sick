"""Direction check and gap views. No network and no true object poses."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from finder.plant_direction import object_direction_deg, ray_passes_through_area
from finder.plant_search import (
    FakePlantRobot,
    PlantSearch,
    crate_is_furniture,
    filter_result_for_photo,
)
from finder.plant_vision import PlantObservedObject, PlantVisionResult
from test_plant_search import MapVision, _crate, _photos, _vision_map

ROOT = Path(__file__).resolve().parents[1]


def _obj(
    *,
    color: str,
    ribbon: str,
    image_x: float,
    obj_type: str = "crate",
    barrel_state: str = "none",
    hidden: bool = False,
    cut_off: bool = False,
    confidence: float = 0.9,
) -> PlantObservedObject:
    return PlantObservedObject(
        type=obj_type,  # type: ignore[arg-type]
        box_color=color,
        ribbon=ribbon,
        barrel_state=barrel_state,  # type: ignore[arg-type]
        partly_hidden=hidden,
        cut_off=cut_off,
        image_x=image_x,
        confidence=confidence,
        evidence=f"{color} {obj_type}",
    )


def test_direction_formula_matches_the_camera() -> None:
    heading = 124.4
    image_x = 0.23
    expected = heading - __import__("math").degrees(
        __import__("math").atan((image_x - 0.5) * 640 / 185)
    )
    assert object_direction_deg(heading, image_x) == pytest.approx(expected)


def test_last_run_gray_cabinet_ray_misses_staging() -> None:
    assert not ray_passes_through_area(0.028, -0.291, 124.4, 0.23, "staging")
    filtered, ignored = filter_result_for_photo(
        PlantVisionResult(
            objects=[_obj(color="gray", ribbon="unclear", image_x=0.23, hidden=True)]
        ),
        area="staging",
        x=0.028,
        y=-0.291,
        heading_deg=124.4,
    )
    assert filtered.objects == []
    assert ignored == []


def test_blue_white_crate_seen_through_the_gap_is_ignored_for_staging() -> None:
    filtered, ignored = filter_result_for_photo(
        PlantVisionResult(objects=[_crate("blue", "white").model_copy(update={"image_x": 0.25})]),
        area="staging",
        x=0.0,
        y=-0.1,
        heading_deg=130.0,
    )
    assert filtered.objects == []
    assert ray_passes_through_area(0.0, -0.1, 130.0, 0.25, "rework")
    del ignored


def test_gray_brown_and_dark_boxes_without_ribbon_are_furniture() -> None:
    for color in ("gray", "brown", "dark", "dark teal"):
        obj = _obj(color=color, ribbon="none", image_x=0.5)
        assert crate_is_furniture(obj)
    blue = _obj(color="blue", ribbon="unclear", image_x=0.5, hidden=True)
    assert not crate_is_furniture(blue)


def test_direction_code_does_not_use_true_object_poses() -> None:
    source = (ROOT / "src" / "finder" / "plant_direction.py").read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "eval_truth" not in node.module
    assert "(4.8, 2.5)" not in source
    assert "(-4.8, 1.8)" not in source


@pytest.mark.asyncio
async def test_gap_object_does_not_create_a_staging_finding() -> None:
    photos = _photos()
    mapping = _vision_map(photos)
    mapping[photos["staging"][2].tobytes()] = PlantVisionResult(
        objects=[
            _obj(color="gray", ribbon="unclear", image_x=0.23, hidden=True, confidence=0.4),
            _crate("blue", "white").model_copy(update={"image_x": 0.25}),
        ]
    )
    mapping[photos["rework"][2].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "gold"), _crate("red", "gold")]
    )
    mapping[photos["goods receipt"][0].tobytes()] = PlantVisionResult(
        objects=[
            _crate("blue", "white"),
            PlantObservedObject(
                type="barrel",
                box_color="none",
                ribbon="none",
                barrel_state="lying",
                partly_hidden=False,
                confidence=0.9,
                evidence="fallen barrel",
            ),
        ]
    )
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(mapping), approve=True)
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    texts = [event["payload"].get("text") or "" for event in result["events"]]
    assert any("staging" in text.lower() for text in texts)
    assert not any("cannot identify" in text for text in texts)
    assert result["record_place"] == "goods receipt"


@pytest.mark.asyncio
async def test_blue_unclear_crate_inside_the_area_is_reported() -> None:
    photos = _photos()
    mapping = _vision_map(photos)
    for frame in photos["staging"]:
        mapping[frame.tobytes()] = PlantVisionResult(objects=[])
    mapping[photos["staging"][1].tobytes()] = PlantVisionResult(
        objects=[_obj(color="blue", ribbon="unclear", image_x=0.5, hidden=True, confidence=0.5)]
    )
    robot = FakePlantRobot(photos)
    search = PlantSearch(
        robot,
        MapVision(mapping),
        search_areas=["staging", "rework", "goods receipt"],
        approve=True,
    )
    await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    assert "staging" not in search.empty_areas
