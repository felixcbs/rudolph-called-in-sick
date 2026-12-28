"""Second look, empty rule, unclear merge, and checked-area list. No network."""

from __future__ import annotations

import numpy as np
import pytest

from finder.plant_search import (
    FakePlantRobot,
    PlantSearch,
    needs_second_look,
    unique_areas,
)
from finder.plant_vision import PlantObservedObject, PlantVisionResult, enlarge_crop
from test_plant_search import MapVision, _crate, _photos, _vision_map


def _barrel_as_crate() -> PlantObservedObject:
    return PlantObservedObject(
        type="barrel",
        box_color="blue",
        ribbon="white",
        barrel_state="standing",
        partly_hidden=False,
        image_x=0.5,
        image_y=0.55,
        confidence=0.85,
        evidence="small blue barrel with white stripe",
    )


class CloseupVision(MapVision):
    def __init__(self, mapping, closeup: PlantVisionResult) -> None:
        super().__init__(mapping)
        self.closeup = closeup
        self.closeup_calls = 0

    async def describe_closeup(self, image_bgr: np.ndarray) -> PlantVisionResult:
        self.closeup_calls += 1
        assert image_bgr.shape[1] >= 24
        return self.closeup


def test_known_label_with_wrong_type_needs_a_second_look() -> None:
    assert needs_second_look(_barrel_as_crate())
    assert not needs_second_look(_crate("blue", "white"))
    low = _crate("blue", "white").model_copy(update={"confidence": 0.6})
    assert needs_second_look(low)
    swapped = _crate("gold", "blue")
    assert needs_second_look(swapped)
    named_other = _crate("blue", "white").model_copy(update={"type": "other"})
    assert needs_second_look(named_other)


def test_enlarge_crop_scales_three_to_four_times() -> None:
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    crop, box = enlarge_crop(image, 0.65, 0.62)
    width = box[2] - box[0]
    assert crop.shape[1] == width * 4
    assert 3 <= crop.shape[1] / width <= 4


def test_checked_areas_are_unique() -> None:
    assert unique_areas(["staging", "goods receipt", "goods receipt", "packing"]) == [
        "staging",
        "goods receipt",
        "packing",
    ]


@pytest.mark.asyncio
async def test_second_look_can_correct_a_known_label() -> None:
    photos = _photos()
    mapping = _vision_map(photos)
    mapping[photos["goods receipt"][0].tobytes()] = PlantVisionResult(
        objects=[_barrel_as_crate()]
    )
    mapping[photos["goods receipt"][1].tobytes()] = PlantVisionResult(objects=[])
    mapping[photos["goods receipt"][2].tobytes()] = PlantVisionResult(objects=[])
    vision = CloseupVision(
        mapping,
        PlantVisionResult(objects=[_crate("blue", "white")]),
    )
    robot = FakePlantRobot(photos)
    search = PlantSearch(
        robot,
        vision,
        search_areas=["staging", "rework", "goods receipt"],
        approve=True,
    )
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    texts = [event["payload"].get("text") or "" for event in result["events"]]
    assert any("goods receipt" in text for text in texts)
    assert result["record_place"] == "goods receipt"


@pytest.mark.asyncio
async def test_fallen_barrel_does_not_make_the_area_empty() -> None:
    photos = _photos()
    mapping = _vision_map(photos)
    for frame in photos["goods receipt"]:
        mapping[frame.tobytes()] = PlantVisionResult(objects=[])
    mapping[photos["packing"][0].tobytes()] = PlantVisionResult(
        objects=[
            PlantObservedObject(
                type="barrel",
                box_color="none",
                ribbon="none",
                barrel_state="lying",
                partly_hidden=False,
                confidence=0.9,
                evidence="fallen barrel",
            )
        ]
    )
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(mapping), approve=True)
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in packing."],
    )
    texts = [event["payload"].get("text") or "" for event in result["events"]]
    assert "packing" not in search.empty_areas
    assert any("packing" in text.lower() for text in texts)
    assert not any(text == "Packing is empty." for text in texts)
    checked = [
        event["payload"].get("text") or ""
        for event in result["events"]
        if event["type"] == "finding" and "Checked:" in (event["payload"].get("text") or "")
    ]
    if checked:
        names = checked[0].split("Checked:", 1)[1]
        parts = [part.strip() for part in names.split(",") if part.strip()]
        assert parts == unique_areas(parts)


@pytest.mark.asyncio
async def test_route_log_uses_singular_waypoint() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(_vision_map(photos)), approve=True)
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    logs = [
        event["payload"].get("text") or ""
        for event in result["events"]
        if event["type"] == "robot_log"
    ]
    assert not any("1 waypoints" in line for line in logs)
