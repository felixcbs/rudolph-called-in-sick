"""Broken vision answers are repaired or skipped. No network."""

from __future__ import annotations

import json

import numpy as np
import pytest

from finder.plant_search import FakePlantRobot, PlantSearch
from finder.plant_vision import PlantVisionParseError, parse_plant_vision_result, repair_plant_json
from test_plant_search import MapVision, _photos, _vision_map

BROKEN = '{"objects":[{"type":"crate","box_color":"blue" "ribbon":"white","barrel_state":"none","partly_hidden":false,"confidence":0.9,"evidence":"blue crate white strip"}]}'  # noqa: E501


def test_tolerant_repair_reads_a_missing_comma_without_adding_objects() -> None:
    repaired = repair_plant_json(BROKEN)
    parsed = parse_plant_vision_result(BROKEN)
    assert len(parsed.objects) == 1
    assert parsed.objects[0].box_color == "blue"
    assert parsed.objects[0].ribbon == "white"
    assert json.loads(repaired)["objects"][0]["type"] == "crate"


def test_unrepairable_answer_does_not_invent_objects() -> None:
    with pytest.raises(ValueError):
        parse_plant_vision_result("not json at all")


class BrokenThenGood:
    def __init__(self) -> None:
        self.calls = 0

    async def describe_plant(self, image_bgr: np.ndarray):
        self.calls += 1
        if self.calls < 3:
            raise PlantVisionParseError("bad json", BROKEN.replace('"blue" "ribbon"', '"blue"'))
        return parse_plant_vision_result(
            '{"objects":[{"type":"other","box_color":"none","ribbon":"none","barrel_state":"none","partly_hidden":false,"confidence":0.4,"evidence":"empty floor"}]}'  # noqa: E501
        )


class AlwaysBroken:
    def __init__(self) -> None:
        self.calls = 0

    async def describe_plant(self, image_bgr: np.ndarray):
        self.calls += 1
        raise PlantVisionParseError("bad json", "{broken")


@pytest.mark.asyncio
async def test_failed_photo_does_not_stop_the_search_or_wait_for_a_person() -> None:
    photos = _photos()
    mapping = _vision_map(photos)
    broken = photos["staging"][0]

    class OneBroken(MapVision):
        async def describe_plant(self, image_bgr: np.ndarray):
            if image_bgr.tobytes() == broken.tobytes():
                raise PlantVisionParseError("bad json", "{broken")
            return await super().describe_plant(image_bgr)

        async def look(self, image_bgr, request, closeup=False):
            if not closeup and image_bgr.tobytes() == broken.tobytes():
                raise PlantVisionParseError("bad json", "{broken")
            return await super().look(image_bgr, request, closeup=closeup)

    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, OneBroken(mapping), approve=True)
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise in packing."],
    )
    texts = [event["payload"].get("text", "") for event in result["events"]]
    assert "I cannot evaluate photos at the moment." not in texts
    assert result["vision_blocked"] is False
    assert any("not fully checked" in text for text in texts)
    assert robot.visits.count("staging") >= 1
    assert "rework" in robot.visits or "packing" in robot.visits
