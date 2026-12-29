"""Only orange, brown, none, or unclear lying barrels count as fallen."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from finder.plant_search import FakePlantRobot, PlantSearch
from finder.plant_vision import parse_plant_vision_result
from test_plant_search import MapVision, _photos, _vision_map

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "tests" / "fixtures" / "staging_1_resend.jsonl"


@pytest.mark.asyncio
async def test_staging_1_resend_creates_no_fallen_barrel_finding() -> None:
    row = json.loads(RAW.read_text().splitlines()[0])
    parsed = parse_plant_vision_result(row["raw"])
    photos = _photos()
    mapping = _vision_map(photos)
    for frame in photos["staging"]:
        mapping[frame.tobytes()] = parsed
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(mapping), search_areas=["staging"], approve=True)
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in packing."],
    )
    findings = [
        event["payload"].get("sentence") or event["payload"].get("text") or ""
        for event in result["events"]
        if event["type"] == "finding"
    ]
    assert not any("fallen barrel" in text.lower() for text in findings)
