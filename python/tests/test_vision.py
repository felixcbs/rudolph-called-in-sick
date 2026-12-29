"""Vision parsing tests. No network."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from finder.vision import (
    FakeVision,
    VisionResult,
    build_prompt,
    parse_vision_result,
    scale_down_if_needed,
)


def test_prompt_has_no_expected_list_or_match_id() -> None:
    prompt = build_prompt()
    assert "simplified 3D rendering" in prompt
    assert "Furniture is also made of plain boxes" in prompt
    assert "One such strip is enough to report a" in prompt
    assert "ribbon with its color" in prompt
    assert "30 cm above the floor" in prompt
    assert "crossing strips in a different color" not in prompt
    assert "matches_item_id" not in prompt
    assert "Expected list" not in prompt
    assert "Skip walls and floor" in prompt
    assert "present, sofa, tree, fireplace, other" in prompt
    assert "Return compact JSON only" in prompt


def test_parse_rejects_long_evidence() -> None:
    raw = """
    {"objects":[{"type":"sofa","main_color":"grey","ribbon":"none",
    "partly_hidden":false,"confidence":0.9,
    "evidence":"one two three four five six seven eight nine ten eleven twelve thirteen"}]}
    """
    with pytest.raises(ValidationError):
        parse_vision_result(raw)


def test_parse_skips_walls_and_floor() -> None:
    raw = """
    {"objects":[
      {"type":"wall","main_color":"beige","ribbon":"none","partly_hidden":false,
       "confidence":0.9,"evidence":"flat beige wall"},
      {"type":"present","main_color":"red","ribbon":"yellow","partly_hidden":false,
       "confidence":0.9,"evidence":"red box yellow strips"}
    ]}
    """
    result = parse_vision_result(raw)
    assert [obj.type for obj in result.objects] == ["present"]


def test_never_upscales_and_downscales_wide_images() -> None:
    small = np.zeros((360, 640, 3), dtype=np.uint8)
    assert scale_down_if_needed(small).shape[1] == 640
    wide = np.zeros((720, 1280, 3), dtype=np.uint8)
    scaled = scale_down_if_needed(wide)
    assert scaled.shape[1] == 1024
    assert scaled.shape[0] == 576


async def test_fake_vision_returns_scripted_result() -> None:
    fake = FakeVision([VisionResult(objects=[])])
    result = await fake.describe(np.zeros((10, 10, 3), dtype=np.uint8))
    assert result.objects == []
    assert fake.calls == 1
