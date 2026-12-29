"""Fixed photo pattern tests. No network and no true crate poses in the search."""

from __future__ import annotations

import ast
from pathlib import Path

from finder.plant_coverage import area_model
from finder.plant_search import crate_is_unclear
from finder.plant_views import area_photos
from finder.plant_vision import PLANT_VISION_PROMPT, PlantObservedObject
from finder.plant_walkways import on_walkway
from plant_eval_truth import BARRELS, CRATES

ROOT = Path(__file__).resolve().parents[1]


def test_moving_a_crate_does_not_change_the_photo_pattern() -> None:
    first = area_photos("goods receipt", 90.0)
    second = area_photos("goods receipt", 90.0)
    assert first == second
    source = (ROOT / "src" / "finder" / "plant_views.py").read_text()
    coverage = (ROOT / "src" / "finder" / "plant_coverage.py").read_text()
    for crate in CRATES.values():
        assert str(crate["xy"]) not in source
        assert str(crate["xy"]) not in coverage
    assert str(BARRELS["barrel-fallen"]["xy"]) not in source
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "eval_truth" not in node.module


def test_same_photo_pattern_for_every_area() -> None:
    for area in ("staging", "rework", "goods receipt", "blocked stock", "packing"):
        model = area_model(area)
        assert int(model.floor.sum()) > 0
        photos = area_photos(area, 90.0)
        assert len(photos) == 3
        for x, y, _heading in photos:
            assert on_walkway(x, y)


def test_prompt_has_no_expected_place_or_result() -> None:
    prompt = PLANT_VISION_PROMPT.lower()
    for banned in ("goods receipt", "rework", "staging", "expected", "order 2412", "white ribbon"):
        assert banned not in prompt
    assert "image_x" in PLANT_VISION_PROMPT
    assert "image_y" in PLANT_VISION_PROMPT
    assert "cut_off" in PLANT_VISION_PROMPT
    assert "unclear" in prompt


def test_cut_off_crate_without_both_labels_is_unclear() -> None:
    obj = PlantObservedObject(
        type="crate",
        box_color="blue",
        ribbon="white",
        barrel_state="none",
        partly_hidden=True,
        cut_off=False,
        image_x=0.2,
        confidence=0.6,
        evidence="blue crate faint strip",
    )
    hidden = obj.model_copy(update={"ribbon": "unclear"})
    assert crate_is_unclear(hidden)
    clear = obj.model_copy(update={"confidence": 0.90, "partly_hidden": False})
    assert not crate_is_unclear(clear)
    gray = obj.model_copy(
        update={"box_color": "gray", "ribbon": "unclear", "partly_hidden": True}
    )
    assert not crate_is_unclear(gray)
