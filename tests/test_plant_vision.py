"""Plant vision prompt tests. No network."""

from __future__ import annotations

from finder.hall_map import area_names
from finder.navigation import CAMERA_FOV_DEG
from finder.plant_scene import CLEARANCE_M, clearance_m
from finder.plant_views import area_photos
from finder.plant_vision import CLOSEUP_PROMPT, PLANT_VISION_PROMPT, parse_plant_vision_result
from finder.vision import build_prompt


def test_present_finder_prompt_is_unchanged() -> None:
    prompt = build_prompt()
    assert "present, sofa, tree, fireplace, other" in prompt
    assert "crate, barrel, figure, furniture, other" not in prompt


def test_plant_prompt_does_not_name_expected_objects() -> None:
    prompt = PLANT_VISION_PROMPT
    assert "crate, barrel, figure, furniture, other" in prompt
    assert "vertical strip" in prompt
    assert "crossing on top is not visible" in prompt
    collapsed = " ".join(prompt.split())
    assert "run from its top to its bottom edge" in collapsed
    assert "behind or above the box is not a ribbon" in collapsed
    assert "blue crate" not in prompt
    assert "white ribbon" not in prompt
    assert "gold" not in prompt
    assert "Santa" not in prompt
    assert "order" not in prompt
    assert "image_y" in prompt


def test_closeup_prompt_is_neutral() -> None:
    prompt = CLOSEUP_PROMPT
    assert "shape" in prompt
    assert "box color" in prompt
    assert "ribbon" in prompt
    assert "order" not in prompt.lower()
    assert "blue crate" not in prompt
    assert "white ribbon" not in prompt
    assert "gold" not in prompt
    assert "first answer" not in prompt.lower()
    assert "expected" not in prompt.lower()


def test_plant_parser_accepts_figure_and_barrel() -> None:
    raw = """
    {"objects":[
      {"type":"person","box_color":"none","ribbon":"none","barrel_state":"none",
       "partly_hidden":false,"confidence":0.9,"evidence":"red figure standing"},
      {"type":"barrel","box_color":"none","ribbon":"none","barrel_state":"lying",
       "partly_hidden":false,"confidence":0.8,"evidence":"barrel on its side"}
    ]}
    """
    result = parse_plant_vision_result(raw)
    assert [obj.type for obj in result.objects] == ["figure", "barrel"]
    assert result.objects[1].barrel_state == "lying"


def test_horizontal_fov_is_120() -> None:
    assert CAMERA_FOV_DEG == 120.0


def test_photo_viewpoints_keep_clearance() -> None:
    points = [(area, x, y) for area in area_names() for x, y, _heading in area_photos(area)]
    for name, x, y in points:
        assert clearance_m(x, y) + 1e-6 >= CLEARANCE_M, name
