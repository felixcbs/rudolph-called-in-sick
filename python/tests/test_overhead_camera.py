"""Overhead camera placement from a hall file. No simulation."""

from finder.hall_io import load_hall
from finder.overhead_camera import overhead_crop_box, place_overhead_camera


def test_original_hall_overhead_camera_passes() -> None:
    placement = place_overhead_camera("halls/original.json")
    assert placement["look"] == "straight down"
    assert placement["long_axis"] == "x"
    assert placement["z"] > 2.4
    assert placement["check"]["passed"] is True
    assert placement["check"]["corners_inside"] is True
    assert placement["check"]["walkways_visible"] is True
    assert placement["check"]["floor_visible_ratio"] >= 0.95
    hall = load_hall("halls/original.json")
    x0, y0, x1, y1 = overhead_crop_box(hall, placement, 640, 360)
    assert x1 - x0 > 200
    assert y1 - y0 > 120


def test_nested_and_corridor_overhead_camera_pass() -> None:
    for name in ("nested", "corridor"):
        placement = place_overhead_camera(f"halls/{name}.json")
        assert placement["check"]["passed"] is True, (name, placement["check"])
