"""Copied decoration primitives keep original z values. No simulation."""

from __future__ import annotations

import json
from pathlib import Path

from finder.hall_build import hall_primitives
from finder.hall_io import load_hall

ROOT = Path(__file__).resolve().parents[1]


def test_copied_decoration_keeps_original_z_and_shifts_only_xy() -> None:
    template = json.loads((ROOT / "halls" / "decoration_template.json").read_text())
    hall = load_hall(ROOT / "halls" / "nested.json")
    furniture = {str(item.get("name")): item for item in hall.get("furniture") or []}
    prims = {item["name"]: item for item in hall_primitives(hall, [])}
    groups = {
        "santa": "santa",
        "tree": "tree",
        "standing-barrel-1": "standing-barrel-1",
        "standing-barrel-2": "standing-barrel-2",
    }
    for group, furniture_name in groups.items():
        rect = furniture[furniture_name]["rect"]
        cx = 0.5 * (float(rect[0]) + float(rect[2]))
        cy = 0.5 * (float(rect[1]) + float(rect[3]))
        originals = template["groups"][group]
        origin = originals[0]
        if group == "santa":
            origin = next(item for item in originals if item["name"] == "santa-body")
        elif group == "tree":
            origin = next(item for item in originals if item["name"] == "tree-trunk")
        origin_pose = origin["compiled"]["pose"]["position"]
        dx = cx - float(origin_pose["x"])
        dy = cy - float(origin_pose["y"])
        for original in originals:
            name = (
                str(original["name"])
                .replace("barrel-1", "standing-barrel-1")
                .replace("barrel-2", "standing-barrel-2")
            )
            copied = prims[name]
            assert copied["position"]["z"] == original["position"]["z"]
            assert (
                copied["compiled"]["pose"]["position"]["z"]
                == original["compiled"]["pose"]["position"]["z"]
            )
            assert (
                copied["compiled"]["bbox"]["min"]["z"] == original["compiled"]["bbox"]["min"]["z"]
            )
            assert (
                copied["compiled"]["bbox"]["max"]["z"] == original["compiled"]["bbox"]["max"]["z"]
            )
            assert (
                abs(
                    float(copied["compiled"]["pose"]["position"]["x"])
                    - (float(original["compiled"]["pose"]["position"]["x"]) + dx)
                )
                < 1e-9
            )
            assert (
                abs(
                    float(copied["compiled"]["pose"]["position"]["y"])
                    - (float(original["compiled"]["pose"]["position"]["y"]) + dy)
                )
                < 1e-9
            )
            assert copied["parameters"] == original["parameters"]
            assert copied["size"] == original["size"]
