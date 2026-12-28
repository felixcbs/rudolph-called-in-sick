"""True crate and barrel poses for evaluation only.

Search, planner, mission, and robot code must never import this module.
"""

from __future__ import annotations

CRATES = {
    "crate-right": {
        "xy": (4.8, 2.5),
        "area": "goods receipt",
        "box_color": "blue",
        "ribbon": "white",
    },
    "crate-wrong": {
        "xy": (-4.8, 1.8),
        "area": "rework",
        "box_color": "blue",
        "ribbon": "gold",
    },
    "crate-red": {
        "xy": (-5.6, 2.6),
        "area": "rework",
        "box_color": "red",
        "ribbon": "gold",
    },
}
BARRELS = {
    "barrel-1": {"xy": (3.32, -3.5), "state": "standing", "area": "packing"},
    "barrel-2": {"xy": (3.72, -3.5), "state": "standing", "area": "packing"},
    "barrel-fallen": {"xy": (3.7, 3.55), "state": "lying", "area": "goods receipt"},
}
BARREL_RADIUS_M = 0.175
CRATE_HALF_M = 0.23


def eval_objects() -> dict[str, dict]:
    """True shapes for evaluation only. Search code must not import this."""
    from finder.navigation import Box
    from finder.plant_scene import OBSTACLES

    objects: dict[str, dict] = {
        box.name: {"kind": "box", "box": box, "known": True} for box in OBSTACLES
    }
    for name, info in BARRELS.items():
        cx, cy = info["xy"]
        if info["state"] == "standing":
            objects[name] = {
                "kind": "circle",
                "x": cx,
                "y": cy,
                "radius": BARREL_RADIUS_M,
                "known": False,
            }
        else:
            objects[name] = {
                "kind": "box",
                "box": Box(name, cx - 0.40, cy - BARREL_RADIUS_M, cx + 0.40, cy + BARREL_RADIUS_M),
                "known": False,
            }
    for name, info in CRATES.items():
        cx, cy = info["xy"]
        objects[name] = {
            "kind": "box",
            "box": Box(
                name,
                cx - CRATE_HALF_M,
                cy - CRATE_HALF_M,
                cx + CRATE_HALF_M,
                cy + CRATE_HALF_M,
            ),
            "known": False,
        }
    return objects
