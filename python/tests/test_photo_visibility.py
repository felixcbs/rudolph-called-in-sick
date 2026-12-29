"""New door photo rule must see crates. No simulation and no live poses."""

from __future__ import annotations

from pathlib import Path

import hall_check_reference as ref
import numpy as np

from finder.hall_io import load_hall, official_plan

ROOT = Path(__file__).resolve().parents[1]
HALLS = [
    ROOT / "halls" / "nested.json",
    ROOT / "halls" / "generated" / "corridor-side" / "accepted.json",
]


def test_door_rooms_see_most_random_crates() -> None:
    for hall_path in HALLS:
        hall = load_hall(hall_path)
        plan = official_plan(hall)
        for area in plan["areas"]:
            area["photos"] = ref.photo_rule(area)
        rng = np.random.default_rng(ref.SEED)
        obstacles = ref.obst(plan)
        for area in plan["areas"]:
            if not area.get("door"):
                continue
            hits = 0
            for _ in range(ref.N):
                crate = ref.place(plan, area, rng)
                views = [
                    ref.width(obstacles, pose, crate)
                    for pose in ref.err_nominal(area["photos"], area, rng)
                ]
                if any(share >= 0.60 and pixels >= 35.0 for share, pixels in views):
                    hits += 1
            rate = hits / float(ref.N)
            assert rate >= 0.95, f"{hall_path.name} {area['name']} visibility {rate:.3f}"
