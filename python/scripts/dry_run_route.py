"""Drive the remaining M2 route in the free playground and print poses."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from finder.cyberwave_session import PLAYGROUND_MODE, open_twin_session
from finder.navigation import Navigator, xy_of, yaw_from_quaternion
from finder.pose_watch import PoseWatch, wait_for_first_pose, wait_until_stable

ROOT = Path(__file__).resolve().parents[1]

REMAINING_ROUTE = [
    ("passage_a", (2.2, -1.1), None),
    ("passage_b", (3.8, -1.1), None),
    ("fireplace", (4.8, 0.4), (5.9, -0.2)),
    ("empty_fireplace_alone", (5.4, 1.0), (6.7, 1.0)),
    ("empty_north_right", (4.2, 1.6), (4.2, 2.4)),
    ("via_mid_right", (4.2, -1.6), None),
    ("empty_east_wall", (5.8, -1.6), (6.9, -1.6)),
    ("empty_south_right", (5.2, -1.8), (5.2, -2.4)),
    ("passage_b_return", (3.8, -1.1), None),
    ("passage_a_return", (2.2, -1.1), None),
    ("empty_south_left", (0.2, -1.8), (0.2, -2.4)),
    ("empty_west_wall", (-2.2, -1.8), (-2.9, -1.8)),
    ("empty_tree_alone", (-2.2, 0.6), (-2.2, 1.7)),
    ("empty_south_left_2", (-1.0, -1.8), (-1.0, -2.4)),
    ("empty_sofa_alone", (0.6, 2.0), (1.8, 2.0)),
]


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Missing environment variable: {name}")
    return value


def print_pose(label: str, pose: dict[str, dict[str, float]]) -> None:
    x, y = xy_of(pose)
    yaw = yaw_from_quaternion(pose["rotation"])
    print(f"{label}: x={x:.3f} y={y:.3f} yaw={yaw:.3f}", flush=True)


def main() -> int:
    load_dotenv(ROOT / ".env")
    environment_id = require_env("CYBERWAVE_ENVIRONMENT_ID")
    twin_id = require_env("CYBERWAVE_TWIN_ID")
    cw = None
    dog = None
    try:
        cw, dog = open_twin_session(
            environment_id,
            twin_id,
            mode=PLAYGROUND_MODE,
        )
        wait_for_first_pose(dog)
        watch = PoseWatch(dog)
        watch.start()
        start = wait_until_stable(watch)
        print_pose("start", start)
        nav = Navigator(dog, watch)
        for name, target, look in REMAINING_ROUTE:
            print(f"leg {name} target={target}", flush=True)
            reached = nav.go_to(target[0], target[1])
            print_pose(f"reached {name}", reached)
            if look is not None:
                looked = nav.look_at(look)
                print_pose(f"look {name}", looked)
        print("PLAYGROUND DRY RUN PASSED")
        return 0
    except Exception as exc:
        print(f"PLAYGROUND DRY RUN FAILED: {type(exc).__name__}: {exc}")
        if dog is not None:
            try:
                dog.locomotion.stop()
            except Exception:
                pass
        return 1
    finally:
        if cw is not None:
            cw.disconnect()


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    sys.exit(main())
