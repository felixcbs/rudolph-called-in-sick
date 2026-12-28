"""Collect remaining M2 frames. Keeps existing files and stops the simulation in finally."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from cyberwave import Cyberwave
from dotenv import load_dotenv

from finder.cyberwave_session import SIMULATION_MODE, open_twin_session
from finder.navigation import Navigator, visible_presents, xy_of, yaw_from_quaternion
from finder.pose_watch import PoseWatch, wait_for_first_pose, wait_until_stable

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs" / "m2"
SIM_DURATION_S = 1200
FRAME_TIMEOUT_S = 60.0
SETTLE_S = 2.0
YAW_RATE = 0.5
SENSOR_ID = "front_camera"

FIRE_LOOK = (5.9, -0.2)
CAPTURES = [
    {
        "file": "fireplace_01.jpg",
        "group": "fireplace",
        "xy": (4.8, 0.4),
        "look": FIRE_LOOK,
        "label": "blue present, white ribbon, fireplace behind",
    },
    {
        "file": "empty_fireplace_alone.jpg",
        "group": "empty",
        "xy": (5.4, 1.0),
        "look": (6.7, 1.0),
        "label": "empty: fireplace alone",
    },
    {
        "file": "empty_north_right.jpg",
        "group": "empty",
        "xy": (4.2, 1.6),
        "look": (4.2, 2.4),
        "label": "empty: north wall, right room",
    },
    {
        "file": "empty_east_wall.jpg",
        "group": "empty",
        "xy": (5.8, -1.6),
        "look": (6.9, -1.6),
        "via": [(4.2, -1.6)],
        "label": "empty: east wall, right room",
    },
    {
        "file": "empty_south_right.jpg",
        "group": "empty",
        "xy": (5.2, -1.8),
        "look": (5.2, -2.4),
        "label": "empty: south wall, right room",
    },
    {
        "file": "empty_south_left.jpg",
        "group": "empty",
        "xy": (0.2, -1.8),
        "look": (0.2, -2.4),
        "label": "empty: south wall, left room",
    },
    {
        "file": "empty_west_wall.jpg",
        "group": "empty",
        "xy": (-2.2, -1.8),
        "look": (-2.9, -1.8),
        "label": "empty: west wall, left room",
    },
    {
        "file": "empty_tree_alone.jpg",
        "group": "empty",
        "xy": (-2.2, 0.6),
        "look": (-2.2, 1.7),
        "label": "empty: tree alone",
    },
    {
        "file": "empty_south_left_2.jpg",
        "group": "empty",
        "xy": (-1.0, -1.8),
        "look": (-1.0, -2.4),
        "label": "empty: south wall, left room, second view",
    },
    {
        "file": "empty_sofa_alone.jpg",
        "group": "empty",
        "xy": (0.6, 2.0),
        "look": (1.8, 2.0),
        "label": "empty: sofa alone",
    },
]


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Missing environment variable: {name}")
    return value


PROPOSED_LABELS = {
    "tree_01.jpg": "red present, gold ribbon, tree behind",
    "tree_02.jpg": "red present, gold ribbon, tree behind",
    "tree_03.jpg": "red present, gold ribbon, tree behind",
    "tree_04.jpg": "red present, gold ribbon, tree behind",
    "tree_05.jpg": "red present, gold ribbon, tree behind",
    "sofa_01.jpg": "yellow present, purple ribbon, sofa behind",
    "sofa_02.jpg": "yellow present, purple ribbon, sofa behind",
    "sofa_03.jpg": "yellow present, purple ribbon, sofa behind",
    "sofa_04.jpg": "yellow present, purple ribbon, sofa behind",
    "sofa_05.jpg": "yellow present, purple ribbon, sofa behind",
}


def capture_frame(dog: Any, path: Path) -> np.ndarray:
    deadline = time.monotonic() + FRAME_TIMEOUT_S
    while time.monotonic() < deadline:
        frame = dog.get_frame("numpy", sensor_id=SENSOR_ID)
        if frame is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), frame):
                raise RuntimeError(f"Failed to write {path}")
            print(f"saved {path.name} shape={tuple(frame.shape)}", flush=True)
            return frame
        time.sleep(1.0)
    raise TimeoutError(f"No frame after {FRAME_TIMEOUT_S:.0f}s")


def stop_simulation(cw: Cyberwave, environment_id: str) -> bool:
    sim = cw.environments.simulations.get_active(environment_id)
    if sim is not None:
        print(f"stopping simulation {sim.simulation_id} status={sim.status}", flush=True)
        sim.stop()
    remaining = cw.environments.simulations.get_active(environment_id)
    stopped = remaining is None
    print(f"simulation stopped: {stopped}", flush=True)
    return stopped


def load_rows() -> list[dict[str, Any]]:
    path = RUN_DIR / "frames.json"
    if not path.exists():
        return []
    return list(json.loads(path.read_text()).get("frames", []))


def save_meta(rows: list[dict[str, Any]]) -> None:
    (RUN_DIR / "frames.json").write_text(json.dumps({"frames": rows}, indent=2) + "\n")


def existing_files() -> set[str]:
    return {path.name for path in RUN_DIR.glob("*.jpg") if path.name != "contact_sheet.jpg"}


def make_contact_sheet(rows: list[dict[str, Any]]) -> Path:
    thumbs: list[np.ndarray] = []
    for index, row in enumerate(rows, start=1):
        image = cv2.imread(str(RUN_DIR / row["file"]))
        if image is None:
            continue
        thumb = cv2.resize(image, (320, 180))
        caption = f"{index:02d} {row['file'].replace('.jpg', '')}"
        cv2.putText(
            thumb,
            caption,
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        label = str(
            row.get("label")
            or PROPOSED_LABELS.get(row["file"])
            or next(
                (
                    str(capture["label"])
                    for capture in CAPTURES
                    if capture["file"] == row["file"]
                ),
                "",
            )
        )
        if label:
            cv2.putText(
                thumb,
                label[:42],
                (8, 168),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        thumbs.append(thumb)
    cols = 6
    rows_n = math.ceil(len(thumbs) / cols) if thumbs else 1
    sheet = np.zeros((rows_n * 180, cols * 320, 3), dtype=np.uint8)
    for index, thumb in enumerate(thumbs):
        r, c = divmod(index, cols)
        sheet[r * 180 : (r + 1) * 180, c * 320 : (c + 1) * 320] = thumb
    path = RUN_DIR / "contact_sheet.jpg"
    cv2.imwrite(str(path), sheet)
    return path


def planned_fireplace_files() -> list[str]:
    return [f"fireplace_{index:02d}.jpg" for index in range(1, 6)]


def main() -> int:
    load_dotenv(ROOT / ".env")
    environment_id = require_env("CYBERWAVE_ENVIRONMENT_ID")
    twin_id = require_env("CYBERWAVE_TWIN_ID")
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    cw = None
    dog = None
    stopped = False
    rows = load_rows()
    known = {row["file"] for row in rows}
    failures: list[str] = []
    try:
        cw, dog = open_twin_session(
            environment_id,
            twin_id,
            mode=SIMULATION_MODE,
            duration=SIM_DURATION_S,
        )
        wait_for_first_pose(dog)
        watch = PoseWatch(dog)
        watch.start()
        start = wait_until_stable(watch)
        x, y = xy_of(start)
        print(f"start pose x={x:.3f} y={y:.3f}", flush=True)
        nav = Navigator(dog, watch)

        print("route: passage_a -> passage_b -> fireplace", flush=True)
        nav.go_to(2.2, -1.1)
        nav.go_to(3.8, -1.1)
        nav.go_to(4.8, 0.4)
        nav.look_at(FIRE_LOOK)
        for index, name in enumerate(planned_fireplace_files()):
            if name in existing_files():
                print(f"skip existing {name}", flush=True)
                continue
            if index:
                dog.turn_left(YAW_RATE, duration=math.radians(12) / YAW_RATE)
                time.sleep(SETTLE_S)
            capture_frame(dog, RUN_DIR / name)
            pose = nav.pose()
            row = {
                "file": name,
                "group": "fireplace",
                "pose": pose,
                "label": "blue present, white ribbon, fireplace",
            }
            if name not in known:
                rows.append(row)
                known.add(name)
            save_meta(rows)

        for capture in CAPTURES[1:]:
            name = str(capture["file"])
            if name in existing_files():
                print(f"skip existing {name}", flush=True)
                continue
            for via in capture.get("via", []):
                nav.go_to(via[0], via[1])
            xy = capture["xy"]
            look = capture["look"]
            nav.go_to(xy[0], xy[1])
            pose = nav.look_at(look)
            px, py = xy_of(pose)
            yaw = yaw_from_quaternion(pose["rotation"])
            seen = visible_presents(px, py, yaw)
            print(f"{name} pose=({px:.2f},{py:.2f}) yaw={yaw:.2f} seen={seen}", flush=True)
            if capture["group"] == "empty" and seen:
                raise RuntimeError(f"{name} still sees presents: {seen}")
            capture_frame(dog, RUN_DIR / name)
            row = {
                "file": name,
                "group": capture["group"],
                "pose": pose,
                "label": capture["label"],
                "seen_presents": seen,
            }
            if name not in known:
                rows.append(row)
                known.add(name)
            save_meta(rows)
    except TimeoutError as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
        print(f"collect error: {type(exc).__name__}: {exc}", flush=True)
        if dog is not None:
            try:
                dog.locomotion.stop()
            except Exception as stop_exc:
                print(f"locomotion stop failed: {type(stop_exc).__name__}: {stop_exc}")
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
        print(f"collect error: {type(exc).__name__}: {exc}", flush=True)
        if dog is not None:
            try:
                dog.locomotion.stop()
            except Exception as stop_exc:
                print(f"locomotion stop failed: {type(stop_exc).__name__}: {stop_exc}")
    finally:
        if cw is not None:
            try:
                stopped = stop_simulation(cw, environment_id)
            except Exception as stop_exc:
                failures.append(f"simulation stop failed: {type(stop_exc).__name__}: {stop_exc}")
                print(f"simulation stop failed: {type(stop_exc).__name__}: {stop_exc}")
            cw.disconnect()
        else:
            stopped = True

    rows = load_rows() or rows
    if rows:
        sheet = make_contact_sheet(rows)
        print(f"contact sheet: {sheet}", flush=True)
    frame_count = len([path for path in RUN_DIR.glob("*.jpg") if path.name != "contact_sheet.jpg"])
    print(f"frames collected: {frame_count}", flush=True)
    if not stopped:
        failures.append("simulation was still active after stop")
    if failures:
        print("COLLECT FAILED")
        for item in failures:
            print(f"- {item}")
        return 1
    print("COLLECT PASSED")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    sys.exit(main())
