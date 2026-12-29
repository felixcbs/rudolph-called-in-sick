"""Step 1 gate for north-pole-plant. Evaluation only. Never prints secrets."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from cyberwave import Cyberwave
from cyberwave.exceptions import CyberwaveInsufficientCreditsError
from dotenv import load_dotenv

from finder.camera import capture_fresh_frame, fetch_frame
from finder.control_log import ControlLog
from finder.cyberwave_session import SIMULATION_MODE, open_twin_session
from finder.navigation import (
    CAMERA_FOV_DEG,
    Navigator,
    RouteBlocked,
    RouteStalled,
    yaw_from_quaternion,
)
from finder.plant_scene import (
    KNOWN_LANDMARKS,
    OBSTACLE_MARGINS,
    OBSTACLES,
    PHOTO_VIEWPOINTS,
    TRANSIT,
    clearance_m,
)
from finder.plant_vision import PlantVlmVision
from finder.pose_watch import PoseWatch, wait_for_first_pose, wait_until_stable
from finder.profile import NORTH_POLE_PLANT, scene_ids

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from plant_eval_truth import BARRELS, CRATES  # noqa: E402

SIM_DURATION_S = 900
POSE_TIMEOUT_S = 240.0
PHOTOS_PER_VIEW = 3
ROUNDS = 2
LANDMARKS = KNOWN_LANDMARKS


def stop_simulation(cw: Cyberwave, environment_id: str) -> bool:
    sim = cw.environments.simulations.get_active(environment_id)
    if sim is not None:
        print(f"stopping simulation {sim.simulation_id} status={sim.status}")
        sim.stop()
    remaining = cw.environments.simulations.get_active(environment_id)
    stopped = remaining is None
    print(f"simulation stopped: {stopped}")
    return stopped


def wrap_deg(value: float) -> float:
    return (value + 180.0) % 360.0 - 180.0


def pose_xy_yaw(pose: dict[str, dict[str, float]]) -> tuple[float, float, float]:
    return (
        float(pose["position"]["x"]),
        float(pose["position"]["y"]),
        math.degrees(yaw_from_quaternion(pose["rotation"])),
    )


def drive_to(nav: Navigator, x: float, y: float) -> None:
    nav.go_to_direct(x, y)


def visit_route() -> list[tuple[str, float, float, float | None]]:
    """Return (name, x, y, heading or None for transit)."""
    return [
        ("centre", *TRANSIT["centre"], None),
        ("staging", *PHOTO_VIEWPOINTS["staging"]),
        ("centre", *TRANSIT["centre"], None),
        ("west", *TRANSIT["west"], None),
        ("rework_approach", -3.45, 1.90, None),
        ("rework", *PHOTO_VIEWPOINTS["rework"]),
        ("rework_approach", -3.45, 1.90, None),
        ("west", *TRANSIT["west"], None),
        ("blocked_stock", *PHOTO_VIEWPOINTS["blocked_stock"]),
        ("west", *TRANSIT["west"], None),
        ("centre", *TRANSIT["centre"], None),
        ("east", *TRANSIT["east"], None),
        ("goods_approach", 3.45, 2.50, None),
        ("goods_receipt_crate", *PHOTO_VIEWPOINTS["goods_receipt_crate"]),
        ("goods_receipt_barrel", *PHOTO_VIEWPOINTS["goods_receipt_barrel"]),
        ("goods_approach", 3.45, 2.50, None),
        ("east", *TRANSIT["east"], None),
        ("packing_barrels", *PHOTO_VIEWPOINTS["packing_barrels"]),
        ("packing_table", *PHOTO_VIEWPOINTS["packing_table"]),
        ("east", *TRANSIT["east"], None),
        ("centre", *TRANSIT["centre"], None),
    ]


def expected_for(viewpoint: str) -> list[str]:
    if viewpoint == "staging":
        return ["no crate"]
    if viewpoint == "rework":
        return ["blue crate gold ribbon", "red crate"]
    if viewpoint == "goods_receipt_crate":
        return ["blue crate white ribbon"]
    if viewpoint == "goods_receipt_barrel":
        return ["fallen barrel lying"]
    if viewpoint == "packing_barrels":
        return ["two standing barrels"]
    if viewpoint == "packing_table":
        return ["packing table"]
    if viewpoint == "blocked_stock":
        return ["no crate"]
    return []


def detected_summary(objects: list[Any]) -> str:
    parts = []
    for obj in objects:
        if obj.type == "crate":
            parts.append(f"crate {obj.box_color}/{obj.ribbon}")
        elif obj.type == "barrel":
            parts.append(f"barrel {obj.barrel_state}")
        else:
            parts.append(obj.type)
    return ", ".join(parts) if parts else "none"


def landmark_in_view(expected_bearing_deg: float) -> bool:
    """A known landmark is in view when its bearing sits inside the camera FOV."""
    return abs(wrap_deg(expected_bearing_deg)) <= (CAMERA_FOV_DEG / 2.0)


def make_contact_sheet(rows: list[dict[str, Any]], path: Path) -> None:
    thumbs = []
    for row in rows:
        image = cv2.imread(str(row["path"]))
        if image is None:
            continue
        thumb = cv2.resize(image, (320, 180))
        label = f"{row['round']}:{row['viewpoint']} {row['detected']}"
        cv2.putText(
            thumb,
            label[:48],
            (6, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        thumbs.append(thumb)
    if not thumbs:
        return
    cols = 3
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    grid = []
    for index in range(0, len(thumbs), cols):
        grid.append(np.hstack(thumbs[index : index + cols]))
    cv2.imwrite(str(path), np.vstack(grid))


def score_round(photos: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    by_view: dict[str, list[dict[str, Any]]] = {}
    for photo in photos:
        by_view.setdefault(photo["viewpoint"], []).append(photo)
        for obj in photo["objects"]:
            if obj["type"] == "crate" and photo["viewpoint"] in {
                "staging",
                "blocked_stock",
                "packing_barrels",
                "packing_table",
            }:
                errors.append(f"{photo['id']}: crate reported in {photo['viewpoint']}")
            if obj["type"] == "crate" and obj["box_color"] in {"brown", "grey", "gray"}:
                errors.append(f"{photo['id']}: crate reported for furniture")
    rework = by_view.get("rework", [])
    red_hits = 0
    for photo in rework:
        crates = [obj for obj in photo["objects"] if obj["type"] == "crate"]
        blue_gold = [
            obj
            for obj in crates
            if obj["box_color"] == "blue" and obj["ribbon"] == "gold"
        ]
        if crates and not blue_gold:
            errors.append(f"{photo['id']}: blue/gold crate ribbon not correct")
        if any(obj["box_color"] == "red" for obj in crates):
            red_hits += 1
        if any(obj["box_color"] == "blue" and obj["ribbon"] == "white" for obj in crates):
            errors.append(f"{photo['id']}: white and gold ribbons confused")
    if rework and red_hits < 2:
        errors.append(f"rework: red crate in {red_hits} of {len(rework)} photos")
    goods = by_view.get("goods_receipt_crate", [])
    for photo in goods:
        crates = [obj for obj in photo["objects"] if obj["type"] == "crate"]
        if not any(obj["box_color"] == "blue" and obj["ribbon"] == "white" for obj in crates):
            errors.append(f"{photo['id']}: blue/white crate ribbon not correct")
        if any(obj["box_color"] == "blue" and obj["ribbon"] == "gold" for obj in crates):
            errors.append(f"{photo['id']}: white and gold ribbons confused")
    barrel_photos = by_view.get("goods_receipt_barrel", [])
    if barrel_photos and not any(
        obj["type"] == "barrel" and obj["barrel_state"] == "lying"
        for photo in barrel_photos
        for obj in photo["objects"]
    ):
        errors.append("fallen barrel not recognised as lying")
    packing = by_view.get("packing_barrels", [])
    standing = [
        obj
        for photo in packing
        for obj in photo["objects"]
        if obj["type"] == "barrel" and obj["barrel_state"] == "standing"
    ]
    if packing and len(standing) < 2:
        errors.append("standing barrels not recognised")
    return errors


async def describe_photos(vision: PlantVlmVision, photos: list[dict[str, Any]]) -> None:
    for photo in photos:
        image = cv2.imread(str(photo["path"]))
        result, latency, raw = await vision.describe_plant_with_latency(image)
        photo["latency_s"] = latency
        photo["raw"] = raw
        photo["objects"] = [obj.model_dump() for obj in result.objects]
        photo["detected"] = detected_summary(result.objects)
        print(
            f"vision {photo['id']} {latency:.2f}s {photo['detected']}",
            flush=True,
        )


def main() -> int:
    load_dotenv(ROOT / ".env")
    os.environ["FINDER_PROFILE"] = NORTH_POLE_PLANT
    if not os.environ.get("CYBERWAVE_API_KEY", "").strip():
        raise SystemExit("Missing environment variable: CYBERWAVE_API_KEY")
    environment_id, twin_id = scene_ids(NORTH_POLE_PLANT)
    run_dir = ROOT / "runs" / "plant_step1" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run_dir {run_dir}", flush=True)

    cw = None
    dog = None
    failures: list[str] = []
    stopped = False
    photos: list[dict[str, Any]] = []
    viewpoint_errors: list[dict[str, Any]] = []
    delay_report: dict[str, Any] = {}
    resolution = None
    try:
        cw, dog = open_twin_session(
            environment_id,
            twin_id,
            mode=SIMULATION_MODE,
            duration=SIM_DURATION_S,
        )
        wait_for_first_pose(dog, timeout_s=POSE_TIMEOUT_S)
        watch = PoseWatch(dog)
        watch.start()
        wait_until_stable(watch)
        log = ControlLog(run_dir)
        nav = Navigator(
            dog,
            watch,
            log,
            obstacles=OBSTACLES,
            margin=0.25,
            margins=OBSTACLE_MARGINS,
        )

        immediate, immediate_gen = fetch_frame(dog)
        delay_started = time.monotonic()
        fresh, fresh_info = capture_fresh_frame(dog, watch)
        delay_report = {
            "immediate_generation": immediate_gen,
            "fresh_generation": fresh_info.get("generation"),
            "wait_s": time.monotonic() - delay_started,
            "views_changed": not np.array_equal(immediate, fresh),
            "immediate_shape": list(immediate.shape),
            "fresh_shape": list(fresh.shape),
        }
        resolution = list(fresh.shape)
        print(f"resolution {fresh.shape[1]}x{fresh.shape[0]}", flush=True)
        print(f"camera delay measure {json.dumps(delay_report)}", flush=True)

        for round_id in range(1, ROUNDS + 1):
            print(f"round {round_id}", flush=True)
            for name, x, y, heading in visit_route():
                nav.leg_name = f"r{round_id}_{name}"
                try:
                    drive_to(nav, x, y)
                except (RouteBlocked, RouteStalled) as exc:
                    failures.append(f"round {round_id} {name}: {exc}")
                    raise
                pose = nav.pose()
                px, py, yaw = pose_xy_yaw(pose)
                if clearance_m(px, py) < 0.20:
                    failures.append(
                        f"round {round_id} {name}: collision clearance {clearance_m(px, py):.2f}"
                    )
                if heading is None:
                    continue
                nav.turn_to(math.radians(heading), timeout_s=20.0)
                pose = nav.pose()
                px, py, yaw = pose_xy_yaw(pose)
                pos_err = math.hypot(px - x, py - y)
                head_err = abs(wrap_deg(yaw - heading))
                viewpoint_errors.append(
                    {
                        "round": round_id,
                        "viewpoint": name,
                        "x": px,
                        "y": py,
                        "yaw_deg": yaw,
                        "position_error_m": pos_err,
                        "heading_error_deg": head_err,
                    }
                )
                print(
                    f"viewpoint {name} pos_err={pos_err:.3f}m head_err={head_err:.1f}deg",
                    flush=True,
                )
                for shot in range(1, PHOTOS_PER_VIEW + 1):
                    frame, info = capture_fresh_frame(dog, watch)
                    photo_pose = nav.pose()
                    qx, qy, qyaw = pose_xy_yaw(photo_pose)
                    landmark_name, landmark_xy = LANDMARKS[name]
                    expected_bearing = wrap_deg(
                        math.degrees(math.atan2(landmark_xy[1] - qy, landmark_xy[0] - qx))
                        - qyaw
                    )
                    visible_bearing = (
                        expected_bearing if landmark_in_view(expected_bearing) else None
                    )
                    photo_id = f"r{round_id}_{name}_{shot}"
                    path = run_dir / f"{photo_id}.jpg"
                    cv2.imwrite(str(path), frame)
                    photos.append(
                        {
                            "id": photo_id,
                            "round": round_id,
                            "viewpoint": name,
                            "path": str(path),
                            "x": qx,
                            "y": qy,
                            "yaw_deg": qyaw,
                            "generation": info.get("generation"),
                            "landmark": landmark_name,
                            "expected_bearing_deg": expected_bearing,
                            "visible_bearing_deg": visible_bearing,
                            "expected": expected_for(name),
                        }
                    )
                    if visible_bearing is None:
                        failures.append(f"{photo_id}: landmark {landmark_name} not visible")
                    elif not landmark_in_view(expected_bearing):
                        failures.append(
                            f"{photo_id}: known landmark {landmark_name} "
                            f"bearing {expected_bearing:.1f} is outside the camera FOV"
                        )

        log.plot([(x, y) for _n, x, y, _h in visit_route()], path=run_dir / "path.png")
        vision = PlantVlmVision()
        asyncio.run(describe_photos(vision, photos))
        for round_id in range(1, ROUNDS + 1):
            round_photos = [photo for photo in photos if photo["round"] == round_id]
            failures.extend(score_round(round_photos))
        make_contact_sheet(photos, run_dir / "contact_sheet.jpg")
        (run_dir / "gate.json").write_text(
            json.dumps(
                {
                    "resolution": resolution,
                    "delay": delay_report,
                    "viewpoints": viewpoint_errors,
                    "photos": [
                        {key: value for key, value in photo.items() if key != "path"}
                        | {"file": Path(photo["path"]).name}
                        for photo in photos
                    ],
                    "failures": failures,
                    "crates_eval": CRATES,
                    "barrels_eval": BARRELS,
                },
                indent=2,
            )
        )
        print(f"contact sheet {run_dir / 'contact_sheet.jpg'}", flush=True)
        print(f"path {run_dir / 'path.png'}", flush=True)
    except CyberwaveInsufficientCreditsError as exc:
        print(f"simulation did not start: {exc}", flush=True)
        return 2
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
        print(f"gate error: {type(exc).__name__}: {exc}", flush=True)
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
            cw.disconnect()
        else:
            stopped = True

    if not stopped:
        failures.append("simulation was still active after stop")
    if failures:
        print("GATE FAILED")
        for item in failures:
            print(f"- {item}")
        return 1
    print("GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tests"))
    sys.stdout.reconfigure(line_buffering=True)
    sys.exit(main())
