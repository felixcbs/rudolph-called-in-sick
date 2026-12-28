"""M0 smoke test: connect to the existing Go2, capture frames, turn, and move.

The first arguments of move_forward and turn_left are speed (m/s) and yaw rate
(rad/s). This script never prints secrets.
"""

from __future__ import annotations

import hashlib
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
from finder.pose_watch import PoseWatch, wait_for_first_pose, wait_until_stable

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs" / "smoke"
SIM_DURATION_S = 600
FRAME_TIMEOUT_S = 60.0
SETTLE_S = 3.0
FORWARD_SPEED_MPS = 0.3
FORWARD_DISTANCE_M = 0.5
TURN_YAW_RATE_RAD_S = 0.5
TURN_ANGLE_RAD = math.pi / 4
MIN_MOVE_M = 0.05
SENSOR_ID = "front_camera"


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Missing environment variable: {name}")
    return value


def sensor_ids(dog: Any) -> list[str]:
    ids: list[str] = []
    camera = getattr(dog, "camera", None)
    if camera is not None and hasattr(camera, "keys"):
        ids.extend(str(item) for item in camera.keys())
    capabilities = getattr(dog, "capabilities", None) or {}
    for entry in capabilities.get("sensors", []):
        if not isinstance(entry, dict):
            continue
        sensor_id = entry.get("id") or entry.get("name")
        if sensor_id and str(sensor_id) not in ids:
            ids.append(str(sensor_id))
    return ids


def wait_for_pose(dog: Any) -> dict[str, dict[str, float]]:
    wait_for_first_pose(dog)
    watch = PoseWatch(dog)
    watch.start()
    return wait_until_stable(watch)


def capture_frame(dog: Any, path: Path, timeout_s: float) -> np.ndarray:
    deadline = time.monotonic() + timeout_s
    attempts = 0
    while time.monotonic() < deadline:
        attempts += 1
        frame = dog.get_frame("numpy", sensor_id=SENSOR_ID)
        if frame is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), frame):
                raise RuntimeError(f"Failed to write {path}")
            print(
                f"saved {path.name}: shape={tuple(frame.shape)} dtype={frame.dtype} "
                f"attempts={attempts}"
            )
            return frame
        time.sleep(1.0)
    raise TimeoutError(
        f"No frame from {SENSOR_ID} after {timeout_s:.0f}s ({attempts} attempts)"
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def yaw_from_quaternion(rotation: dict[str, float]) -> float:
    x = float(rotation["x"])
    y = float(rotation["y"])
    z = float(rotation["z"])
    w = float(rotation["w"])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def xy_distance(before: dict[str, dict[str, float]], after: dict[str, dict[str, float]]) -> float:
    dx = float(after["position"]["x"]) - float(before["position"]["x"])
    dy = float(after["position"]["y"]) - float(before["position"]["y"])
    return math.hypot(dx, dy)


def print_pose(label: str, pose: dict[str, dict[str, float]] | None) -> None:
    print(f"{label}: {pose}")
    if pose is None:
        return
    rotation = pose.get("rotation") or {}
    print(f"{label} rotation keys: {sorted(rotation.keys())}")
    if {"x", "y", "z", "w"} <= set(rotation):
        yaw = yaw_from_quaternion(rotation)
        print(f"{label} yaw_rad: {yaw:.4f}")


def stop_simulation(cw: Cyberwave, environment_id: str) -> bool:
    sim = cw.environments.simulations.get_active(environment_id)
    if sim is not None:
        print(f"stopping simulation {sim.simulation_id} status={sim.status}")
        sim.stop()
    remaining = cw.environments.simulations.get_active(environment_id)
    stopped = remaining is None
    print(f"simulation stopped: {stopped}")
    if remaining is not None:
        print(f"remaining simulation {remaining.simulation_id} status={remaining.status}")
    return stopped


def main() -> int:
    load_dotenv(ROOT / ".env")
    if not os.environ.get("CYBERWAVE_API_KEY", "").strip():
        raise SystemExit("Missing environment variable: CYBERWAVE_API_KEY")
    environment_id = require_env("CYBERWAVE_ENVIRONMENT_ID")
    twin_id = require_env("CYBERWAVE_TWIN_ID")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    cw = None
    dog = None
    failures: list[str] = []
    stopped = False
    try:
        cw, dog = open_twin_session(
            environment_id,
            twin_id,
            mode=SIMULATION_MODE,
            duration=SIM_DURATION_S,
        )
        print(f"twin class: {type(dog).__name__}", flush=True)
        print(f"twin uuid: {dog.uuid}", flush=True)
        print(f"twin name: {dog.name}", flush=True)
        print(f"sensor ids: {sensor_ids(dog)}", flush=True)
        pose_ready = wait_for_pose(dog)
        print_pose("pose after attach", pose_ready)

        frame_1_path = RUN_DIR / "frame_01.jpg"
        frame_2_path = RUN_DIR / "frame_02.jpg"
        frame_1 = capture_frame(dog, frame_1_path, FRAME_TIMEOUT_S)

        turn_duration_s = TURN_ANGLE_RAD / TURN_YAW_RATE_RAD_S
        print(
            f"turn_left yaw_rate={TURN_YAW_RATE_RAD_S} rad/s "
            f"duration={turn_duration_s:.3f}s target={math.degrees(TURN_ANGLE_RAD):.1f} deg"
        )
        dog.turn_left(TURN_YAW_RATE_RAD_S, duration=turn_duration_s)
        time.sleep(SETTLE_S)
        pose_after_turn = dog.get_pose()
        print_pose("pose after turn", pose_after_turn)

        frame_2 = capture_frame(dog, frame_2_path, FRAME_TIMEOUT_S)

        hash_1 = file_sha256(frame_1_path)
        hash_2 = file_sha256(frame_2_path)
        frames_differ = hash_1 != hash_2 and not np.array_equal(frame_1, frame_2)
        print(f"frame hashes differ: {hash_1 != hash_2}")
        print(f"frame arrays differ: {not np.array_equal(frame_1, frame_2)}")
        if not frames_differ:
            failures.append("saved frames are not different")

        pose_before = dog.get_pose()
        print_pose("pose before move", pose_before)
        move_duration_s = FORWARD_DISTANCE_M / FORWARD_SPEED_MPS
        print(
            f"move_forward speed={FORWARD_SPEED_MPS} m/s "
            f"duration={move_duration_s:.3f}s target={FORWARD_DISTANCE_M} m"
        )
        dog.move_forward(FORWARD_SPEED_MPS, duration=move_duration_s)
        time.sleep(SETTLE_S)
        pose_after = dog.get_pose()
        print_pose("pose after move", pose_after)
        dog.locomotion.stop()

        if pose_before is None or pose_after is None:
            failures.append("pose missing before or after the forward move")
        else:
            moved_m = xy_distance(pose_before, pose_after)
            print(f"xy displacement after move: {moved_m:.3f} m")
            if moved_m < MIN_MOVE_M:
                failures.append(
                    f"pose change {moved_m:.3f} m is below {MIN_MOVE_M:.2f} m"
                )
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
        print(f"smoke test error: {type(exc).__name__}: {exc}")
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
                failures.append(
                    f"simulation stop failed: {type(stop_exc).__name__}: {stop_exc}"
                )
                print(f"simulation stop failed: {type(stop_exc).__name__}: {stop_exc}")
            cw.disconnect()
        else:
            stopped = True

    if not stopped:
        failures.append("simulation was still active after stop")

    if failures:
        print("SMOKE TEST FAILED")
        for item in failures:
            print(f"- {item}")
        return 1

    print("SMOKE TEST PASSED")
    print(f"frames: {RUN_DIR / 'frame_01.jpg'} {RUN_DIR / 'frame_02.jpg'}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    sys.exit(main())
