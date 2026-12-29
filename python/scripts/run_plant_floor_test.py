"""Step 0 floor test for north-pole-plant. Never prints secrets."""

from __future__ import annotations

import csv
import math
import os
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from cyberwave import Cyberwave
from cyberwave.exceptions import CyberwaveInsufficientCreditsError
from dotenv import load_dotenv

from finder.camera import capture_fresh_frame
from finder.control_log import ControlLog
from finder.cyberwave_session import SIMULATION_MODE, open_twin_session
from finder.navigation import Navigator, yaw_from_quaternion
from finder.plant_scene import FLOOR_TEST_GOAL, OBSTACLES, START_XY
from finder.pose_watch import PoseWatch, wait_for_first_pose, wait_until_stable
from finder.profile import NORTH_POLE_PLANT, scene_ids

ROOT = Path(__file__).resolve().parents[1]
SIM_DURATION_S = 600
POSE_TIMEOUT_S = 240.0
SETTLE_LOG_S = 10.0
Z_MIN = 0.25
Z_MAX = 0.40
UPRIGHT_RAD = math.radians(25)
LEFT_TURN_RAD = math.pi / 2
TURN_TOL_RAD = math.radians(15)


def rpy_from_quaternion(rotation: dict[str, float]) -> tuple[float, float, float]:
    x = float(rotation["x"])
    y = float(rotation["y"])
    z = float(rotation["z"])
    w = float(rotation["w"])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = yaw_from_quaternion(rotation)
    return roll, pitch, yaw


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


def capture_frame(dog: Any, watch: Any, path: Path) -> np.ndarray:
    frame, _info = capture_fresh_frame(dog, watch)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f"Failed to write {path}")
    return frame


class PoseLogger:
    def __init__(self, watch: PoseWatch, path: Path) -> None:
        self.watch = watch
        self.path = path
        self.rows: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="") as handle:
            csv.DictWriter(
                handle,
                fieldnames=["t_s", "x", "y", "z", "roll_deg", "pitch_deg", "yaw_deg"],
            ).writeheader()
        self._started = time.monotonic()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            pose = self.watch.current()
            if pose is not None:
                roll, pitch, yaw = rpy_from_quaternion(pose["rotation"])
                row = {
                    "t_s": time.monotonic() - self._started,
                    "x": float(pose["position"]["x"]),
                    "y": float(pose["position"]["y"]),
                    "z": float(pose["position"]["z"]),
                    "roll_deg": math.degrees(roll),
                    "pitch_deg": math.degrees(pitch),
                    "yaw_deg": math.degrees(yaw),
                }
                self.rows.append(row)
                with self.path.open("a", newline="") as handle:
                    csv.DictWriter(handle, fieldnames=list(row)).writerow(
                        {key: f"{value:.4f}" for key, value in row.items()}
                    )
            time.sleep(0.1)


def write_height_curve(rows: list[dict[str, float]], path: Path) -> None:
    width, height = 1000, 360
    image = np.full((height, width, 3), 245, dtype=np.uint8)
    if not rows:
        cv2.imwrite(str(path), image)
        return
    t0 = rows[0]["t_s"]
    t1 = max(rows[-1]["t_s"], t0 + 0.1)
    z_min, z_max = 0.0, 0.55

    def to_px(t_s: float, z: float) -> tuple[int, int]:
        px = int((t_s - t0) / (t1 - t0) * (width - 1))
        py = int((z_max - z) / (z_max - z_min) * (height - 1))
        return px, py

    for z, color in ((Z_MIN, (180, 180, 180)), (Z_MAX, (180, 180, 180))):
        y = to_px(t0, z)[1]
        cv2.line(image, (0, y), (width - 1, y), color, 1)
    points = [to_px(row["t_s"], row["z"]) for row in rows]
    for start, end in zip(points, points[1:], strict=False):
        cv2.line(image, start, end, (200, 80, 0), 2)
    cv2.imwrite(str(path), image)


def upright(row: dict[str, float]) -> bool:
    return abs(row["roll_deg"]) <= math.degrees(UPRIGHT_RAD) and abs(
        row["pitch_deg"]
    ) <= math.degrees(UPRIGHT_RAD)


def main() -> int:
    load_dotenv(ROOT / ".env")
    os.environ["FINDER_PROFILE"] = NORTH_POLE_PLANT
    if not os.environ.get("CYBERWAVE_API_KEY", "").strip():
        raise SystemExit("Missing environment variable: CYBERWAVE_API_KEY")
    environment_id, twin_id = scene_ids(NORTH_POLE_PLANT)

    run_dir = ROOT / "runs" / "plant_step0" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run_dir {run_dir}", flush=True)

    cw = None
    dog = None
    logger: PoseLogger | None = None
    failures: list[str] = []
    stopped = False
    first_pose_s: float | None = None
    try:
        started = time.monotonic()
        cw, dog = open_twin_session(
            environment_id,
            twin_id,
            mode=SIMULATION_MODE,
            duration=SIM_DURATION_S,
        )
        print(f"twin name: {dog.name}", flush=True)
        wait_for_first_pose(dog, timeout_s=POSE_TIMEOUT_S)
        first_pose_s = time.monotonic() - started
        print(f"first pose after {first_pose_s:.1f}s", flush=True)
        watch = PoseWatch(dog)
        watch.start()
        wait_until_stable(watch)
        logger = PoseLogger(watch, run_dir / "pose.csv")
        logger.start()

        print("logging pose for 10s", flush=True)
        time.sleep(SETTLE_LOG_S)
        settle_rows = list(logger.rows)
        if not settle_rows:
            failures.append("no pose samples during the first 10 seconds")
        else:
            last = settle_rows[-1]
            print(
                f"settle z={last['z']:.3f} roll={last['roll_deg']:.1f} "
                f"pitch={last['pitch_deg']:.1f} yaw={last['yaw_deg']:.1f}",
                flush=True,
            )
            if not all(upright(row) for row in settle_rows[-5:]):
                failures.append("robot is not upright after settling")
            if not (Z_MIN <= last["z"] <= Z_MAX):
                failures.append(
                    f"settled z={last['z']:.3f} is outside {Z_MIN:.2f}..{Z_MAX:.2f}"
                )

        start_photo = run_dir / "start.jpg"
        capture_frame(dog, watch, start_photo)
        start_pose = watch.current()
        if start_pose is None:
            failures.append("pose missing before the start photo")
        else:
            _, _, yaw = rpy_from_quaternion(start_pose["rotation"])
            print(
                f"start photo pose x={start_pose['position']['x']:.3f} "
                f"y={start_pose['position']['y']:.3f} "
                f"z={start_pose['position']['z']:.3f} yaw_deg={math.degrees(yaw):.1f}",
                flush=True,
            )

        log = ControlLog(run_dir)
        nav = Navigator(dog, watch, log, obstacles=OBSTACLES)
        nav.leg_name = "floor_walk"
        walk_start = watch.current()
        nav.go_to_direct(*FLOOR_TEST_GOAL)
        walk_end = watch.current()
        walked = 0.0
        if walk_start is not None and walk_end is not None:
            walked = math.hypot(
                float(walk_end["position"]["x"]) - float(walk_start["position"]["x"]),
                float(walk_end["position"]["y"]) - float(walk_start["position"]["y"]),
            )
        print(f"walked distance {walked:.3f} m", flush=True)

        yaw_before = yaw_from_quaternion(nav.pose()["rotation"])
        target_yaw = yaw_before + LEFT_TURN_RAD
        nav.turn_to(target_yaw, timeout_s=20.0)
        after = nav.pose()
        yaw_after = yaw_from_quaternion(after["rotation"])
        turn_error = abs(
            math.atan2(math.sin(target_yaw - yaw_after), math.cos(target_yaw - yaw_after))
        )
        print(
            f"turn error {math.degrees(turn_error):.1f} deg "
            f"yaw_deg={math.degrees(yaw_after):.1f} "
            f"x={after['position']['x']:.3f} y={after['position']['y']:.3f} "
            f"z={after['position']['z']:.3f}",
            flush=True,
        )
        if turn_error > TURN_TOL_RAD:
            failures.append(f"turn error {math.degrees(turn_error):.1f} deg exceeds 15 deg")

        after_photo = run_dir / "after_turn.jpg"
        capture_frame(dog, watch, after_photo)
        print(
            f"after-turn pose x={after['position']['x']:.3f} "
            f"y={after['position']['y']:.3f} yaw_deg={math.degrees(yaw_after):.1f}",
            flush=True,
        )

        walk_rows = list(logger.rows)
        write_height_curve(walk_rows, run_dir / "height_curve.png")
        if walk_rows:
            zs = [row["z"] for row in walk_rows]
            print(
                f"height min={min(zs):.3f} max={max(zs):.3f} last={zs[-1]:.3f}",
                flush=True,
            )
            if min(zs) < Z_MIN or max(zs) > Z_MAX:
                failures.append(
                    f"height left {Z_MIN:.2f}..{Z_MAX:.2f}: min={min(zs):.3f} max={max(zs):.3f}"
                )
            if not all(upright(row) for row in walk_rows):
                failures.append("robot was not upright during the walk")
        print(f"start xy expected {START_XY}", flush=True)
        print(f"photos {start_photo} {after_photo}", flush=True)
        print(f"height curve {run_dir / 'height_curve.png'}", flush=True)
        print(f"pose log {run_dir / 'pose.csv'}", flush=True)
    except CyberwaveInsufficientCreditsError as exc:
        print(f"simulation did not start: {exc}", flush=True)
        return 2
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
        print(f"floor test error: {type(exc).__name__}: {exc}", flush=True)
        if dog is not None:
            try:
                dog.locomotion.stop()
            except Exception as stop_exc:
                print(f"locomotion stop failed: {type(stop_exc).__name__}: {stop_exc}")
    finally:
        if logger is not None:
            logger.stop()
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

    if first_pose_s is not None:
        print(f"time until first pose: {first_pose_s:.1f}s", flush=True)
    if not stopped:
        failures.append("simulation was still active after stop")
    if failures:
        print("FLOOR TEST FAILED")
        for item in failures:
            print(f"- {item}")
        return 1
    print("FLOOR TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    sys.exit(main())
