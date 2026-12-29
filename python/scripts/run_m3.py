"""M3 navigation runs. Stops the simulation in finally."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
from cyberwave import Cyberwave
from dotenv import load_dotenv

from finder.control_log import ControlLog
from finder.cyberwave_session import SIMULATION_MODE, open_twin_session
from finder.navigation import Navigator, xy_of, yaw_from_quaternion
from finder.pose_watch import PoseWatch, wait_for_first_pose, wait_until_stable

ROOT = Path(__file__).resolve().parents[1]
SIM_DURATION_S = 900
CALIBRATION_LIMIT_S = 180.0
SENSOR_ID = "front_camera"
STEER_PATH = ROOT / "runs" / "m3" / "steer.json"
TREE = (-0.67, -0.23)
SOFA = (1.43, -0.03)
FIRE = (4.8, 0.4)
LOOKS = {
    "tree": (-1.5, 1.1),
    "sofa": (1.6, 1.2),
    "fireplace": (5.9, -0.2),
}
VALIDATION = [
    ("tree_v1", (-1.2, -0.8), LOOKS["tree"]),
    ("tree_v2", (-0.2, 0.2), LOOKS["tree"]),
    ("tree_v3", (-1.6, -0.4), LOOKS["tree"]),
    ("sofa_v1", (0.7, 0.3), LOOKS["sofa"]),
    ("sofa_v2", (2.1, 0.2), LOOKS["sofa"]),
    ("sofa_v3", (1.1, -0.7), LOOKS["sofa"]),
    ("fireplace_v1", (4.5, -0.4), LOOKS["fireplace"]),
    ("fireplace_v2", (5.2, -0.6), LOOKS["fireplace"]),
    ("fireplace_v3", (4.4, 0.8), LOOKS["fireplace"]),
]
EMPTY = [
    ("empty_tree_alone", (-2.2, 0.6), (-2.2, 1.7)),
]
ROUTE = [
    ("tree", TREE, LOOKS["tree"]),
    ("sofa", SOFA, LOOKS["sofa"]),
    ("passage_a", (2.2, -1.1), None),
    ("passage_b", (3.8, -1.1), None),
    ("fireplace", FIRE, LOOKS["fireplace"]),
]


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Missing environment variable: {name}")
    return value


def stop_simulation(cw: Cyberwave, environment_id: str) -> bool:
    sim = cw.environments.simulations.get_active(environment_id)
    if sim is not None:
        print(f"stopping simulation {sim.simulation_id} status={sim.status}", flush=True)
        sim.stop()
    remaining = cw.environments.simulations.get_active(environment_id)
    stopped = remaining is None
    print(f"simulation stopped: {stopped}", flush=True)
    return stopped


def capture(dog: Any, path: Path) -> None:
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        frame = dog.get_frame("numpy", sensor_id=SENSOR_ID)
        if frame is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), frame):
                raise RuntimeError(f"Failed to write {path}")
            print(f"saved {path.name}", flush=True)
            return
        time.sleep(0.5)
    raise TimeoutError(f"No frame for {path.name}")


def load_steer() -> bool:
    if not STEER_PATH.exists():
        return False
    return bool(json.loads(STEER_PATH.read_text()).get("steer_while_walking"))


def leg_report(
    name: str,
    start: tuple[float, float],
    goal: tuple[float, float],
    reached: dict[str, dict[str, float]],
    duration_s: float,
) -> dict[str, Any]:
    planned = math.hypot(goal[0] - start[0], goal[1] - start[1])
    rx, ry = xy_of(reached)
    error = math.hypot(goal[0] - rx, goal[1] - ry)
    speed = planned / duration_s if duration_s > 0 else 0.0
    row = {
        "leg": name,
        "planned_m": planned,
        "duration_s": duration_s,
        "avg_speed_mps": speed,
        "final_error_m": error,
    }
    print(
        f"leg {name}: planned={planned:.2f}m duration={duration_s:.1f}s "
        f"speed={speed:.2f}m/s error={error:.2f}m",
        flush=True,
    )
    return row


def measure_pose(watch: PoseWatch, duration_s: float) -> dict[str, float]:
    start_count = watch.update_count
    delays: list[float] = []
    deadline = time.monotonic() + duration_s
    last_recv = watch.receive_time_s
    while time.monotonic() < deadline:
        if watch.receive_time_s != last_recv:
            last_recv = watch.receive_time_s
            if watch.message_time_s is not None and watch.receive_time_s is not None:
                delays.append(watch.receive_time_s - watch.message_time_s)
        time.sleep(0.05)
    updates = watch.update_count - start_count
    rate = updates / duration_s if duration_s else 0.0
    delay = sorted(delays)[len(delays) // 2] if delays else float("nan")
    print(
        f"pose rate={rate:.2f} Hz updates={updates} median_delay_s={delay:.3f}",
        flush=True,
    )
    return {"rate_hz": rate, "updates": updates, "median_delay_s": delay}


def run_calibration(dog: Any, watch: PoseWatch, nav: Navigator) -> dict[str, Any]:
    deadline = time.monotonic() + CALIBRATION_LIMIT_S
    result: dict[str, Any] = {}
    result["pose_standing"] = measure_pose(watch, 3.0)
    nav.leg_name = "pose_walk"
    start = xy_of(nav.pose())
    start_count = watch.update_count
    delays: list[float] = []
    walk_until = time.monotonic() + 3.0
    last_recv = watch.receive_time_s
    while time.monotonic() < walk_until:
        dog.locomotion.move(command="move_forward", linear_x=0.3, angular_z=0.0)
        if watch.receive_time_s != last_recv:
            last_recv = watch.receive_time_s
            if watch.message_time_s is not None and watch.receive_time_s is not None:
                delays.append(watch.receive_time_s - watch.message_time_s)
        time.sleep(0.1)
    dog.locomotion.stop()
    time.sleep(1.0)
    after_walk = xy_of(nav.pose())
    updates = watch.update_count - start_count
    delay = sorted(delays)[len(delays) // 2] if delays else float("nan")
    result["pose_walking"] = {
        "rate_hz": updates / 3.0,
        "updates": updates,
        "median_delay_s": delay,
    }
    print(
        f"pose walking rate={updates / 3.0:.2f} Hz updates={updates} "
        f"median_delay_s={delay:.3f}",
        flush=True,
    )

    nav.leg_name = "stop_distance"
    pose_before = xy_of(nav.pose())
    move_until = time.monotonic() + 2.0
    while time.monotonic() < move_until:
        dog.locomotion.move(command="move_forward", linear_x=0.3, angular_z=0.0)
        time.sleep(0.1)
    stop_pose = xy_of(nav.pose())
    dog.locomotion.stop()
    time.sleep(1.5)
    rest_pose = xy_of(nav.pose())
    stop_distance = math.hypot(rest_pose[0] - stop_pose[0], rest_pose[1] - stop_pose[1])
    result["stop_distance_m"] = stop_distance
    print(f"stopping distance at 0.3 m/s: {stop_distance:.3f} m", flush=True)

    nav.leg_name = "steer_test"
    yaw0 = yaw_from_quaternion(nav.pose()["rotation"])
    steer_until = time.monotonic() + 3.0
    while time.monotonic() < steer_until:
        dog.locomotion.move(command="move_forward", linear_x=0.3, angular_z=0.4)
        time.sleep(0.1)
    dog.locomotion.stop()
    time.sleep(0.5)
    yaw1 = yaw_from_quaternion(nav.pose()["rotation"])
    yaw_change = math.degrees(math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0)))
    steer_works = yaw_change > 8.0
    result["steer_yaw_change_deg"] = yaw_change
    result["steer_while_walking"] = steer_works
    print(f"steer test yaw change={yaw_change:.1f} deg works={steer_works}", flush=True)

    nav.steer_while_walking = steer_works
    nav.leg_name = "turn_90"
    t0 = time.monotonic()
    yaw_before = yaw_from_quaternion(nav.pose()["rotation"])
    nav.turn_to(yaw_before + math.pi / 2, timeout_s=15.0)
    yaw_after = yaw_from_quaternion(nav.pose()["rotation"])
    turn_delta = yaw_after - yaw_before - math.pi / 2
    turn_err = abs(math.degrees(math.atan2(math.sin(turn_delta), math.cos(turn_delta))))
    result["turn_90"] = {
        "duration_s": time.monotonic() - t0,
        "final_error_deg": turn_err,
    }
    print(
        f"turn_90 duration={result['turn_90']['duration_s']:.1f}s "
        f"error={turn_err:.1f}deg",
        flush=True,
    )
    result["variant"] = 4 if steer_works else 5
    result["walk_start"] = start
    result["walk_end"] = after_walk
    result["stop_from"] = pose_before
    if time.monotonic() > deadline:
        raise TimeoutError("calibration exceeded 3 minutes after the first pose")
    STEER_PATH.parent.mkdir(parents=True, exist_ok=True)
    STEER_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(f"chose variant {result['variant']}", flush=True)
    return result


def run_route(
    dog: Any,
    nav: Navigator,
    run_dir: Path,
    rounds: int,
    collect_frames: bool,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for round_index in range(1, rounds + 1):
        round_started = time.monotonic()
        for name, goal, look in ROUTE:
            nav.leg_name = f"r{round_index}_{name}"
            before = xy_of(nav.pose())
            t0 = time.monotonic()
            reached = nav.go_to(goal[0], goal[1])
            if look is not None:
                reached = nav.look_at(look)
            reports.append(
                leg_report(
                    f"r{round_index}_{name}",
                    before,
                    goal,
                    reached,
                    time.monotonic() - t0,
                )
            )
        round_s = time.monotonic() - round_started
        print(f"round {round_index} duration={round_s:.1f}s", flush=True)
        reports.append({"leg": f"round_{round_index}", "duration_s": round_s})
        if collect_frames and round_index == 1:
            for name, xy, look in VALIDATION:
                nav.leg_name = name
                nav.go_to(xy[0], xy[1])
                nav.look_at(look)
                capture(dog, run_dir / f"{name}.jpg")
            nav.go_to(*EMPTY[0][1])
            nav.look_at(EMPTY[0][2])
            capture(dog, run_dir / f"{EMPTY[0][0]}.jpg")
    return reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("calibrate", "route", "rounds"), required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv(ROOT / ".env")
    environment_id = require_env("CYBERWAVE_ENVIRONMENT_ID")
    twin_id = require_env("CYBERWAVE_TWIN_ID")
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / "runs" / "m3" / run_id
    log = ControlLog(run_dir)
    cw = None
    dog = None
    stopped = False
    failures: list[str] = []
    reports: list[dict[str, Any]] = []
    calibration: dict[str, Any] | None = None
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
        wait_until_stable(watch)
        nav = Navigator(dog, watch, log, steer_while_walking=load_steer())
        start = xy_of(nav.pose())
        print(f"start pose x={start[0]:.3f} y={start[1]:.3f}", flush=True)
        if args.mode == "calibrate":
            calibration = run_calibration(dog, watch, nav)
        elif args.mode == "route":
            reports = run_route(dog, nav, run_dir, rounds=1, collect_frames=False)
        else:
            reports = run_route(dog, nav, run_dir, rounds=3, collect_frames=True)
    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")
        print(f"m3 error: {type(exc).__name__}: {exc}", flush=True)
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

    waypoints = [TREE, SOFA, (2.2, -1.1), (3.8, -1.1), FIRE]
    plot = log.plot(waypoints)
    report = {"mode": args.mode, "legs": reports, "calibration": calibration, "failures": failures}
    (run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"plot: {plot}", flush=True)
    print(f"run_dir: {run_dir}", flush=True)
    if not stopped:
        failures.append("simulation was still active after stop")
    if failures:
        print("M3 FAILED")
        for item in failures:
            print(f"- {item}")
        return 1
    print("M3 PASSED")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    sys.exit(main())
