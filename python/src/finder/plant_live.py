"""Live plant robot adapter for the search protocol."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from finder.camera import capture_fresh_frame
from finder.control_log import ControlLog
from finder.cyberwave_session import SIMULATION_MODE, open_twin_session
from finder.navigation import (
    PREPARED_SPEED_MPS,
    PREPARED_YAW_RATE,
    Navigator,
    configured_speed_mps,
    configured_yaw_rate,
    yaw_from_quaternion,
)
from finder.plant_path import approach_waypoints, path_to_transit
from finder.plant_scene import (
    OBSTACLE_MARGINS,
    OBSTACLES,
)
from finder.plant_walkways import walkway_path
from finder.hall_walk import PoseRecorder
from finder.plant_scene import refresh_scene
from finder.rerender import JOINT_FROM_PARQUET
from finder.pose_watch import PoseWatch, wait_for_first_pose, wait_until_stable
from finder.profile import NORTH_POLE_PLANT, scene_ids
from finder.scene_admin import load_ids
from finder.sim_status import CachedSimStatus
from finder.vision import encode_jpeg

ROOT = Path(__file__).resolve().parents[2]
WAYPOINT_TIMEOUT_S = 15.0
WAYPOINT_ARRIVE_M = 0.30
PHOTO_ARRIVE_M = 0.50
PHOTO_HEADING_DEG = 8.0
GOTO_READY_S = 60.0
NAV_READY_LIMIT_S = 120.0
NAV_READY_WAIT_S = 5.0
GOTO_LIMIT_S = 90.0
GOTO_MOVE_S = 20.0
GOTO_MOVE_M = 0.30


class GotoFailed(RuntimeError):
    """Goto did not move the robot or did not complete."""


class NavigationNotReady(RuntimeError):
    """Navigation did not become ready within the wait limit."""


class RecordingMissing(RuntimeError):
    """Pose, joint, or event recording did not start."""


RECORDING_WAIT_S = 15.0


class JointRecorder:
    def __init__(self, dog: Any, dest: Path) -> None:
        self.dog = dog
        self.dest = dest
        self.rows: list[dict[str, Any]] = []
        self._lock = __import__("threading").Lock()
        self._stop = __import__("threading").Event()
        self._thread: Any = None

    def start(self) -> None:
        handle = getattr(self.dog, "joints", None)
        on_update = getattr(handle, "on_update", None)
        if callable(on_update):
            on_update(self._on_joints)
        else:
            subscribe = getattr(self.dog, "subscribe_joints", None)
            if callable(subscribe):
                subscribe(self._on_joints)
        self._thread = __import__("threading").Thread(
            target=self._poll, name="joint-log", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._write()

    def _write(self) -> None:
        with self._lock:
            rows = list(self.rows)
        if not rows:
            return
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table(
            {
                "timestamp": [row["timestamp"] for row in rows],
                "observation_state": [row["observation_state"] for row in rows],
            }
        )
        self.dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, self.dest)

    def _store(self, values: list[float]) -> None:
        with self._lock:
            self.rows.append({"timestamp": time.time(), "observation_state": values})
            should_flush = len(self.rows) % 50 == 0
        if should_flush:
            self._write()

    def _on_joints(self, payload: dict[str, Any]) -> None:
        values = _joint_vector(payload)
        if values is None:
            return
        self._store(values)

    def _poll(self) -> None:
        handle = getattr(self.dog, "joints", None)
        getter = getattr(handle, "get", None)
        while not self._stop.is_set():
            # Poll slowly. A tight joints.get() loop starved pose updates.
            if callable(getter) and not self.rows:
                try:
                    view = getter()
                    values = _joint_vector(dict(view) if view is not None else {})
                    if values is not None:
                        self._store(values)
                except Exception:
                    pass
            self._stop.wait(0.2)


def _joint_vector(payload: dict[str, Any]) -> list[float] | None:
    if not isinstance(payload, dict):
        return None
    joints = payload.get("joints") or payload.get("joint_states") or payload
    if isinstance(joints, dict) and "positions" in joints and "names" in joints:
        by_name = {
            str(name): float(value)
            for name, value in zip(joints["names"], joints["positions"], strict=False)
        }
        if all(name in by_name for name in JOINT_FROM_PARQUET):
            return [by_name[name] for name in JOINT_FROM_PARQUET]
    if isinstance(joints, dict):
        by_name = {}
        for name in JOINT_FROM_PARQUET:
            if name in joints:
                value = joints[name]
                if isinstance(value, dict):
                    value = value.get("position", value.get("q"))
                by_name[name] = float(value)
        if len(by_name) == len(JOINT_FROM_PARQUET):
            return [by_name[name] for name in JOINT_FROM_PARQUET]
        raw = joints.get("observation_state") or joints.get("positions")
        if isinstance(raw, list) and len(raw) >= 12:
            return [float(v) for v in raw[:12]]
    if isinstance(joints, list) and len(joints) >= 12:
        return [float(v) for v in joints[:12]]
    return None


def _generated_hall() -> bool:
    from finder.hall_map import current_hall

    hall = current_hall()
    hall_id = str(hall.get("id") or hall.get("name") or "original")
    return hall_id not in {"original", "north-pole-plant"}


def _movable_boxes(objects: list[dict[str, Any]]) -> list[tuple[str, float, float, float, float]]:
    boxes = []
    for obj in objects:
        x = float(obj["x"])
        y = float(obj["y"])
        if obj.get("kind") == "barrel" or str(obj.get("name") or "").startswith("barrel"):
            boxes.append((str(obj.get("name") or "barrel"), x - 0.40, y - 0.18, x + 0.40, y + 0.18))
        else:
            boxes.append((str(obj.get("name") or "crate"), x - 0.20, y - 0.20, x + 0.20, y + 0.20))
    return boxes


def _hits_movable(x: float, y: float, boxes: list[tuple[str, float, float, float, float]]) -> bool:
    return any(box[1] <= x <= box[3] and box[2] <= y <= box[4] for box in boxes)


def hall_scene_ids() -> tuple[str, str]:
    import os

    from finder.hall_map import current_hall

    ids_name = os.environ.get("FINDER_HALL_IDS", "").strip()
    if ids_name:
        data = load_ids(ids_name)
        env_id = str(data.get("environment_id") or "")
        twin_id = str(data.get("robot_twin_id") or "")
        if env_id and twin_id:
            return env_id, twin_id
        raise RuntimeError("hall scene is not built")
    hall = current_hall()
    hall_id = str(hall.get("id") or hall.get("name") or "original")
    if hall_id in {"original", "north-pole-plant"}:
        return scene_ids(NORTH_POLE_PLANT)
    for name in (
        f"part_d_{hall_id}_ids.json",
        f"part_a_color_{hall_id}_ids.json",
        f"{hall_id}_ids.json",
    ):
        try:
            data = load_ids(name)
        except FileNotFoundError:
            continue
        env_id = str(data.get("environment_id") or "")
        twin_id = str(data.get("robot_twin_id") or "")
        if env_id and twin_id:
            return env_id, twin_id
    raise RuntimeError("hall scene is not built")


class LivePlantRobot:
    def __init__(self, *, duration_s: float = 900.0, log: ControlLog | None = None) -> None:
        self.duration_s = duration_s
        self.log = log
        self.cw: Any = None
        self.dog: Any = None
        self.watch: PoseWatch | None = None
        self.nav: Navigator | None = None
        self.ready = False
        self.environment_id = ""
        self.twin_id = ""
        self.current: str | None = None
        self.left = False
        self.interrupt = False
        self.visits: list[str] = []
        self.captures = 0
        self.last_jpeg: bytes | None = None
        self.last_photo_name: str | None = None
        self.last_photo_area: str | None = None
        self.last_photo_time: str | None = None
        self.last_photo_yaw_deg: float | None = None
        self.last_photo_x: float | None = None
        self.last_photo_y: float | None = None
        self.last_standing_s: float | None = None
        self.last_frame_fresh: bool = True
        self.last_photo_valid: bool = True
        self.last_photo_z: float | None = None
        self.last_photo_reason: str | None = None
        self.photo_log_path: Path | None = None
        self.photo_dir: Path | None = None
        self.pose_log_path: Path | None = None
        self._pose_recorder: PoseRecorder | None = None
        self._joint_recorder: JointRecorder | None = None
        self._sim_started = 0.0
        self._status: CachedSimStatus | None = None
        self.missed_waypoints: list[dict[str, Any]] = []
        self.watchdog: Any = None
        self.goto_mode = False
        self._goto_ready_s = GOTO_READY_S
        self.nav_ready_s: float | None = None
        self._real_goto_started = False
        self._goto_log: Path | None = None
        self._movable_boxes: list[tuple[str, float, float, float, float]] = []

    def prepare(self) -> None:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        refresh_scene()
        from finder.plant_planner import refresh_areas

        refresh_areas()
        self.environment_id, twin_id = hall_scene_ids()
        self.twin_id = twin_id
        self.goto_mode = _generated_hall()
        if self.goto_mode:
            from finder.nav_map import require_map_without_movables
            from finder.scene_admin import load_ids

            import os

            from finder.hall_map import current_hall

            ids_name = os.environ.get("FINDER_HALL_IDS", "").strip()
            if not ids_name:
                hall_id = str(current_hall().get("id") or current_hall().get("name") or "")
                ids_name = f"part_d_{hall_id}_ids.json"
            ids = load_ids(ids_name)
            require_map_without_movables(ids)
            from finder.nav_map import navigation_section, require_navigation_unchanged
            from finder.scene_admin import client as scene_client

            live = scene_client().environments.get(self.environment_id)
            require_navigation_unchanged(
                ids.get("navigation_after_map"),
                navigation_section(live.settings or {}),
            )
            self._movable_boxes = _movable_boxes(ids.get("objects") or [])
        self._open_live_session()
        if self.goto_mode:
            try:
                self._wait_for_navigation()
            except NavigationNotReady as exc:
                print(str(exc), flush=True)
                self._restart_simulation_for_navigation()
                try:
                    self._wait_for_navigation()
                except NavigationNotReady as retry_exc:
                    raise RuntimeError(
                        "navigation is not ready after a simulation restart"
                    ) from retry_exc
        self.ready = True

    def _open_live_session(self) -> None:
        self.cw, self.dog = open_twin_session(
            self.environment_id,
            self.twin_id,
            mode=SIMULATION_MODE,
            duration=self.duration_s,
        )
        import os

        pose_timeout_s = float(os.environ.get("FINDER_POSE_TIMEOUT_S") or 240.0)
        wait_for_first_pose(self.dog, timeout_s=pose_timeout_s)
        self.watch = PoseWatch(self.dog)
        self.watch.start()
        wait_until_stable(self.watch)
        from finder.watchdog import Watchdog

        self.watchdog = Watchdog(self.dog, self.watch)
        self.watchdog.goto_mode = self.goto_mode
        self.nav = Navigator(
            self.dog,
            self.watch,
            self.log,
            steer_while_walking=False,
            obstacles=OBSTACLES,
            margin=0.25,
            margins=OBSTACLE_MARGINS,
            speed_mps=configured_speed_mps(PREPARED_SPEED_MPS),
            yaw_rate=configured_yaw_rate(PREPARED_YAW_RATE),
        )
        self.nav.watchdog = self.watchdog
        self.watchdog.motion = self.nav.motion
        self.watch.motion = self.nav.motion
        self.watchdog.start()
        self._sim_started = time.monotonic()
        self._status = CachedSimStatus(self._read_platform_status)
        self._status.start()
        log_path = self.pose_log_path
        if log_path is None and self.photo_dir is not None:
            log_path = self.photo_dir.parent / "poses.jsonl"
        if log_path is not None:
            self._pose_recorder = PoseRecorder(self.dog, log_path)
            self._pose_recorder.start()
            self._joint_recorder = JointRecorder(self.dog, log_path.parent / "joints.parquet")
            self._joint_recorder.start()
            event_path = log_path.parent / "events.jsonl"
            if not event_path.exists():
                event_path.write_text("")
            self._goto_log = log_path.parent / "goto.jsonl"
            if self.goto_mode and not self._goto_log.exists():
                self._goto_log.write_text("")
            try:
                self._wait_for_recording(event_path)
            except RecordingMissing:
                self.close()
                raise

    def _restart_simulation_for_navigation(self) -> None:
        print("navigation not ready after 120 s; restarting simulation once", flush=True)
        self.close()
        if self.environment_id:
            from finder.scene_admin import client as scene_client

            cw = scene_client()
            remaining = cw.environments.simulations.get_active(self.environment_id)
            if remaining is not None:
                remaining.stop()
                remaining = cw.environments.simulations.get_active(self.environment_id)
            if remaining is not None:
                raise RuntimeError("simulation did not stop before restart")
            print("simulation stopped: True", flush=True)
        self._open_live_session()

    def _wait_for_recording(self, event_path: Path) -> None:
        deadline = time.monotonic() + RECORDING_WAIT_S
        while time.monotonic() < deadline:
            poses = bool(self._pose_recorder and self._pose_recorder.rows)
            joints = bool(self._joint_recorder and self._joint_recorder.rows)
            events = event_path.exists()
            if poses and joints and events:
                return
            time.sleep(0.1)
        missing = []
        if not (self._pose_recorder and self._pose_recorder.rows):
            missing.append("poses")
        if not (self._joint_recorder and self._joint_recorder.rows):
            missing.append("joints")
        if not event_path.exists():
            missing.append("events")
        raise RecordingMissing("recording did not start: " + ", ".join(missing))

    def drive_to_area(self, area: str) -> None:
        if self.goto_mode:
            from finder.plant_views import area_entry

            x, y = area_entry(area)
            self._goto(x, y, area)
        else:
            pose = self.pose()
            self._follow(approach_waypoints(area, (pose["x"], pose["y"])), area)
        self.current = area
        self.left = False
        self.visits.append(area)

    def go_to(self, x: float, y: float) -> None:
        if self.goto_mode:
            self._goto(x, y, self.current or "view")
            return
        pose = self.pose()
        self._follow(walkway_path((pose["x"], pose["y"]), (x, y)), self.current or "view")

    def drive_to_transit(self, area: str) -> None:
        if self.goto_mode:
            self.left = True
            return
        pose = self.pose()
        self._follow(path_to_transit(area, (pose["x"], pose["y"]))[1:], f"exit_{area}")
        if not self.interrupt:
            self.left = True

    def _follow(self, points: list[tuple[float, float]], leg: str) -> None:
        from finder.path_follow import follow_path

        if self.interrupt or not points:
            return
        nav = self._nav()
        nav.leg_name = leg
        pose = self.pose()
        path = [(pose["x"], pose["y"]), *points]
        follow_path(nav, path, timeout_s=90.0)
        if getattr(nav.motion, "fell_failed", False):
            from finder.motion_loop import RobotFell

            raise RobotFell("robot fell")
        if getattr(nav.motion, "recovered", False):
            nav.motion.recovered = False
            from finder.hall_map import nearest_on_walkway

            pose = self.pose()
            px, py, _ = nearest_on_walkway(pose["x"], pose["y"])
            follow_path(nav, [(pose["x"], pose["y"]), (px, py)], timeout_s=30.0)
            print("Robot fell and stood up again", flush=True)

    def _log_goto(self, row: dict[str, Any]) -> None:
        if self._goto_log is None:
            return
        with self._goto_log.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    def _goto(self, x: float, y: float, leg: str) -> None:
        from finder.hall_map import current_hall
        from finder.hall_walk import clearance_m
        from finder.motion_loop import RobotFell

        if self.interrupt:
            return
        dog = self.dog
        if dog is None:
            raise RuntimeError("robot is not prepared")
        hall = current_hall()
        sent = time.time()
        self._log_goto({"event": "sent", "t": sent, "leg": leg, "x": x, "y": y})
        if self.log is not None:
            pose = self.pose()
            self.log.write(
                {
                    "time_s": 0.0,
                    "x": pose["x"],
                    "y": pose["y"],
                    "z": "",
                    "yaw_rad": "",
                    "pose_age_s": "",
                    "message_time_s": "",
                    "receive_time_s": "",
                    "target_x": x,
                    "target_y": y,
                    "distance_m": "",
                    "heading_error_rad": "",
                    "command": f"goto:{leg}",
                }
            )
        dog.navigation._ensure_status_subscription()
        self._real_goto_started = True
        retry_deadline = time.monotonic() + GOTO_READY_S
        while True:
            accepted = None
            while True:
                try:
                    accepted = dog.navigation.goto([float(x), float(y), 0.0])
                except Exception as exc:
                    accepted = {"error": f"{type(exc).__name__}: {exc}"}
                if self._nav_temporarily_unready(accepted) and self._robot_stands():
                    self._log_goto(
                        {
                            "event": "nav_retry",
                            "t": time.time(),
                            "leg": leg,
                            "answer": accepted,
                            "message": json.dumps(accepted, default=str),
                        }
                    )
                    print(
                        f"goto retry at {time.time():.3f} {json.dumps(accepted, default=str)}",
                        flush=True,
                    )
                    if time.monotonic() >= retry_deadline:
                        raise RuntimeError(f"goto not ready: {accepted}")
                    time.sleep(NAV_READY_WAIT_S)
                    continue
                break
            self._goto_ready_s = 0.0
            if not isinstance(accepted, dict) or accepted.get("error"):
                raise RuntimeError(f"goto refused: {accepted}")
            status = str(accepted.get("status") or "")
            if status not in {"queued", "accepted", "running", "completed"}:
                raise RuntimeError(f"goto refused: {accepted}")
            action_id = str(accepted.get("action_id") or "")
            self._log_goto(
                {
                    "event": "accepted",
                    "t": time.time(),
                    "leg": leg,
                    "status": status,
                    "x": x,
                    "y": y,
                }
            )
            started = time.monotonic()
            start_pose = self.pose()
            fall_since = None
            last_status = None
            moved_enough = False
            retry_unavailable = False
            while time.monotonic() - started < GOTO_LIMIT_S:
                pose = self.pose()
                raw = self._nav().pose()
                z = float(raw["position"]["z"])
                clear = clearance_m(hall, float(pose["x"]), float(pose["y"]))
                moved = math.hypot(float(pose["x"]) - float(start_pose["x"]), float(pose["y"]) - float(start_pose["y"]))
                if moved >= GOTO_MOVE_M:
                    moved_enough = True
                if z < 0.25:
                    if fall_since is None:
                        fall_since = time.monotonic()
                    elif time.monotonic() - fall_since >= 0.20:
                        raise RobotFell("robot fell")
                else:
                    fall_since = None
                if clear <= 0.0 or _hits_movable(float(pose["x"]), float(pose["y"]), self._movable_boxes):
                    raise RuntimeError("collision")
                results = getattr(dog.navigation, "_status_results", {})
                if isinstance(results, dict):
                    stamp = json.dumps(results, sort_keys=True, default=str)
                    if stamp != last_status:
                        last_status = stamp
                        self._log_goto(
                            {
                                "event": "status",
                                "t": time.time(),
                                "leg": leg,
                                "messages": results,
                            }
                        )
                row = results.get(action_id) if isinstance(results, dict) else None
                nav_status = None if not row else str(row.get("status") or "")
                if self.interrupt:
                    return
                if nav_status in {"failed", "cancelled", "blocked"}:
                    message = ""
                    if isinstance(row, dict):
                        message = str(row.get("message") or "")
                    if (
                        self._nav_temporarily_unready(row)
                        and self._robot_stands()
                        and time.monotonic() < retry_deadline
                    ):
                        self._log_goto(
                            {
                                "event": "nav_retry",
                                "t": time.time(),
                                "leg": leg,
                                "status": nav_status,
                                "message": message,
                            }
                        )
                        print(
                            f"goto retry at {time.time():.3f} {message or nav_status}",
                            flush=True,
                        )
                        time.sleep(NAV_READY_WAIT_S)
                        retry_unavailable = True
                        break
                    self._fail_goto(f"navigation status {nav_status}")
                if nav_status == "completed" or status == "completed":
                    self._log_goto(
                        {
                            "event": "completed",
                            "t": time.time(),
                            "leg": leg,
                            "status": "completed",
                            "x": pose["x"],
                            "y": pose["y"],
                        }
                    )
                    return
                if not moved_enough and time.monotonic() - started >= GOTO_MOVE_S:
                    self._fail_goto("goto moved less than 0.3 m within 20 s")
                time.sleep(0.05)
            if retry_unavailable:
                continue
            self._fail_goto(f"goto not completed within {GOTO_LIMIT_S:.0f}s")

    def _nav_temporarily_unready(self, payload: Any) -> bool:
        text = json.dumps(payload, default=str).lower()
        return any(
            phrase in text
            for phrase in (
                "not available",
                "not ready",
                "retry when ready",
                "waiting for localization",
                "waiting for verified localization",
            )
        )

    def _robot_z(self) -> float | None:
        try:
            raw = self._nav().pose()
            return float(raw["position"]["z"])
        except Exception:
            return None

    def _robot_stands(self) -> bool:
        z = self._robot_z()
        return z is None or z >= 0.25

    def _robot_fallen(self) -> bool:
        z = self._robot_z()
        return z is not None and z < 0.25

    def _simulation_ended(self) -> bool:
        if self.cw is None or not self.environment_id:
            return False
        try:
            return self.cw.environments.simulations.get_active(self.environment_id) is None
        except Exception:
            return False

    def _poses_stopped(self) -> bool:
        if self.watch is None:
            return False
        return not self.watch.is_fresh()

    def _nav_abort_reason(self) -> str | None:
        if self._simulation_ended():
            return "simulation ended"
        if self._robot_fallen():
            return "robot fell"
        if self._poses_stopped():
            return "poses stopped arriving"
        return None

    def _action_row(self, action_id: str) -> dict[str, Any] | None:
        dog = self.dog
        if dog is None or not action_id:
            return None
        results = getattr(dog.navigation, "_status_results", {})
        if not isinstance(results, dict):
            return None
        row = results.get(action_id)
        return row if isinstance(row, dict) else None

    def _mark_navigation_ready(self, started: float, attempt: int) -> None:
        self.nav_ready_s = round(time.monotonic() - started, 2)
        self._log_goto(
            {
                "event": "nav_ready",
                "t": time.time(),
                "ready_s": self.nav_ready_s,
                "attempt": attempt,
            }
        )
        print(f"navigation ready in {self.nav_ready_s:.2f} s", flush=True)

    def _wait_for_navigation(self) -> None:
        started = time.monotonic()
        deadline = started + NAV_READY_LIMIT_S
        attempt = 0
        dog = self.dog
        if dog is None:
            raise RuntimeError("robot is not prepared")
        dog.navigation._ensure_status_subscription()
        while True:
            abort = self._nav_abort_reason()
            if abort:
                raise RuntimeError(abort)
            attempt += 1
            stamp = time.time()
            pose = self.pose()
            try:
                accepted = dog.navigation.goto([float(pose["x"]), float(pose["y"]), 0.0])
            except Exception as exc:
                accepted = {"error": f"{type(exc).__name__}: {exc}"}
            answer_text = json.dumps(accepted, default=str)
            self._log_goto(
                {
                    "event": "nav_ready_try",
                    "t": stamp,
                    "attempt": attempt,
                    "answer": accepted,
                    "message": answer_text,
                }
            )
            print(
                f"navigation ready try {attempt} at {stamp:.3f} {answer_text}",
                flush=True,
            )
            ready = False
            if isinstance(accepted, dict) and not accepted.get("error"):
                status = str(accepted.get("status") or "")
                action_id = str(accepted.get("action_id") or "")
                if status == "completed":
                    ready = True
                elif status in {"queued", "accepted", "running"} or action_id:
                    last_status = None
                    while time.monotonic() < deadline:
                        abort = self._nav_abort_reason()
                        if abort:
                            raise RuntimeError(abort)
                        row = self._action_row(action_id)
                        if row is not None:
                            stamp_status = json.dumps(row, sort_keys=True, default=str)
                            if stamp_status != last_status:
                                last_status = stamp_status
                                self._log_goto(
                                    {
                                        "event": "nav_ready_status",
                                        "t": time.time(),
                                        "attempt": attempt,
                                        "status": row,
                                        "message": stamp_status,
                                    }
                                )
                                print(
                                    f"navigation ready status at {time.time():.3f} {stamp_status}",
                                    flush=True,
                                )
                            nav_status = str(row.get("status") or "")
                            if nav_status == "completed":
                                ready = True
                                break
                            if nav_status in {"failed", "cancelled", "blocked"}:
                                break
                        time.sleep(0.1)
            if ready:
                self._mark_navigation_ready(started, attempt)
                return
            if time.monotonic() >= deadline:
                raise NavigationNotReady("navigation is not ready after 120 s")
            time.sleep(NAV_READY_WAIT_S)

    def _fail_goto(self, message: str) -> None:
        self._log_goto({"event": "failed", "t": time.time(), "error": message})
        # the simulation goes on, only the walk is cancelled so that the robot stands still
        try:
            self.dog.navigation.stop()
        except Exception:
            pass
        raise GotoFailed(message)

    def turn_to(self, heading_deg: float) -> None:
        if self.watchdog is not None:
            self.watchdog.turning = True
        try:
            self._nav().abort_turn = lambda: self.interrupt
            self._nav().turn_to(
                math.radians(heading_deg),
                timeout_s=WAYPOINT_TIMEOUT_S,
                stop_rad=math.radians(PHOTO_HEADING_DEG),
            )
        except Exception as exc:
            from finder.motion_loop import RobotFell

            if isinstance(exc, RobotFell):
                raise
            print(
                f"photo heading not reached: {type(exc).__name__}",
                flush=True,
            )
        finally:
            if self.watchdog is not None:
                self.watchdog.turning = False
        pose = self.pose()
        # One turn, 8 deg, no correction turn.

    def _photo_log_file(self) -> Path | None:
        if self.photo_log_path is not None:
            return self.photo_log_path
        if self.photo_dir is not None:
            return self.photo_dir.parent / "photo_log.jsonl"
        return None

    def _write_photo_log(self, row: dict[str, Any]) -> None:
        path = self._photo_log_file()
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    def preview(self) -> np.ndarray:
        from finder.camera import fetch_frame

        if self.dog is None and self.nav is None:
            raise RuntimeError("robot is not prepared")
        dog = self.dog if self.dog is not None else self._nav().dog
        frame, _generation = fetch_frame(dog, timeout_s=2.0)
        return frame

    def capture(self) -> np.ndarray:
        if self.watch is None:
            raise RuntimeError("robot is not prepared")
        nav = self._nav()
        from finder.motion_loop import RobotFell, photo_is_valid

        self.captures += 1
        area = (self.current or "unknown").replace(" ", "_")
        self.last_photo_name = f"{area}_{self.captures}.jpg"
        self.last_photo_area = self.current
        self.last_photo_reason = None
        try:
            frame, info = capture_fresh_frame(nav.dog, self.watch, motion=nav.motion)
        except RobotFell:
            raise
        except Exception as exc:
            self.last_photo_valid = False
            self.last_photo_reason = f"{type(exc).__name__}: {exc}"
            self._write_photo_log(
                {
                    "name": self.last_photo_name,
                    "area": self.current,
                    "ok": False,
                    "reason": self.last_photo_reason,
                    "standstill_unix": None,
                    "frame_unix": None,
                    "heading_deg": None,
                }
            )
            print(f"photo failed {self.last_photo_name}: {self.last_photo_reason}", flush=True)
            raise RuntimeError(self.last_photo_reason) from exc
        raw = nav.pose()
        z = float(raw["position"]["z"])
        moved = nav.motion.moved_m()
        self.last_photo_z = z
        heading = info.get("heading_deg")
        self.last_photo_yaw_deg = float(heading if heading is not None else self.pose()["yaw_deg"])
        self.last_photo_x = None if info.get("x") is None else float(info["x"])
        self.last_photo_y = None if info.get("y") is None else float(info["y"])
        self.last_standing_s = float(info.get("standing_s") or 0.0)
        self.last_frame_fresh = bool(info.get("fresh"))
        self.last_photo_valid = photo_is_valid(
            z=z, moved_m=moved, standing=nav.motion.standing()
        ) and bool(info.get("fresh"))
        from datetime import UTC, datetime

        self.last_photo_time = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        self.last_jpeg = encode_jpeg(frame)
        self._write_photo_log(
            {
                "name": self.last_photo_name,
                "area": self.current,
                "ok": bool(self.last_photo_valid),
                "reason": None if self.last_photo_valid else "robot was not standing",
                "standstill_unix": info.get("standstill_unix"),
                "frame_unix": info.get("frame_unix"),
                "heading_deg": self.last_photo_yaw_deg,
                "x": self.last_photo_x,
                "y": self.last_photo_y,
                "standing_s": self.last_standing_s,
            }
        )
        print(
            f"photo standing {self.last_standing_s:.2f}s {self.last_photo_name} "
            f"heading {self.last_photo_yaw_deg:.1f}",
            flush=True,
        )
        if not self.last_photo_valid:
            self.last_photo_reason = "robot was not standing"
            raise RuntimeError(self.last_photo_reason)
        if self.photo_dir is not None:
            cv2.imwrite(str(self.photo_dir / self.last_photo_name), frame)
        return frame

    def stop(self) -> None:
        self.interrupt = True
        # the local stop first: it ends a turn at once and does not wait for the network
        if self.nav is not None:
            try:
                self.nav.stop()
            except Exception:
                pass
        if self.goto_mode and self.dog is not None:
            stopper = getattr(self.dog.navigation, "stop", None)
            if callable(stopper):
                try:
                    stopper()
                except Exception:
                    pass

    def set_interrupt(self, active: bool) -> None:
        self.interrupt = active
        if active:
            self.stop()

    def simulation_running(self) -> bool:
        if self._status is not None:
            return bool(self._status.snapshot().get("running"))
        if not self.ready or self._sim_started <= 0.0:
            return False
        left = self.remaining_simulation_s()
        return left is None or left > 0.0

    def remaining_simulation_s(self) -> float | None:
        if self._status is not None:
            remaining = self._status.snapshot().get("remaining_s")
            if remaining is not None:
                return float(remaining)
        if not self.ready or self._sim_started <= 0.0:
            return None
        left = self.duration_s - (time.monotonic() - self._sim_started)
        return max(0.0, round(left, 1))

    def pose(self) -> dict[str, float]:
        pose = self._nav().pose()
        return {
            "x": float(pose["position"]["x"]),
            "y": float(pose["position"]["y"]),
            "yaw_deg": math.degrees(yaw_from_quaternion(pose["rotation"])),
        }

    def last_pose(self) -> dict[str, float] | None:
        """Newest cached pose. Never waits, so the event loop may call it."""
        raw = None if self.nav is None else self.nav.motion.pose()
        if raw is None and self.watch is not None:
            raw = self.watch.latest
        if raw is None:
            return None
        return {
            "x": float(raw["position"]["x"]),
            "y": float(raw["position"]["y"]),
            "yaw_deg": math.degrees(yaw_from_quaternion(raw["rotation"])),
        }

    def close(self) -> None:
        stopped = False
        try:
            self.stop()
        finally:
            if self.watchdog is not None:
                self.watchdog.stop()
                self.watchdog = None
            if self.nav is not None:
                self.nav.close()
            if self._pose_recorder is not None:
                self._pose_recorder.stop()
                self._pose_recorder = None
            if self._joint_recorder is not None:
                self._joint_recorder.stop()
                self._joint_recorder = None
            if self._status is not None:
                self._status.stop()
                self._status = None
            if self.cw is not None and self.environment_id:
                try:
                    sim = self.cw.environments.simulations.get_active(self.environment_id)
                    if sim is not None:
                        sim.stop()
                    remaining = self.cw.environments.simulations.get_active(self.environment_id)
                    if remaining is not None:
                        remaining.stop()
                        remaining = self.cw.environments.simulations.get_active(self.environment_id)
                    stopped = remaining is None
                    print(f"simulation stopped: {stopped}", flush=True)
                    self.cw.disconnect()
                except Exception as exc:
                    print(f"robot close failed: {type(exc).__name__}", flush=True)
            else:
                print("simulation stopped: True", flush=True)
            self.ready = False
            self.cw = None
            self.dog = None
            self.nav = None

    def _read_platform_status(self) -> dict[str, Any]:
        remaining = None
        if self._sim_started > 0.0:
            remaining = max(0.0, round(self.duration_s - (time.monotonic() - self._sim_started), 1))
        running = remaining is None or remaining > 0.0
        if self.cw is not None and self.environment_id:
            sim = self.cw.environments.simulations.get_active(self.environment_id)
            running = sim is not None and running
        return {"running": running, "remaining_s": remaining}

    def _nav(self) -> Navigator:
        if self.nav is None:
            raise RuntimeError("robot is not prepared")
        return self.nav
