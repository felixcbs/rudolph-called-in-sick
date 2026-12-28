"""Motion commands run in one thread. Stop drops every older command."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Any

from finder.pose_watch import read_pose

CONTROL_DT_S = 0.1
STAND_MOVE_M = 0.02
STAND_WINDOW_S = 0.30
STAND_HISTORY_S = 2.0
STAND_Z_M = 0.30
STAND_TILT_DEG = 5.0
HOLD_TILT_DEG = 12.0
STAND_LIMIT_S = 8.0
FALL_Z_M = 0.25
FALL_HOLD_S = 0.20
RECOVER_WAIT_S = 1.0
RECOVER_LIMIT_S = 5.0
STAND_UP_Z_M = 0.30
BRAKE_TIME_S = 0.7
BRAKE_END_MPS = 0.15
WALK_MPS = 0.6
POSE_EPS = 1e-7


class MotionError(RuntimeError):
    """The robot did not stand still in time."""


class RobotFell(RuntimeError):
    """The robot fell and did not stand up again."""


def tilt_deg(rotation: dict[str, float]) -> float:
    x = float(rotation["x"])
    y = float(rotation["y"])
    zz = 1.0 - 2.0 * (x * x + y * y)
    zz = max(-1.0, min(1.0, zz))
    return math.degrees(math.acos(zz))


def brake_distance_m(
    speed_mps: float = WALK_MPS,
    end_mps: float = BRAKE_END_MPS,
    brake_s: float = BRAKE_TIME_S,
) -> float:
    start = max(float(speed_mps), float(end_mps))
    return float(brake_s) * (start + float(end_mps)) / 2.0


def photo_is_valid(*, z: float, moved_m: float, standing: bool) -> bool:
    return bool(standing) and float(z) > STAND_Z_M and float(moved_m) < STAND_MOVE_M


def _pose_key(pose: dict[str, dict[str, float]]) -> tuple[float, ...]:
    position = pose["position"]
    rotation = pose["rotation"]
    return (
        float(position["x"]),
        float(position["y"]),
        float(position["z"]),
        float(rotation["x"]),
        float(rotation["y"]),
        float(rotation["z"]),
        float(rotation["w"]),
    )


def _same_pose(a: tuple[float, ...] | None, b: tuple[float, ...]) -> bool:
    if a is None:
        return False
    return all(abs(left - right) <= POSE_EPS for left, right in zip(a, b, strict=True))


class MotionLoop:
    def __init__(self, dog: Any) -> None:
        self.dog = dog
        self._lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._wake = threading.Event()
        self._generation = 0
        self._pose_time = 0.0
        self._new_pose_time = 0.0
        self._command: tuple[Any, ...] | None = ("stop", 0.0, 0.0)
        self._thread = threading.Thread(target=self._run, name="motion-loop", daemon=True)
        self._pose: dict[str, dict[str, float]] | None = None
        self._pose_key: tuple[float, ...] | None = None
        self._history: list[tuple[float, float, float, float, float]] = []
        self._vx = 0.0
        self._vy = 0.0
        self.command_times: list[float] = []
        self.stand_wait_s = 0.0
        self.fallen = False
        self.recovered = False
        self.fell_failed = False
        self.recovering = False
        self._fall_since: float | None = None
        self._recover_lock = threading.Lock()
        self.log_lines: list[str] = []
        self.hold_fall_check = False
        self.brake_time_s = BRAKE_TIME_S
        self.brake_end_mps = BRAKE_END_MPS
        self.hard_planned_stop = False
        self._stopped = True
        self._stop_sent = False
        self.on_command: Callable[[str], None] | None = None
        self.new_pose_count = 0

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def close(self) -> None:
        self.hard_stop()
        self._stop_flag.set()
        self._thread.join(timeout=2.0)

    def pose(self) -> dict[str, dict[str, float]] | None:
        with self._lock:
            return self._pose

    def pose_age_s(self) -> float | None:
        with self._lock:
            if self._pose is None or self._pose_time <= 0.0:
                return None
            return time.monotonic() - self._pose_time

    def tilt_deg(self) -> float:
        pose = self.pose()
        if pose is None:
            return 0.0
        return tilt_deg(pose["rotation"])

    def speed_mps(self) -> float:
        with self._lock:
            history = list(self._history)
        if len(history) < 2:
            return 0.0
        first = history[-2]
        last = history[-1]
        dt = last[0] - first[0]
        if dt <= 1e-4:
            return 0.0
        return math.hypot(last[1] - first[1], last[2] - first[2]) / dt

    def predicted_xy(self) -> tuple[float, float] | None:
        with self._lock:
            if not self._history:
                return None
            _t, x, y, _z, _tilt = self._history[-1]
            age = 0.0 if self._new_pose_time <= 0.0 else time.monotonic() - self._new_pose_time
            return (x + self._vx * age, y + self._vy * age)

    def history_ready(self, window_s: float = STAND_WINDOW_S) -> bool:
        with self._lock:
            history = list(self._history)
        if len(history) < 2:
            return False
        return history[-1][0] - history[0][0] >= window_s and any(
            history[-1][0] - row[0] >= window_s for row in history
        )

    def moved_m(self, window_s: float = STAND_WINDOW_S) -> float:
        with self._lock:
            history = list(self._history)
        if len(history) < 2:
            return 0.0
        newest = history[-1]
        older = [row for row in history if newest[0] - row[0] >= window_s]
        if not older:
            return 0.0
        ref = older[-1]
        return math.hypot(newest[1] - ref[1], newest[2] - ref[2])

    def standing(self) -> bool:
        pose = self.pose()
        if pose is None:
            return False
        if not self.history_ready():
            return False
        z = float(pose["position"]["z"])
        tilt = tilt_deg(pose["rotation"])
        return z > STAND_Z_M and tilt < STAND_TILT_DEG and self.moved_m() < STAND_MOVE_M

    def ready_to_turn(self) -> bool:
        return self.standing() and self.tilt_deg() < STAND_TILT_DEG

    def stopped(self) -> bool:
        with self._lock:
            return self._stopped

    def hard_stop(self) -> None:
        with self._lock:
            self._generation += 1
            self._command = ("stop", 0.0, 0.0)
            self._stopped = True
            self._stop_sent = False
        self._wake.set()

    def stop(self) -> None:
        if self.hard_planned_stop:
            self.hard_stop()
            return
        with self._lock:
            command = self._command
            stopped = self._stopped
        walking = command is not None and str(command[0]) in {"move_forward", "pulse", "brake"}
        if walking and not stopped:
            self.brake()
            return
        with self._lock:
            if self._stopped and self._stop_sent:
                return
            self._generation += 1
            self._command = ("stop", 0.0, 0.0)
            self._stopped = True
            self._stop_sent = False
        self._wake.set()

    def brake(self) -> None:
        if self.fallen or self.recovering or self.fell_failed:
            self.hard_stop()
            return
        if self.hard_planned_stop:
            self.hard_stop()
            return
        speed = WALK_MPS
        with self._lock:
            command = self._command
            if command is not None and str(command[0]) in {"move_forward", "pulse"}:
                speed = max(float(command[1]), self.brake_end_mps)
            elif command is not None and str(command[0]) == "brake":
                return
            self._generation += 1
            self._command = ("brake", float(speed), time.monotonic())
            self._stopped = False
            self._stop_sent = False
        self._wake.set()

    def walk(self, speed_mps: float) -> None:
        if self.fallen or self.recovering or self.fell_failed:
            return
        with self._lock:
            self._generation += 1
            self._command = ("move_forward", float(speed_mps), 0.0)
            self._stopped = False
            self._stop_sent = False
        self._wake.set()

    def turn(self, command: str, rate: float) -> None:
        if self.fallen or self.recovering or self.fell_failed:
            return
        with self._lock:
            self._generation += 1
            self._command = (command, 0.0, abs(float(rate)))
            self._stopped = False
            self._stop_sent = False
        self._wake.set()

    def pulse(self, speed_mps: float, command: str, rate: float) -> None:
        if self.fallen or self.recovering or self.fell_failed:
            return
        with self._lock:
            self._generation += 1
            self._command = ("pulse", float(speed_mps), abs(float(rate)), command)
            self._stopped = False
            self._stop_sent = False
        self._wake.set()

    def catalog(self, command: str) -> None:
        with self._lock:
            self._generation += 1
            self._command = ("catalog", str(command))
            self._stopped = False
            self._stop_sent = False
        self._wake.set()

    def stand_before_turn(self, abort: Callable[[], bool] | None = None) -> float:
        started = time.monotonic()
        if not self.standing():
            self.stop()
        seen = self.new_pose_count
        while True:
            if self.fell_failed:
                raise RobotFell("robot fell")
            now = time.monotonic()
            if abort is not None and abort():
                return now - started
            tilt = self.tilt_deg()
            if tilt > HOLD_TILT_DEG:
                if now - started > STAND_LIMIT_S:
                    raise MotionError("robot did not stand before the turn")
                time.sleep(0.05)
                continue
            if self.new_pose_count > seen and self.ready_to_turn():
                waited = now - started
                self.stand_wait_s += waited
                return waited
            if now - started > STAND_LIMIT_S:
                raise MotionError("robot did not stand before the turn")
            time.sleep(0.05)

    def _note_command(self, command: str) -> None:
        self.command_times.append(time.monotonic())
        callback = self.on_command
        if callback is not None:
            try:
                callback(command)
            except Exception:
                pass

    def _send(self, command: str, linear_x: float, angular_z: float) -> None:
        label = command
        if command == "move_forward":
            label = f"move_forward:{linear_x:.2f}"
        elif command in {"turn_left", "turn_right"}:
            label = f"{command}:{angular_z:.2f}"
        self._note_command(label)
        if command == "stop":
            self.dog.locomotion.stop()
            with self._lock:
                self._stopped = True
                self._stop_sent = True
            return
        self.dog.locomotion.move(
            command=command,
            linear_x=linear_x,
            angular_z=angular_z,
            duration=0,
        )

    def _publish(self, command: str) -> None:
        self._note_command(command)
        publish = getattr(self.dog, "publish_command", None)
        if callable(publish):
            publish(command, {})
            print(f"catalog {command}", flush=True)
            return
        locomotion = getattr(self.dog, "locomotion", None)
        sender = getattr(locomotion, command, None)
        if callable(sender):
            sender()
            return
        move = getattr(locomotion, "move", None)
        if callable(move):
            move(command=command, duration=0)

    def _read_own_pose(self) -> dict[str, dict[str, float]] | None:
        getter = getattr(self.dog, "get_pose", None)
        if callable(getter):
            pose = getter()
            if pose is not None:
                return pose
        return read_pose(self.dog)

    def _store_pose(self, pose: dict[str, dict[str, float]]) -> None:
        now = time.monotonic()
        key = _pose_key(pose)
        x = float(pose["position"]["x"])
        y = float(pose["position"]["y"])
        z = float(pose["position"]["z"])
        tilt = tilt_deg(pose["rotation"])
        with self._lock:
            self._pose = pose
            self._pose_time = now
            same = _same_pose(self._pose_key, key)
            if self._history:
                prev = self._history[-1]
                dt = now - prev[0]
                if dt > 1e-4 and not same:
                    self._vx = (x - prev[1]) / dt
                    self._vy = (y - prev[2]) / dt
                elif same:
                    self._vx = 0.0
                    self._vy = 0.0
            self._pose_key = key
            self._new_pose_time = now
            self.new_pose_count += 1
            self._history.append((now, x, y, z, tilt))
            cutoff = now - STAND_HISTORY_S
            self._history = [row for row in self._history if row[0] >= cutoff]

    def _check_fall(self, z: float) -> None:
        if self.hold_fall_check:
            return
        now = time.monotonic()
        if z < FALL_Z_M:
            if self._fall_since is None:
                self._fall_since = now
            elif now - self._fall_since >= FALL_HOLD_S and not self.recovering:
                self._recover()
        else:
            self._fall_since = None
            if z > STAND_UP_Z_M:
                self.fallen = False

    def _recover(self) -> None:
        if not self._recover_lock.acquire(blocking=False):
            return
        try:
            self.recovering = True
            self.fallen = True
            self.recovered = False
            self.hard_stop()
            self._send("stop", 0.0, 0.0)
            time.sleep(RECOVER_WAIT_S)
            self._publish("recovery_stand")
            deadline = time.monotonic() + RECOVER_LIMIT_S
            while time.monotonic() < deadline:
                pose = self._read_own_pose()
                if pose is not None:
                    self._store_pose(pose)
                    if float(pose["position"]["z"]) > STAND_UP_Z_M:
                        self.fallen = False
                        self.recovered = True
                        self.log_lines.append("Robot fell and stood up again")
                        print("Robot fell and stood up again", flush=True)
                        return
                time.sleep(0.05)
            self.fell_failed = True
            self.log_lines.append("robot fell")
            print("robot fell", flush=True)
        finally:
            self.recovering = False
            self._recover_lock.release()

    def _run(self) -> None:
        last_sent = 0
        while not self._stop_flag.is_set():
            pose = self._read_own_pose()
            if pose is not None:
                self._store_pose(pose)
                self._check_fall(float(pose["position"]["z"]))
            if self.fell_failed or self.recovering:
                if last_sent != -1:
                    self._send("stop", 0.0, 0.0)
                    last_sent = -1
                self._wake.clear()
                self._wake.wait(CONTROL_DT_S)
                continue
            with self._lock:
                generation = self._generation
                command = self._command
            if command is None:
                self._wake.clear()
                self._wake.wait(CONTROL_DT_S)
                continue
            name = str(command[0])
            if name == "stop":
                if generation != last_sent:
                    self._send("stop", 0.0, 0.0)
                    last_sent = generation
            elif name == "catalog":
                if generation != last_sent:
                    self._publish(str(command[1]))
                    last_sent = generation
            elif name == "brake":
                start_speed = float(command[1])
                started = float(command[2])
                elapsed = time.monotonic() - started
                if elapsed >= self.brake_time_s:
                    self._send("stop", 0.0, 0.0)
                    last_sent = generation
                    with self._lock:
                        if self._generation == generation:
                            self._command = ("stop", 0.0, 0.0)
                            self._generation += 1
                            self._stopped = True
                            last_sent = self._generation
                else:
                    remaining = self.brake_time_s - elapsed
                    if remaining <= CONTROL_DT_S:
                        speed = self.brake_end_mps
                    else:
                        frac = min(1.0, elapsed / max(self.brake_time_s, 1e-3))
                        speed = start_speed + (self.brake_end_mps - start_speed) * frac
                    self._send("move_forward", speed, 0.0)
                    last_sent = generation
            elif name == "pulse":
                self._send("move_forward", float(command[1]), 0.0)
                self._send(str(command[3]), 0.0, float(command[2]))
                last_sent = generation
            else:
                self._send(name, float(command[1]), float(command[2]))
                last_sent = generation
            self._wake.clear()
            self._wake.wait(CONTROL_DT_S)
