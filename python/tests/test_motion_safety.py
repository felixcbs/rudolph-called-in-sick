"""Stand check, motion isolation, fall recovery, and photo validity. No network."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import cv2

from finder.motion_loop import MotionLoop, photo_is_valid, tilt_deg
from finder.navigation import Navigator


class FakeDog:
    def __init__(self) -> None:
        self.x = 0.0
        self.y = 0.0
        self.z = 0.32
        self.yaw = 0.0
        self.tilt = 0.0
        self.locomotion = self
        self.commands: list[tuple[float, str, float]] = []
        self.walking = False
        self.speed = 0.0
        self.repeat_pose = False
        self._reads = 0
        self._lock = threading.Lock()
        self._held: dict[str, dict[str, float]] | None = None

    def get_pose(self) -> dict[str, dict[str, float]]:
        with self._lock:
            if self.repeat_pose and self._held is not None:
                return self._held
            self._reads += 1
            if self.walking and self.z > 0.30:
                self.y += 0.06 * max(self.speed, 0.0) / 0.6
            half = self.yaw / 2.0
            pitch = math.radians(self.tilt) / 2.0
            pose = {
                "position": {
                    "x": self.x,
                    "y": self.y,
                    "z": self.z + 1e-6 * (self._reads % 3),
                },
                "rotation": {
                    "x": math.sin(pitch),
                    "y": 0.0,
                    "z": math.sin(half) * math.cos(pitch),
                    "w": math.cos(half) * math.cos(pitch),
                },
            }
            self._held = pose
            return pose

    def move(
        self,
        command: str = "move_forward",
        linear_x: float = 0.0,
        angular_z: float = 0.0,
        duration: float = 0.0,
    ) -> None:
        with self._lock:
            self.commands.append((time.monotonic(), command, float(linear_x)))
            if command == "move_forward":
                self.walking = True
                self.speed = float(linear_x)
            elif command in {"turn_left", "turn_right"}:
                self.yaw += (0.1 if command == "turn_left" else -0.1) * abs(angular_z)

    def stop(self) -> None:
        with self._lock:
            self.commands.append((time.monotonic(), "stop", 0.0))
            self.walking = False
            self.speed = 0.0

    def publish_command(self, command: str, data: dict | None = None) -> None:
        with self._lock:
            self.commands.append((time.monotonic(), command, 0.0))
            if command == "recovery_stand":
                self.z = 0.32
                self.walking = False
            if command == "sit_down":
                self.z = 0.12


def test_stop_drops_older_walk_command() -> None:
    dog = FakeDog()
    loop = MotionLoop(dog)
    loop.start()
    try:
        loop.walk(0.6)
        time.sleep(0.25)
        loop.hard_stop()
        time.sleep(0.25)
        after = [name for _t, name, _s in dog.commands if name == "move_forward"]
        stops = [name for _t, name, _s in dog.commands if name == "stop"]
        assert after
        assert stops
        last_walk = max(t for t, name, _s in dog.commands if name == "move_forward")
        later_walks = [
            t for t, name, _s in dog.commands if name == "move_forward" and t > last_walk
        ]
        assert later_walks == []
        assert dog.walking is False
    finally:
        loop.close()


def test_soft_brake_ramps_speed_then_stops() -> None:
    dog = FakeDog()
    loop = MotionLoop(dog)
    loop.start()
    try:
        loop.walk(0.6)
        time.sleep(0.2)
        loop.brake()
        time.sleep(1.0)
        speeds = [speed for _t, name, speed in dog.commands if name == "move_forward"]
        assert speeds
        assert min(speeds) <= 0.18
        assert any(name == "stop" for _t, name, _s in dog.commands)
        assert loop.stopped()
    finally:
        loop.close()


def test_repeated_poses_count_as_standing() -> None:
    dog = FakeDog()
    dog.repeat_pose = True
    loop = MotionLoop(dog)
    loop.start()
    try:
        time.sleep(0.45)
        assert loop.history_ready()
        assert loop.moved_m() < 0.02
        assert loop.standing() is True
    finally:
        loop.close()


def test_short_history_waits_and_is_not_moving() -> None:
    dog = FakeDog()
    loop = MotionLoop(dog)
    loop.start()
    try:
        time.sleep(0.12)
        assert loop.history_ready() is False
        assert loop.moved_m() < 0.02
        assert loop.standing() is False
    finally:
        loop.close()


def test_stand_before_turn_waits_until_still() -> None:
    dog = FakeDog()
    loop = MotionLoop(dog)
    loop.start()
    try:
        loop.walk(0.6)
        time.sleep(0.35)
        waited = loop.stand_before_turn()
        assert waited >= 0.25
        assert loop.standing()
        assert dog.walking is False
        stops_before = sum(1 for _t, name, _s in dog.commands if name == "stop")
        time.sleep(0.35)
        stops_after = sum(1 for _t, name, _s in dog.commands if name == "stop")
        assert stops_after == stops_before
    finally:
        loop.close()


def test_high_tilt_blocks_turn_until_level() -> None:
    dog = FakeDog()
    nav = Navigator(dog)
    try:
        time.sleep(0.4)
        dog.tilt = 14.0
        started = time.monotonic()

        def level() -> None:
            time.sleep(0.45)
            dog.tilt = 1.0

        worker = threading.Thread(target=level)
        worker.start()
        nav.turn_to(0.3, timeout_s=8.0, stop_rad=math.radians(8))
        worker.join(timeout=1.0)
        assert time.monotonic() - started >= 0.40
        turns_while_tilted = [
            name
            for t, name, _s in dog.commands
            if name in {"turn_left", "turn_right"} and t < started + 0.40
        ]
        assert turns_while_tilted == []
    finally:
        nav.close()


def test_slow_upload_does_not_delay_motion_commands() -> None:
    dog = FakeDog()
    loop = MotionLoop(dog)
    loop.start()
    upload_done = threading.Event()

    def slow_upload() -> None:
        time.sleep(5.0)
        upload_done.set()

    try:
        loop.walk(0.6)
        worker = threading.Thread(target=slow_upload, name="slow-upload")
        started = time.monotonic()
        worker.start()
        worker.join(timeout=6.0)
        elapsed = time.monotonic() - started
        times = [stamp for stamp in loop.command_times if stamp >= started]
        gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
        assert upload_done.is_set()
        assert elapsed >= 5.0
        assert times
        assert max(gaps) < 0.35
        assert min(gaps) > 0.04
    finally:
        loop.close()


def test_fall_sends_recovery_and_blocks_motion() -> None:
    dog = FakeDog()
    loop = MotionLoop(dog)
    loop.start()
    try:
        loop.walk(0.6)
        time.sleep(0.2)
        dog.z = 0.06
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not any(
            name == "recovery_stand" for _t, name, _s in dog.commands
        ):
            time.sleep(0.05)
        names = [name for _t, name, _s in dog.commands]
        assert "stop" in names
        assert "recovery_stand" in names
        recovered_at = next(t for t, name, _s in dog.commands if name == "recovery_stand")
        during = [
            name
            for t, name, _s in dog.commands
            if t >= recovered_at - 1.0 and t < recovered_at and name == "move_forward"
        ]
        assert during == []
        assert loop.recovered or loop.fell_failed or not loop.fallen
    finally:
        loop.close()


def test_old_staging_2_photo_is_rejected() -> None:
    path = Path(__file__).resolve().parent / "fixtures" / "staging_2_fallen.jpg"
    frame = cv2.imread(str(path))
    assert frame is not None
    pose = {"x": 0.422, "y": 3.210, "z": 0.057, "yaw_deg": 26.6}
    valid = photo_is_valid(z=float(pose["z"]), moved_m=0.0, standing=False)
    assert valid is False
    standing = photo_is_valid(z=0.318, moved_m=0.005, standing=True)
    assert standing is True
    assert tilt_deg({"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}) < 0.1


def test_turn_waits_for_stand_check() -> None:
    dog = FakeDog()
    nav = Navigator(dog)
    try:
        nav.motion.walk(0.6)
        time.sleep(0.35)
        started = time.monotonic()
        nav.turn_to(0.4, timeout_s=8.0, stop_rad=math.radians(8))
        assert time.monotonic() - started >= 0.25
        assert nav.motion.stand_wait_s > 0.0
    finally:
        nav.close()


def test_pulse_sends_walk_then_turn() -> None:
    dog = FakeDog()
    loop = MotionLoop(dog)
    loop.start()
    try:
        loop.pulse(0.6, "turn_left", 1.0)
        time.sleep(0.25)
        names = [name for _t, name, _s in dog.commands]
        assert "move_forward" in names
        assert "turn_left" in names
        first_walk = names.index("move_forward")
        first_turn = names.index("turn_left")
        assert first_walk < first_turn
    finally:
        loop.close()
