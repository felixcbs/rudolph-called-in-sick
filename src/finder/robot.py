"""Robot adapters for the real Go2 simulation and for offline fakes."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from finder.camera import capture_fresh_frame
from finder.control_log import ControlLog
from finder.cyberwave_session import SIMULATION_MODE, open_twin_session
from finder.navigation import Navigator, yaw_from_quaternion
from finder.plant_scene import OBSTACLE_MARGINS
from finder.plant_scene import OBSTACLES as PLANT_OBSTACLES
from finder.pose_watch import PoseWatch, wait_for_first_pose, wait_until_stable
from finder.profile import NORTH_POLE_PLANT, current_profile, scene_ids

ROOT = Path(__file__).resolve().parents[2]
START_XY = (0.5, -1.804)
SCENE = {
    "tree": {"xy": (-0.67, -0.23), "look": (-1.5, 1.1)},
    "sofa": {"xy": (1.43, -0.03), "look": (1.6, 1.2)},
    "fireplace": {"xy": (4.8, 0.4), "look": (5.9, -0.2)},
}
PHOTO_OFFSET_RAD = math.radians(15)
SECOND_LOOK_RAD = math.radians(40)


class Interrupted(RuntimeError):
    """Raised when halt, cancel, or a hint stops the current motion."""


class SimulationExpired(RuntimeError):
    """Raised when the simulation is no longer running."""


class RobotPort(Protocol):
    def prepare(self) -> None: ...

    def drive_to_point(self, point_id: str) -> None: ...

    def look_at_point(self, point_id: str) -> None: ...

    def turn_by(self, delta_rad: float) -> None: ...

    def capture(self) -> np.ndarray: ...

    def stop(self) -> None: ...

    def return_to_start(self) -> None: ...

    def close(self) -> None: ...

    def set_interrupt(self, active: bool) -> None: ...


class FakeRobot:
    def __init__(
        self,
        *,
        unreachable: set[str] | None = None,
        drive_s: float = 0.05,
    ) -> None:
        self.unreachable = set(unreachable or [])
        self.drive_s = drive_s
        self.expire = False
        self.visits: list[str] = []
        self.photos = 0
        self.stopped = 0
        self.interrupts = 0
        self.interrupt = False
        self.ready = False
        self.closed = False
        self.yaw = 0.0
        self.current: str | None = None

    def prepare(self) -> None:
        self.ready = True

    def drive_to_point(self, point_id: str) -> None:
        if self.expire:
            raise SimulationExpired("simulation expired")
        if point_id in self.unreachable:
            raise RuntimeError(f"unreachable point {point_id}")
        deadline = time.monotonic() + self.drive_s
        while time.monotonic() < deadline:
            if self.interrupt:
                self.interrupts += 1
                self.stop()
                raise Interrupted(f"interrupted while driving to {point_id}")
            time.sleep(0.01)
        self.visits.append(point_id)
        self.current = point_id

    def look_at_point(self, point_id: str) -> None:
        self.current = point_id

    def turn_by(self, delta_rad: float) -> None:
        self.yaw += delta_rad

    def capture(self) -> np.ndarray:
        self.photos += 1
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        image[:, :] = (40, 40, 40)
        return image

    def stop(self) -> None:
        self.stopped += 1

    def return_to_start(self) -> None:
        self.current = "start"

    def close(self) -> None:
        self.closed = True
        self.ready = False

    def set_interrupt(self, active: bool) -> None:
        self.interrupt = active


class RealRobot:
    def __init__(self, *, duration_s: float = 1200.0, log: ControlLog | None = None) -> None:
        self.duration_s = duration_s
        self.log = log
        self.cw: Any = None
        self.dog: Any = None
        self.watch: PoseWatch | None = None
        self.nav: Navigator | None = None
        self.interrupt = False
        self.ready = False
        self.environment_id = ""

    def prepare(self) -> None:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        self.environment_id, twin_id = scene_ids()
        self.cw, self.dog = open_twin_session(
            self.environment_id,
            twin_id,
            mode=SIMULATION_MODE,
            duration=self.duration_s,
        )
        self.dog = _InterruptDog(self.dog, self)
        wait_for_first_pose(self.dog)
        self.watch = PoseWatch(self.dog)
        self.watch.start()
        wait_until_stable(self.watch)
        steer = False
        steer_path = ROOT / "runs" / "m3" / "steer.json"
        if steer_path.exists():
            steer = bool(json.loads(steer_path.read_text()).get("steer_while_walking"))
        plant = current_profile() == NORTH_POLE_PLANT
        self.nav = Navigator(
            self.dog,
            self.watch,
            self.log,
            steer_while_walking=steer,
            obstacles=PLANT_OBSTACLES if plant else None,
            margin=0.25 if plant else 0.35,
            margins=OBSTACLE_MARGINS if plant else None,
        )
        self.ready = True
        log_path = getattr(self.log, "run_dir", None)
        if log_path is not None:
            from finder.hall_walk import PoseRecorder

            self._pose_recorder = PoseRecorder(self.dog, Path(log_path) / "poses.jsonl")
            self._pose_recorder.start()

    def drive_to_point(self, point_id: str) -> None:
        self._ensure_simulation()
        nav = self._nav()
        nav.leg_name = point_id
        x, y = SCENE[point_id]["xy"]
        try:
            nav.go_to(x, y)
        except Exception:
            if self.interrupt:
                raise Interrupted(f"interrupted while driving to {point_id}") from None
            raise

    def look_at_point(self, point_id: str) -> None:
        nav = self._nav()
        nav.leg_name = f"look_{point_id}"
        nav.look_at(SCENE[point_id]["look"])

    def turn_by(self, delta_rad: float) -> None:
        nav = self._nav()
        pose = nav.pose()
        target = yaw_from_quaternion(pose["rotation"]) + delta_rad
        nav.turn_to(target, timeout_s=15.0)

    def capture(self) -> np.ndarray:
        self._ensure_simulation()
        if self.watch is None:
            raise RuntimeError("robot is not prepared")
        frame, _info = capture_fresh_frame(self._dog(), self.watch)
        return frame

    def stop(self) -> None:
        if self.dog is not None:
            self.dog.locomotion.stop()
        if self.watch is not None:
            self.watch.motion_active = False

    def return_to_start(self) -> None:
        nav = self._nav()
        nav.leg_name = "return_start"
        nav.go_to(*START_XY)

    def close(self) -> None:
        try:
            self.stop()
        finally:
            recorder = getattr(self, "_pose_recorder", None)
            if recorder is not None:
                recorder.stop()
                self._pose_recorder = None
            if self.cw is not None and self.environment_id:
                sim = self.cw.environments.simulations.get_active(self.environment_id)
                if sim is not None:
                    sim.stop()
                remaining = self.cw.environments.simulations.get_active(self.environment_id)
                print(
                    f"simulation stopped: {remaining is None}",
                    flush=True,
                )
                self.cw.disconnect()
            self.ready = False
            self.cw = None
            self.dog = None
            self.nav = None

    def set_interrupt(self, active: bool) -> None:
        self.interrupt = active

    def _ensure_simulation(self) -> None:
        if self.cw is None or not self.environment_id:
            raise SimulationExpired("simulation is not running")
        sim = self.cw.environments.simulations.get_active(self.environment_id)
        if sim is None:
            self.ready = False
            raise SimulationExpired("simulation expired")

    def _nav(self) -> Navigator:
        if self.nav is None:
            raise RuntimeError("robot is not prepared")
        return self.nav

    def _dog(self) -> Any:
        if self.dog is None:
            raise RuntimeError("robot is not prepared")
        return self.dog


class _InterruptDog:
    def __init__(self, dog: Any, robot: RealRobot) -> None:
        self._dog = dog
        self._robot = robot
        self.locomotion = _InterruptLocomotion(dog.locomotion, robot)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dog, name)


class _InterruptLocomotion:
    def __init__(self, locomotion: Any, robot: RealRobot) -> None:
        self._locomotion = locomotion
        self._robot = robot

    def move(self, *args: Any, **kwargs: Any) -> None:
        if self._robot.interrupt:
            self._locomotion.stop()
            raise Interrupted("motion interrupted")
        self._locomotion.move(*args, **kwargs)

    def stop(self) -> None:
        self._locomotion.stop()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._locomotion, name)
