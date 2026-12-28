"""One movement at a time, each with an id, on top of the existing robot functions.

Replacing or stopping a movement always follows the same order: interrupt flag, stop
sent, old worker ended, stop sent again for a walk, robot stands, flag cleared, next
movement. Without this order a late stop would cancel the next walk.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from finder.agent_memory import (
    FAILED,
    MATCH,
    NOT_VISIBLE,
    OTHER_AREA,
    SEEN,
    UNSURE,
    AgentMemory,
    Look,
    Photo,
    things_text,
)
from finder.chat_move import MAX_STEP_M, heading_after_turn, path_free, step_xy
from finder.hall_map import area_at, area_names
from finder.plant_direction import (
    object_in_photographed_area,
    object_is_unresolved,
    other_areas_on_ray,
)
from finder.plant_search import (
    VISION_CALL_TIMEOUT_S,
    PlantSearch,
    look_unsure,
    look_with_retry,
)
from finder.plant_views import area_photos
from finder.plant_vision import SceneResult, look_as_object
from finder.sightings import HORIZON_Y, describe, estimate_xy, seen_thing, stands_here

WAKE_MODES = ("found_or_done", "done", "each")
MIN_STEP_M = 0.3
MOVED_M = 0.15
SURE_CONFIDENCE = 0.75
HIT_RADIUS_M = 1.0
WORKER_LIMIT_S = 60.0
STOP_LIMIT_S = 40.0
PHOTO_ANSWER_LIMIT_S = 90.0
WALKWAY = "walkway"
FALLEN = "the robot fell and the run has ended, it cannot move any more"
CHECKING = "checking photos"

Post = Callable[[str, list[str]], None]


@dataclass
class Job:
    id: int
    kind: str
    label: str
    area: str | None = None
    take_photos: bool = False
    looking_for: str = ""
    task_id: int | None = None
    wake_when: str = "found_or_done"
    phase: str = "waiting"
    ended: str | None = None
    hit: bool = False
    walked: bool = False
    taken: list[Photo] = field(default_factory=list)
    looks: list[asyncio.Task[Look | None]] = field(default_factory=list)
    robot_done: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None


class _PhotoRobot:
    """The same robot. A photo is not started any more after an interrupt."""

    def __init__(self, robot: Any) -> None:
        self._robot = robot

    def __getattr__(self, name: str) -> Any:
        return getattr(self._robot, name)

    def capture(self) -> np.ndarray:
        if getattr(self._robot, "interrupt", False):
            raise RuntimeError("photo set interrupted")
        return self._robot.capture()


class _SceneEyes:
    """The describe call behind the same retries and time limit as the other vision calls."""

    def __init__(self, vision: Any) -> None:
        self._vision = vision

    async def look(self, image: np.ndarray, request: str, *, closeup: bool = False) -> SceneResult:
        del closeup
        return await self._vision.describe_scene(image, request)


class PhotoKit(PlantSearch):
    """Photo positions, stand check and door rule of the plant search. Its run() is not used."""

    def __init__(
        self,
        robot: Any,
        vision: Any,
        memory: AgentMemory,
        *,
        event_hook: Any,
        store_photo: Callable[[Photo], str],
        on_look: Callable[[Job, Photo, Look], None],
    ) -> None:
        super().__init__(_PhotoRobot(robot), vision, event_hook=event_hook)
        self.agent_memory = memory
        self.store_photo = store_photo
        self.on_look = on_look
        self.job: Job | None = None

    async def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_hook is not None and event_type != "search_update":
            await self.event_hook(event_type, payload)

    async def _search_update(self, area: str) -> None:
        return  # the session publishes pose and map as a live value

    async def _run_robot(self, fn: Any, *args: Any) -> Any:
        return await asyncio.to_thread(fn, *args)

    def _remember_capture(self, area: str, frame: np.ndarray, **kwargs: Any) -> None:
        super()._remember_capture(area, frame, **kwargs)
        self.photo_evidence[-1]["time"] = getattr(self.robot, "last_photo_time", None)
        photo = self.agent_memory.add_photo(area, self.photo_evidence[-1])
        photo.url = self.store_photo(photo)
        if self.job is not None:
            self.job.taken.append(photo)

    async def _publish_camera(self, area: str) -> None:
        return  # the newest photo is part of the live value

    def _describe_photo(self, image: np.ndarray, area: str, index: int = 0) -> Any:
        job = self.job
        photo = next(
            row for row in reversed(self.agent_memory.photos) if row.item["frame"] is image
        )
        return self._check_for_job(job, photo, index)

    async def _check_for_job(self, job: Job | None, photo: Photo, index: int) -> Look | None:
        started = time.monotonic()
        request = "" if job is None else job.looking_for
        look = await self.check_photo(photo, request, index=index, started=started)
        if job is not None:
            self.on_look(job, photo, look)
        return look

    async def check_photo(
        self, photo: Photo, request: str, *, index: int = 0, started: float | None = None
    ) -> Look:
        """One call: what is on the photo and, with a request, whether the wanted thing is there.

        A match needs the second look at the enlarged part.
        """
        begin = started if started is not None else time.monotonic()
        name = str(photo.item.get("name") or f"photo_{photo.number}")
        async with self._vision_slots:
            scene = await look_with_retry(
                _SceneEyes(self.vision),
                photo.item["frame"],
                request,
                timeout_s=VISION_CALL_TIMEOUT_S,
                photo=name,
            )
        await self._log_scene(photo, index, scene, time.monotonic() - begin)
        raw = None if scene is None else scene.target
        outside = [] if scene is None else self._note_things(photo, scene)
        if scene is None or (request and raw is None):
            look = Look(request, FAILED)
        elif not request or raw is None:
            look = Look("", SEEN)
        elif not raw.visible:
            look = Look(request, NOT_VISIBLE, raw.why, raw.confidence)
        else:
            look = await self._judge(photo, request, raw, scene)
        look.outside = outside
        photo.looks.append(look)
        self.agent_memory.version += 1
        if self.agent_memory.add_finding(photo, look) and look.status == MATCH:
            await self.emit(
                "finding",
                {
                    "area": photo.area,
                    "text": f"{request}: {look.why}",
                    "time": photo.item.get("time"),
                    "photo_url": photo.url,
                    "confidence": look.confidence,
                },
            )
        return look

    async def _log_scene(
        self, photo: Photo, index: int, scene: SceneResult | None, latency_s: float
    ) -> None:
        text = "vision failed"
        if scene is not None:
            text = "; ".join(describe(row.name, row.color, row.state) for row in scene.objects)
            if scene.target is not None:
                text += f" | target visible: {scene.target.visible}, {scene.target.why}"
        line = f"photo {photo.number}: {text or 'nothing'} ({latency_s:.1f} s)"
        await self.log_robot("VISION", line, line, {"area": photo.area, "index": index})

    def _note_things(self, photo: Photo, scene: SceneResult) -> list[str]:
        """Record what stands in this area. Returns what belongs to another place."""
        outside = []
        for thing in scene.objects:
            if photo.area in area_names() and stands_here(thing, photo.item, photo.area):
                if not photo.described:
                    self.agent_memory.add_sighting(
                        seen_thing(thing, photo.item, photo.area, photo.number)
                    )
            elif thing.where != "here" or thing.bottom_y >= HORIZON_Y:
                place = "above a wall" if thing.where == "above wall" else "beyond a doorway"
                outside.append(f"{describe(thing.name, thing.color, '')} {place}")
        photo.described = True
        return outside

    async def look_live(self, frame: np.ndarray) -> str:
        """What the camera shows right now. Nothing is recorded and no area counts as checked."""
        scene = await look_with_retry(
            _SceneEyes(self.vision), frame, "", timeout_s=VISION_CALL_TIMEOUT_S, photo="live"
        )
        if scene is None:
            return "error: the live picture could not be read"
        if not scene.objects:
            return "the live picture shows only walls and floor right now, tell him that"
        places = {"here": "in view", "doorway": "beyond a doorway", "above wall": "above a wall"}
        rows = [
            f"{describe(row.name, row.color, row.state)} ({places[row.where]})"
            for row in scene.objects
        ]
        shown = "; ".join(rows)
        return f"right now the camera shows: {shown}. Name it to the user, also on the way"

    def _target_xy(self, photo: Photo, raw: Any, scene: SceneResult) -> tuple[float, float]:
        """Place of a hit. The same thing among the described objects is marked as the hit."""
        bottom = raw.bottom_y if raw.bottom_y is not None else raw.image_y
        xy = estimate_xy(photo.item, raw.image_x, bottom, photo.area)
        named = raw.object is not None and 0 <= raw.object < len(scene.objects)
        if named:
            thing = scene.objects[raw.object]
            xy = estimate_xy(photo.item, thing.image_x, thing.bottom_y, photo.area)
        near = [
            row
            for row in self.agent_memory.things_in(photo.area, [photo.number])
            if math.dist(row.xy, xy) <= HIT_RADIUS_M
        ]
        if near:
            thing_seen = min(near, key=lambda row: math.dist(row.xy, xy))
            thing_seen.hit = True
            return thing_seen.xy
        return xy

    async def _judge(self, photo: Photo, request: str, raw: Any, scene: SceneResult) -> Look:
        look = Look(request, UNSURE, raw.why or request, raw.confidence)
        item = photo.item
        if photo.area in area_names():
            obj = look_as_object(raw)
            view = {
                "x": float(item["x"]),
                "y": float(item["y"]),
                "heading_deg": float(item["heading_deg"]),
                "area": photo.area,
            }
            if object_is_unresolved(obj, **view) or not object_in_photographed_area(obj, **view):
                others = other_areas_on_ray(obj, **view)
                look.status = OTHER_AREA
                look.note = f"it may be in {others[0]}" if others else "the area is not clear"
                return look
        if look_unsure(raw) or raw.confidence < SURE_CONFIDENCE:
            partly = raw.cut_off or raw.partly_visible
            look.note = "only partly visible" if partly else "low confidence"
            return look
        if not await self._confirm_sighting(photo.area, item, raw, request):
            look.note = "the second look did not confirm it"
            return look
        look.status = MATCH
        if photo.area in area_names():
            look.xy = self._target_xy(photo, raw, scene)
        return look


class RobotJobs:
    def __init__(
        self,
        robot: Any,
        kit_factory: Callable[[Callable[[Job, Photo, Look], None]], PhotoKit],
        memory: AgentMemory,
        post: Post,
    ) -> None:
        self.robot = robot
        self.memory = memory
        self.post = post
        self.kit = kit_factory(self._on_look)
        self.current: Job | None = None
        self.last_walk: str | None = None
        self.broken: str | None = None
        self.side_step = False
        self.at_area: str | None = None
        self.wanted_early = False
        self._count = 0
        self._halt_task: asyncio.Task[None] | None = None
        # own pool: a stop never waits for a free worker thread
        self._stop_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="robot-stop")

    # state

    def pose(self) -> dict[str, float] | None:
        reader = getattr(self.robot, "last_pose", None)
        try:
            return reader() if callable(reader) else self.robot.pose()
        except Exception:
            return None

    def place(self) -> str | None:
        if self.at_area:
            return self.at_area
        pose = self.pose()
        return None if pose is None else area_at(pose["x"], pose["y"])

    def active(self) -> Job | None:
        job = self.current
        if job is None or job.ended or job.phase == "done":
            return None
        return job

    def now(self) -> str:
        job = self.active()
        place = self.place()
        where = f"in {place}" if place else "on the walkway"
        if job is None:
            text = f"standing {where}, no movement"
        elif job.phase == CHECKING:
            text = f"standing {where}, the new photos are being checked"
        else:
            text = f"{where}, '{job.label}' is running ({job.phase})"
        if self.last_walk:
            text += f". Interrupted walk, not finished: {self.last_walk}"
        if self.broken:
            text += f". {self.broken}"
        return text

    # start, replace, stop

    def refuse(self) -> str | None:
        if self.broken:
            return self.broken
        if not getattr(self.robot, "ready", True):
            self.wanted_early = True
            return "the robot is still starting, you get an event when it is ready"
        running = getattr(self.robot, "simulation_running", None)
        if callable(running) and not running():
            return "the simulation is not running, the robot cannot move"
        return None

    def start(self, job: Job, work: Callable[[Job], Awaitable[None]]) -> str:
        previous = self.active()
        if previous is not None and not previous.robot_done.is_set():
            self.halt("replaced")
        elif previous is not None:
            previous.ended = "replaced"
        halt = self._halt_task
        if halt is not None and halt.done() and not halt.cancelled() and halt.exception():
            self.halt("replaced")  # the last stop did not finish, so stop again first
        self.current = job
        job.task = asyncio.create_task(self._run(job, work, self._halt_task))
        text = f"started: {job.label}"
        if previous is not None:
            text += f", it replaces '{previous.label}'"
        return text

    def new_job(self, kind: str, label: str, **fields: Any) -> Job:
        self._count += 1
        return Job(id=self._count, kind=kind, label=label, **fields)

    def halt(self, reason: str) -> asyncio.Task[None]:
        """Interrupt now. Everything that waits happens in the returned task."""
        job = self.current
        if job is not None and job.phase != "done" and not job.ended:
            job.ended = reason
            if job.kind == "go_to_area" and job.phase in {"waiting", "walking"}:
                self.last_walk = job.label
        if hasattr(self.robot, "interrupt"):
            self.robot.interrupt = True
        self._halt_task = asyncio.create_task(
            self._finish_halt(job, self._send_stop(), self._halt_task)
        )
        return self._halt_task

    def _send_stop(self) -> asyncio.Future[None]:
        return asyncio.get_running_loop().run_in_executor(self._stop_pool, self._stop_robot)

    def _stop_robot(self) -> None:
        try:
            self.robot.stop()
        except Exception as exc:
            print(f"stop failed: {type(exc).__name__}", flush=True)

    async def _finish_halt(
        self,
        job: Job | None,
        first: asyncio.Future[None],
        earlier: asyncio.Task[None] | None,
    ) -> None:
        if earlier is not None and not earlier.done():
            await asyncio.wait([earlier])
        await self._stop_returned(first)
        if job is not None:
            await asyncio.wait_for(job.robot_done.wait(), WORKER_LIMIT_S)
            if job.walked:
                # the walk may have been accepted after the first stop
                await self._stop_returned(self._send_stop())
        if not await self.wait_until_stands():
            await self._stop_returned(self._send_stop())
            await self.wait_until_stands()

    async def _stop_returned(self, sent: asyncio.Future[None]) -> None:
        done, _pending = await asyncio.wait([sent], timeout=STOP_LIMIT_S)
        if not done:
            raise RuntimeError("the stop command did not return")

    async def wait_until_stands(self, timeout_s: float = 4.0) -> bool:
        deadline = time.monotonic() + timeout_s
        last: dict[str, float] | None = None
        since = time.monotonic()
        while time.monotonic() < deadline:
            pose = self.pose()
            now = time.monotonic()
            if pose is None or last is None:
                since = now
            else:
                moved = math.hypot(pose["x"] - last["x"], pose["y"] - last["y"])
                turned = abs((pose["yaw_deg"] - last["yaw_deg"] + 180.0) % 360.0 - 180.0)
                if moved >= 0.02 or turned >= 2.0:
                    since = now
                elif now - since >= 0.25:
                    return True
            if pose is not None and (last is None or since == now):
                last = pose
            await asyncio.sleep(0.05)
        return False

    async def _run(
        self,
        job: Job,
        work: Callable[[Job], Awaitable[None]],
        halt: asyncio.Task[None] | None,
    ) -> None:
        try:
            if halt is not None:
                await halt
            if job.ended:
                return
            self.robot.interrupt = False
            self.kit.job = job
            self.kit.request = job.looking_for
            self.kit.robot_log_lines = 0
            await work(job)
        except Exception as exc:
            self._failed(job, exc)
        finally:
            job.robot_done.set()
            if job.phase != CHECKING:
                job.phase = "done"

    def _failed(self, job: Job, exc: Exception) -> None:
        name = type(exc).__name__
        print(f"movement {job.id} failed: {name}: {exc}", flush=True)
        if name == "RobotFell":
            self.broken = FALLEN  # only a fall ends the run
        if job.ended:
            return
        job.ended = "failed"
        self.halt("failed")
        reason = FALLEN if name == "RobotFell" else str(exc) or name
        if name != "RobotFell":
            if "refused" in reason or "not ready" in reason:
                reason = "the navigation did not accept the walk"
            reason += ". The robot stands still and can move again, decide what to do"
        self.post("failure", [f"{job.label} FAILED: {reason}"])

    def _interrupted(self, job: Job) -> bool:
        return bool(job.ended or getattr(self.robot, "interrupt", False))

    # the movements

    async def go_to_area(self, job: Job) -> None:
        area = str(job.area)
        job.phase, job.walked = "walking", True
        self.last_walk = None
        self.kit.current_area = self.place()
        self.at_area = None
        self.kit.next_area, self.kit.path_kind = area, "area"
        try:
            await asyncio.to_thread(self.robot.drive_to_area, area)
        finally:
            self.kit.next_area, self.kit.path_kind = None, "none"
        if self._interrupted(job):
            return
        self.at_area = area
        self.side_step = False
        if job.take_photos:
            await self._photo_set(job, area)
            return
        self.post("arrived", [f"arrived in {area}"])

    async def move(self, job: Job, meters: float) -> None:
        pose = self.pose() or await asyncio.to_thread(self.robot.pose)
        target = step_xy(pose, meters)
        free, why = path_free((pose["x"], pose["y"]), target)
        if not free:
            raise RuntimeError(why)
        job.phase, job.walked = "walking", True
        self.at_area = None
        await asyncio.to_thread(self.robot.go_to, target[0], target[1])
        if self._interrupted(job):
            return
        self.side_step = True
        after = self.pose() or pose
        moved = math.hypot(after["x"] - pose["x"], after["y"] - pose["y"])
        if moved < MOVED_M:
            raise RuntimeError("the robot did not move")
        self.post("arrived", [f"{job.label} finished"])

    async def turn(self, job: Job, direction: str, degrees: float | None) -> None:
        pose = self.pose() or await asyncio.to_thread(self.robot.pose)
        heading = heading_after_turn(pose, direction)
        if degrees is not None:
            heading = pose["yaw_deg"] + (-degrees if direction == "right" else degrees)
        job.phase = "turning"
        await asyncio.to_thread(self.robot.turn_to, heading)
        if self._interrupted(job):
            return
        self.side_step = True
        self.post("arrived", [f"{job.label} finished"])

    async def take_photos(self, job: Job) -> None:
        area = self.place()
        if area in area_names() and not self.side_step:
            await self._photo_set(job, str(area))
            return
        job.phase = "photos"
        self.kit.current_area = area
        frame = await asyncio.to_thread(self.kit.robot.capture)
        pose = self.pose() or await asyncio.to_thread(self.robot.pose)
        self.kit._remember_capture(
            area or WALKWAY,
            frame,
            x=float(pose["x"]),
            y=float(pose["y"]),
            heading_deg=float(pose["yaw_deg"]),
        )
        job.looks.append(asyncio.create_task(self.kit._describe_photo(frame, area or WALKWAY, 1)))
        self._collect_later(job, area or WALKWAY, 1)

    async def _photo_set(self, job: Job, area: str) -> None:
        from finder.motion_loop import RobotFell
        from finder.plant_live import GotoFailed

        job.phase = "photos"
        self.kit.current_area = area
        pose = self.pose() or await asyncio.to_thread(self.robot.pose)
        views = area_photos(area, float(pose["yaw_deg"]))
        for index, (x, y, heading) in enumerate(views, start=1):
            if self._interrupted(job) or job.hit:
                break
            job.walked = True
            try:
                _frame, look = await self.kit._take_view(area, x, y, heading, index)
            except (RobotFell, GotoFailed):
                raise
            except Exception as exc:
                if self._interrupted(job):
                    break
                print(f"photo {index} in {area} failed: {exc}", flush=True)
                continue
            job.looks.append(look)
            self.memory.mark_area(area, len(job.taken), len(views))
        self._collect_later(job, area, len(views))

    def _collect_later(self, job: Job, area: str, planned: int) -> None:
        """The robot is free from here on. Only the photo answers are still missing."""
        job.phase = CHECKING
        job.robot_done.set()
        asyncio.create_task(self._collect(job, area, planned))

    async def _collect(self, job: Job, area: str, planned: int) -> None:
        if job.looks:
            await asyncio.wait(job.looks, timeout=PHOTO_ANSWER_LIMIT_S)
        job.phase = "done"
        if job.ended or job.hit:
            return
        if not job.taken:
            self.post("failure", [f"no photo could be taken in {area}"])
            return
        lines = [f"photos done in {area}, {len(job.taken)} of {planned}"]
        if job.wake_when != "each":
            if job.looking_for and not self._task_finished(job):
                for photo in job.taken:
                    lines.extend(self._photo_lines(job, photo))
            else:
                lines.append("  nothing was searched for on these photos")
            lines.extend(self._thing_lines(area, job.taken))
            if any(look.status == UNSURE for photo in job.taken for look in photo.looks):
                lines.append("  unsure is not 'not found': show that photo to the user and ask him")
        self.post("photos_done", lines)

    def _task_finished(self, job: Job) -> bool:
        """The search ended meanwhile, so nobody asks any more whether the thing is here."""
        return any(row.id == job.task_id and row.status == "done" for row in self.memory.tasks)

    def _photo_lines(self, job: Job, photo: Photo) -> list[str]:
        for look in reversed(photo.looks):
            if look.request == job.looking_for:
                return photo.line(look)
        return [f"  - photo {photo.number}: no answer yet"]

    def _thing_lines(self, area: str, photos: list[Photo]) -> list[str]:
        things = self.memory.things_in(area, [photo.number for photo in photos])
        lines = [f"  objects in {area}: {things_text(things)}"] if things else []
        looks = [look for photo in photos for look in photo.looks]
        outside = dict.fromkeys(row for look in looks for row in look.outside)
        if outside:
            lines.append(f"  not in {area}, only seen from there: {'; '.join(outside)}")
        if any(row.state and not row.told for row in things):
            lines.append(
                "  one of them is not in its normal position: tell the user briefly with say if a "
                "warehouse worker would want to know"
            )
        for row in things:
            row.told = True
        return lines

    def _on_look(self, job: Job, photo: Photo, look: Look) -> None:
        if job.ended or job.hit:
            return
        if job.wake_when == "each":
            self.post(
                "photo",
                [
                    f"photo taken in {photo.area}",
                    *photo.line(look),
                    *self._thing_lines(photo.area, [photo]),
                ],
            )
        elif look.status == MATCH and job.wake_when == "found_or_done":
            job.hit = True
            lines = [f"found in {photo.area}, the remaining photos are skipped"]
            things = self._thing_lines(photo.area, [photo])
            self.post("hit", [*lines, *photo.line(look), *things])


def check_step(direction: str, meters: Any) -> tuple[float, str | None]:
    try:
        value = abs(float(meters))
    except (TypeError, ValueError):
        return 0.0, "meters must be a number"
    if direction not in {"forward", "back"}:
        return 0.0, "direction must be forward or back"
    if not MIN_STEP_M <= value <= MAX_STEP_M:
        return 0.0, f"meters must be between {MIN_STEP_M} and {MAX_STEP_M:.0f}"
    return (-value if direction == "back" else value), None
