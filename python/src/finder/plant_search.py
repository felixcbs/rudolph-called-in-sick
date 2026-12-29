"""Plant locate-and-approve search. Count and safety stay separate."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

import numpy as np

from finder.hall_map import area_names, via_on_way
from finder.plant_coverage import (
    area_model,
    cover_fraction,
    visible_cells,
)
from finder.plant_direction import (
    ignored_object_label,
    object_direction_deg,
    object_in_photographed_area,
    object_is_unresolved,
    other_areas_on_ray,
)
from finder.plant_path import approach_waypoints, path_crosses_wall_or_rack, published_path
from finder.plant_planner import (
    FakeHintModel,
    HintPort,
    PlantPlanner,
)
from finder.plant_policy import KNOWN_LABELS, PlantPolicy, label_color
from finder.plant_views import area_photos
from finder.plant_vision import (
    LookResult,
    PlantObservedObject,
    PlantVisionResult,
    enlarge_crop,
    look_as_object,
)
from finder.robot_log import MAX_LINES, robot_log_payload
from finder.speak import FakeSpeaker
from finder.vision import encode_jpeg

VISION_CALL_TIMEOUT_S = 20.0
AREA_VISION_DEADLINE_S = 25.0
MAX_PARALLEL_VISION = 4


def photos_needed(area: str) -> int:
    return max(1, len(area_photos(area, 90.0)))
PHOTO_ARRIVE_M = 0.50
SECOND_LOOK_CONFIDENCE = 0.70


class SearchRobot(Protocol):
    def drive_to_area(self, area: str) -> None: ...

    def go_to(self, x: float, y: float) -> None: ...

    def drive_to_transit(self, area: str) -> None: ...

    def turn_to(self, heading_deg: float) -> None: ...

    def capture(self) -> np.ndarray: ...

    def stop(self) -> None: ...

    def pose(self) -> dict[str, float]: ...


class SearchVision(Protocol):
    async def describe_plant(self, image_bgr: np.ndarray) -> PlantVisionResult: ...

    async def look(
        self,
        image_bgr: np.ndarray,
        request: str,
        *,
        closeup: bool = False,
    ) -> LookResult: ...


@dataclass
class SearchEvent:
    type: str
    payload: dict[str, Any]
    timestamp: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat().replace("+00:00", "Z")
    )


@dataclass
class Record:
    item: str = "blue crate with white ribbon"
    place: str = ""
    order: str = "2412"


class FakePlantRobot:
    def __init__(
        self,
        photos: dict[str, list[np.ndarray]],
        *,
        walk_s: float = 0.05,
    ) -> None:
        self.photos = photos
        self.walk_s = walk_s
        self.area: str | None = None
        self.visits: list[str] = []
        self.captures = 0
        self.last_photo_name: str | None = None
        self.stopped = 0
        self.photo_headings: list[float] = []
        self.left_viewpoint = False
        self.interrupt = False
        self.transit_visits: list[str] = []
        self.returns: list[str] = []
        self.exit_points: list[tuple[float, float]] = []
        from finder.hall_map import start_heading_deg, start_xy

        start = start_xy()
        self.x = start[0]
        self.y = start[1]
        self.heading = start_heading_deg()
        self.last_jpeg: bytes | None = None
        self.last_photo_area: str | None = None
        self.last_photo_time: str | None = None
        self.last_photo_yaw_deg: float | None = None
        self.last_photo_x: float | None = None
        self.last_photo_y: float | None = None
        self.last_photo_valid = True
        self.last_photo_reason: str | None = None
        self.z = 0.32
        self.trail: list[tuple[float, float]] = [(self.x, self.y)]

    def _go(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
        self.trail.append((x, y))

    def drive_to_area(self, area: str) -> None:
        from finder.plant_path import approach_waypoints

        self.interrupt = False
        self.area = area
        self.left_viewpoint = False
        for x, y in approach_waypoints(area, (self.x, self.y)):
            if self.interrupt:
                return
            self.go_to(x, y)
        if not self.interrupt:
            self.visits.append(area)

    def go_to(self, x: float, y: float) -> None:
        from finder.plant_walkways import walkway_path

        for px, py in walkway_path((self.x, self.y), (x, y)):
            self._go(px, py)

    def drive_to_transit(self, area: str) -> None:
        from finder.plant_path import exit_waypoints

        points = exit_waypoints(area)
        self.exit_points.extend(points)
        deadline = time.monotonic() + self.walk_s
        while time.monotonic() < deadline:
            if self.interrupt:
                return
            time.sleep(0.01)
        if not self.interrupt:
            self.left_viewpoint = True
            self.transit_visits.append(area)
            from finder.plant_path import path_to_transit

            for x, y in path_to_transit(area, (self.x, self.y))[1:]:
                self.go_to(x, y)

    def turn_to(self, heading_deg: float) -> None:
        self.heading = heading_deg
        self.photo_headings.append(heading_deg)

    def capture(self) -> np.ndarray:
        if self.area is None:
            raise RuntimeError("robot is not at an area")
        frames = self.photos[self.area]
        image = frames[self.captures % len(frames)]
        self.captures += 1
        copied = image.copy()
        self.last_jpeg = encode_jpeg(copied)
        area = (self.area or "unknown").replace(" ", "_")
        self.last_photo_name = f"{area}_{self.captures}.jpg"
        self.last_photo_area = self.area
        self.last_photo_time = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        self.last_photo_yaw_deg = float(self.heading)
        self.last_photo_x = float(self.x)
        self.last_photo_y = float(self.y)
        self.last_photo_valid = self.z > 0.30
        self.last_photo_reason = None if self.last_photo_valid else "robot was not standing"
        return copied

    def stop(self) -> None:
        self.interrupt = True
        self.stopped += 1

    def pose(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "yaw_deg": self.heading, "z": self.z}


def photos_are_independent(first: np.ndarray, second: np.ndarray) -> bool:
    if first.shape != second.shape:
        return True
    return not np.array_equal(first, second)


def heading_delta_deg(first: float, second: float) -> float:
    return abs((second - first + 180.0) % 360.0 - 180.0)


def unique_areas(areas: list[str]) -> list[str]:
    seen: list[str] = []
    for area in areas:
        if area not in seen:
            seen.append(area)
    return seen


def look_unsure(look: LookResult) -> bool:
    if not look.visible:
        return False
    if look.cut_off or look.partly_visible:
        return True
    return 0.40 <= look.confidence < 0.75


def worth_saying(phrase: str) -> bool:
    lowered = phrase.lower()
    skip = ("wall", "sign", "strip", "panel", "furniture", "floor", "rack", "ceiling")
    keep = ("crate", "gift", "barrel", "person", "santa", "lying", "tree")
    if any(word in lowered for word in skip):
        return False
    return any(word in lowered for word in keep)


def vision_line(
    index: int,
    look: LookResult | None,
    latency_s: float,
) -> tuple[str, str]:
    if look is None:
        return (
            f"Image {index}: vision failed ({latency_s:.1f} s)",
            f"Bild {index}: Erkennung fehlgeschlagen ({latency_s:.1f} s)",
        )
    sure = f"{look.confidence * 100:.0f} %"
    why = look.why or ("visible" if look.visible else "not visible")
    if look.visible:
        return (
            f"Image {index}: visible, {sure}, {why} ({latency_s:.1f} s)",
            f"Bild {index}: sichtbar, {sure}, {why} ({latency_s:.1f} s)",
        )
    extra = ""
    extra_de = ""
    if look.also:
        extra = "; also " + ", ".join(look.also)
        extra_de = "; ausserdem " + ", ".join(look.also)
    return (
        f"Image {index}: not visible, {sure}, {why}{extra} ({latency_s:.1f} s)",
        f"Bild {index}: nicht sichtbar, {sure}, {why}{extra_de} ({latency_s:.1f} s)",
    )


def ribbon_readable(obj: PlantObservedObject) -> bool:
    return label_color(obj.ribbon) not in {"none", "unclear", ""}


def crate_cut_off(obj: PlantObservedObject) -> bool:
    return bool(obj.cut_off) or obj.image_x <= 0.08 or obj.image_x >= 0.92


def color_readable(obj: PlantObservedObject) -> bool:
    return label_color(obj.box_color) not in {"none", "unclear", ""}


def crate_is_furniture(obj: PlantObservedObject) -> bool:
    if obj.type != "crate" or ribbon_readable(obj):
        return False
    color = label_color(obj.box_color)
    if color in {"gray", "grey", "brown", "black"}:
        return True
    return "gray" in color or "grey" in color or "brown" in color or color.startswith("dark")


def crate_is_unclear(obj: PlantObservedObject) -> bool:
    if obj.type != "crate" or crate_is_furniture(obj):
        return False
    color = label_color(obj.box_color)
    if color not in {"blue", "unclear", "none", ""}:
        return False
    if color in {"unclear", "none", ""} or label_color(obj.ribbon) == "unclear":
        return True
    hidden = bool(obj.partly_hidden) or crate_cut_off(obj)
    return hidden and not (color_readable(obj) and ribbon_readable(obj))


def crate_is_clear(obj: PlantObservedObject) -> bool:
    return (
        obj.type == "crate"
        and obj.confidence >= 0.70
        and ribbon_readable(obj)
        and color_readable(obj)
        and not crate_is_unclear(obj)
    )


def should_log_ignored(obj: PlantObservedObject) -> bool:
    if obj.type != "crate" or crate_is_furniture(obj):
        return False
    ribbon = label_color(obj.ribbon)
    return ribbon_readable(obj) or ribbon == "unclear"


SWAPPED_LABELS = {(ribbon, box) for box, ribbon in KNOWN_LABELS}


def known_label_colors(obj: PlantObservedObject) -> bool:
    return (label_color(obj.box_color), label_color(obj.ribbon)) in KNOWN_LABELS


def swapped_label_colors(obj: PlantObservedObject) -> bool:
    return (label_color(obj.box_color), label_color(obj.ribbon)) in SWAPPED_LABELS


def needs_second_look(obj: PlantObservedObject) -> bool:
    if swapped_label_colors(obj):
        return True
    small = bool(obj.partly_hidden) or bool(obj.cut_off) or obj.confidence < SECOND_LOOK_CONFIDENCE
    if known_label_colors(obj) and (obj.type != "crate" or small):
        return True
    if obj.type != "crate":
        return False
    if label_color(obj.ribbon) == "unclear":
        return True
    return obj.confidence < SECOND_LOOK_CONFIDENCE


def _object_key(obj: PlantObservedObject) -> tuple[str, str, str, str]:
    if obj.type == "barrel":
        return ("barrel", "none", "none", str(obj.barrel_state or "none"))
    return (
        str(obj.type),
        label_color(obj.box_color),
        label_color(obj.ribbon),
        "none",
    )


def clarify_crate(obj: PlantObservedObject) -> PlantObservedObject:
    if obj.type != "crate" or crate_is_furniture(obj):
        return obj
    hidden = bool(obj.partly_hidden) or crate_cut_off(obj)
    if hidden and not (color_readable(obj) and ribbon_readable(obj)):
        color = label_color(obj.box_color)
        if color in {"blue", "unclear", "none", ""}:
            return obj.model_copy(update={"box_color": "unclear", "ribbon": "unclear"})
    return obj


def clarify_result(result: PlantVisionResult) -> PlantVisionResult:
    return PlantVisionResult(objects=[clarify_crate(obj) for obj in result.objects])


def filter_result_for_photo(
    result: PlantVisionResult,
    *,
    area: str,
    x: float,
    y: float,
    heading_deg: float,
) -> tuple[PlantVisionResult, list[str]]:
    clarified = clarify_result(result)
    kept: list[PlantObservedObject] = []
    ignored: list[str] = []
    unresolved: list[PlantObservedObject] = []
    for obj in clarified.objects:
        if object_is_unresolved(obj, x=x, y=y, heading_deg=heading_deg, area=area):
            unresolved.append(obj)
            continue
        if not object_in_photographed_area(
            obj, x=x, y=y, heading_deg=heading_deg, area=area
        ):
            if should_log_ignored(obj):
                ignored.append(
                    f"{ignored_object_label(obj)} is outside {area}, ignored"
                )
            continue
        if crate_is_furniture(obj):
            continue
        kept.append(obj)
    result = PlantVisionResult(objects=kept)
    result_ignored = ignored
    filter_result_for_photo.unresolved = unresolved  # type: ignore[attr-defined]
    return result, result_ignored


async def look_with_retry(
    vision: Any,
    image: np.ndarray,
    request: str,
    *,
    closeup: bool = False,
    timeout_s: float = VISION_CALL_TIMEOUT_S,
    log: list[dict[str, Any]] | None = None,
    photo: str = "",
) -> LookResult | None:
    look = getattr(vision, "look", None)
    for attempt in (1, 2, 3):
        started = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        t0 = time.perf_counter()
        row: dict[str, Any] = {
            "photo": photo,
            "start": started,
            "end": None,
            "http_status": None,
            "exception": None,
            "timeout": False,
            "retry": attempt > 1,
            "raw": None,
            "ok": False,
            "latency_s": None,
        }
        try:
            if callable(look):
                result = await asyncio.wait_for(
                    look(image, request, closeup=closeup),
                    timeout=timeout_s,
                )
            else:
                described = await asyncio.wait_for(
                    vision.describe_plant(image),
                    timeout=timeout_s,
                )
                obj = described.objects[0] if described.objects else None
                result = LookResult(
                    visible=bool(described.objects),
                    confidence=0.0 if obj is None else obj.confidence,
                    image_x=0.5 if obj is None else obj.image_x,
                    image_y=0.5 if obj is None else obj.image_y,
                    why=request if described.objects else "not visible",
                )
            row["ok"] = True
            row["http_status"] = 200
            return result
        except TimeoutError:
            row["timeout"] = True
            row["exception"] = "TimeoutError: vision call exceeded timeout"
        except asyncio.CancelledError:
            row["exception"] = "CancelledError: vision call cancelled"
            raise
        except Exception as exc:
            message = str(exc)
            row["exception"] = f"{type(exc).__name__}: {message[:200]}"
            raw = getattr(exc, "raw", None)
            if isinstance(raw, str):
                row["raw"] = raw
            row["timeout"] = "timed out" in message.lower()
        finally:
            row["end"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
            row["latency_s"] = round(time.perf_counter() - t0, 3)
            if log is not None:
                log.append(row)
    return None


def sighting_xy(
    item: dict[str, Any], look: LookResult, area: str
) -> tuple[float, float] | None:
    """Estimated place of a sighting, from the robot's own photo only."""
    import math

    from finder.plant_scene import AREAS

    if look.cut_off or look.partly_visible or look.confidence < 0.75:
        return None
    heading = math.radians(object_direction_deg(float(item["heading_deg"]), look.image_x))
    distance = max(0.8, min(4.0, 0.7 + (1.0 - float(look.image_y)) * 3.2))
    x = float(item["x"]) + distance * math.cos(heading)
    y = float(item["y"]) + distance * math.sin(heading)
    bounds = AREAS.get(area)
    if bounds is None:
        return None
    if not (bounds["min_x"] <= x <= bounds["max_x"] and bounds["min_y"] <= y <= bounds["max_y"]):
        return None
    return (x, y)


class PlantSearch:
    def __init__(
        self,
        robot: SearchRobot,
        vision: SearchVision,
        hint_model: HintPort | None = None,
        *,
        approve: bool | None = True,
        approval_mode: str = "simulated",
        search_areas: list[str] | None = None,
        wait_for_approval: Any | None = None,
        open_approval: Any | None = None,
        wait_for_confirm: Any | None = None,
        wait_for_vision_retry: Any | None = None,
        event_hook: Any | None = None,
        language: str = "en",
        map_hook: Any | None = None,
        target: tuple[str, str] | None = None,
        record: Record | None = None,
        request: str = "",
        speaker: Any | None = None,
    ) -> None:
        self.robot = robot
        self.vision = vision
        self.hint_model = hint_model or FakeHintModel()
        self.target = target
        self.request = request
        self.area_order: list[str] = []
        self.seen_area: str | None = None
        self.seen_heading: float | None = None
        self.needs_record = True
        self.memory: Any | None = None
        self.finding_labels: dict[str, str] = {}
        self.finding_xy: dict[str, tuple[float, float] | None] = {}
        self.speaker = speaker or FakeSpeaker()
        self.paused = False
        self._resume = asyncio.Event()
        self._resume.set()
        self._parked = asyncio.Event()
        self.inspecting = False
        self._hold_visit = False
        self.approve = approve
        self.approval_mode = approval_mode
        self.search_areas = search_areas or list(area_names())
        self.wait_for_approval = wait_for_approval
        self.open_approval = open_approval
        self.wait_for_confirm = wait_for_confirm
        self.wait_for_vision_retry = wait_for_vision_retry
        self.robot_log_lines = 0
        self._view_vision_started: float | None = None
        self._barrel_vision_started: float | None = None
        self.camera_photos: list[dict[str, Any]] = []
        self.decision_announced = False
        self.approval_task: asyncio.Task[str] | None = None
        self.event_hook = event_hook
        self.vision_log: list[dict[str, Any]] = []
        self._vision_slots = asyncio.Semaphore(MAX_PARALLEL_VISION)
        self.vision_blocked = False
        self.cancelled = False
        self.last_photo_at = 0.0
        self.current_area: str | None = None
        self.empty_areas: list[str] = []
        self.similar_areas: list[str] = []
        self.found_areas: list[str] = []
        self.ruled_out_areas: list[str] = []
        self.finding_areas: list[str] = []
        self._last_pose_sample = 0.0
        self._trail_index = 0
        self.language = language
        self.map_hook = map_hook
        self.driven: list[tuple[float, float]] = []
        self.findings: list[str] = []
        self.current_plan: list[str] = []
        self.policy = PlantPolicy()
        self.record = record or Record()
        if not self.record.place and self.record.order:
            from finder.stock import find_record, recorded_place

            stock_place = recorded_place(find_record(order=self.record.order))
            if stock_place:
                self.record.place = stock_place
        self.planner = PlantPlanner(recorded_place=self.record.place or "")
        self.events: list[SearchEvent] = []
        self.observations: list[dict[str, Any]] = []
        self.inspected: list[str] = []
        self.not_checked: list[str] = []
        self.not_needed: list[str] = []
        self.candidate: dict[str, Any] | None = None
        self.plan_ready = False
        self.mission_done = False
        self.next_area: str | None = None
        self.path_kind = "none"
        self.finding_keys: set[str] = set()
        self.path_log: list[list[tuple[float, float]]] = []
        self.photo_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        self.photo_evidence: list[dict[str, Any]] = []
        self.unresolved: list[dict[str, Any]] = []
        self.force_next: str | None = None
        self.hint_given = False
        self.seen_cells: dict[str, list[tuple[float, float]]] = {}
        self.area_coverage: dict[str, float] = {}
        self.area_labels: dict[str, str] = {}
        self._area_seen: dict[str, Any] = {}
        self._photo_index = 0
        self.vision_started_before_walk = 0
        self.area_timings: dict[str, dict[str, float]] = {}
        self.timings = {
            "driving_s": 0.0,
            "photos_s": 0.0,
            "vision_s": 0.0,
            "vision_wait_s": 0.0,
            "llm_s": 0.0,
            "waiting_s": 0.0,
            "count_s": 0.0,
            "safety_s": 0.0,
            "count_distance_m": 0.0,
            "safety_distance_m": 0.0,
            "total_s": 0.0,
        }

    async def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        event = SearchEvent(event_type, payload)
        self.events.append(event)
        if self.event_hook is not None:
            await self.event_hook(event_type, payload)

    def say(self, english: str, german: str) -> str:
        return german if self.language == "de" else english

    def _known_pose(self) -> dict[str, float]:
        """Newest pose without waiting, so it is safe on the event loop."""
        reader = getattr(self.robot, "last_pose", None)
        pose = reader() if callable(reader) else None
        return pose if pose is not None else self.robot.pose()

    def _pose_xy(self) -> tuple[float, float]:
        pose = self._known_pose()
        return (float(pose["x"]), float(pose["y"]))

    def _plan(
        self,
        inspected: list[str],
        *,
        force_recorded_first: bool = False,
    ):
        return self.planner.plan(
            inspected,
            start=self._pose_xy(),
            force_recorded_first=force_recorded_first,
        )

    def _next_area(self) -> str | None:
        plan = self._plan(self.inspected + self.not_checked)
        remaining = [area for area in plan.order if area in self.search_areas]
        return remaining[0] if remaining else None

    def planned_path_points(self) -> list[tuple[float, float]]:
        pose = self._known_pose()
        xy = (float(pose["x"]), float(pose["y"]))
        path = published_path(
            xy,
            path_kind=self.path_kind,
            current_area=self.current_area,
            next_area=self.next_area,
        )
        if path and path_crosses_wall_or_rack(path) is not None:
            return path[:1]
        return path

    async def log_robot(
        self,
        source: str,
        english: str,
        german: str,
        values: dict[str, Any] | None = None,
        *,
        error: bool = False,
    ) -> None:
        if self.robot_log_lines >= MAX_LINES and not error:
            return
        self.robot_log_lines += 1
        await self.emit("robot_log", robot_log_payload(source, english, german, values))

    async def set_status(self, english: str, german: str) -> None:
        await self.emit("activity", {"text": self.say(english, german)})

    async def _say_facts(self, facts: dict[str, Any]) -> str:
        return await self.speaker.say(facts, self.language)

    def _look_object(self, look: LookResult) -> PlantObservedObject:
        return look_as_object(look)

    def _area_sighting(self, area: str) -> tuple[dict[str, Any], LookResult] | None:
        best: tuple[dict[str, Any], LookResult] | None = None
        for item in self.photo_evidence:
            if item.get("area") != area:
                continue
            look = item.get("look")
            if not isinstance(look, LookResult) or not look.visible:
                continue
            obj = self._look_object(look)
            if object_is_unresolved(
                obj,
                x=float(item["x"]),
                y=float(item["y"]),
                heading_deg=float(item["heading_deg"]),
                area=area,
            ):
                continue
            if not object_in_photographed_area(
                obj,
                x=float(item["x"]),
                y=float(item["y"]),
                heading_deg=float(item["heading_deg"]),
                area=area,
            ):
                continue
            if best is None or look.confidence > best[1].confidence:
                best = (item, look)
        return best

    def _estimate_finding_xy(self, area: str) -> tuple[float, float] | None:
        sighting = self._area_sighting(area)
        if sighting is None:
            return None
        return sighting_xy(sighting[0], sighting[1], area)

    async def wait_if_paused(self) -> None:
        while self.paused and not self.cancelled:
            self._parked.set()
            await self._resume.wait()

    def interrupted(self) -> bool:
        return bool(self.paused or getattr(self.robot, "interrupt", False))

    async def _after_area_decision(self) -> None:
        plan = self._plan(self.inspected + self.not_checked)
        self.current_plan = [area for area in plan.order if area in self.search_areas]
        self.next_area = self.current_plan[0] if self.current_plan else None
        self.path_kind = "area" if self.next_area else "none"
        await self._search_update(self.current_area or "")

    async def _publish_crate_finding(self, area: str) -> None:
        from finder.speak import thing_name

        text = await self._say_facts(
            {
                "kind": "found",
                "request": self.request,
                "thing": thing_name(self.request),
                "area": area,
            }
        )
        if area not in self.finding_areas:
            self.finding_areas.append(area)
        from finder.speak import thing_name

        self.finding_labels[area] = thing_name(self.request)
        self.finding_xy[area] = self._estimate_finding_xy(area)
        if text not in self.findings:
            self.findings.append(text)
        sighting = self._area_sighting(area)
        if sighting is None:
            return
        item, look = sighting
        photo_url = None
        if self.map_hook is not None:
            photo_url = await self.map_hook("area_photo", area, item["jpeg"])
        await self.emit(
            "finding",
            {
                "task": "locate",
                "area": area,
                "text": text,
                "sentence": text,
                "time": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "photo_url": photo_url,
                "photo_name": item["name"],
                "object": self._look_object(look).model_dump(),
                "confidence": look.confidence,
            },
        )

    def _remember_capture(
        self,
        area: str,
        frame: np.ndarray,
        *,
        x: float,
        y: float,
        heading_deg: float,
    ) -> None:
        name = getattr(self.robot, "last_photo_name", None)
        if not name:
            captures = int(getattr(self.robot, "captures", 0) or 0)
            name = f"{area.replace(' ', '_')}_{captures}.jpg"
        jpeg = getattr(self.robot, "last_jpeg", None) or encode_jpeg(frame)
        self.photo_evidence.append(
            {
                "name": name,
                "area": area,
                "frame": frame,
                "jpeg": jpeg,
                "result": None,
                "x": float(x),
                "y": float(y),
                "heading_deg": float(heading_deg),
                "ignored": [],
            }
        )

    def _bind_results(
        self,
        photos: list[np.ndarray],
        results: list[PlantVisionResult | None],
    ) -> None:
        unused = [item for item in self.photo_evidence if item["result"] is None]
        for photo, result in zip(photos, results, strict=False):
            for item in unused:
                if item["frame"] is photo or np.array_equal(item["frame"], photo):
                    if result is None:
                        item["result"] = None
                    else:
                        filtered, ignored = filter_result_for_photo(
                            result,
                            area=str(item["area"]),
                            x=float(item["x"]),
                            y=float(item["y"]),
                            heading_deg=float(item["heading_deg"]),
                        )
                        item["result"] = filtered
                        item["ignored"] = ignored
                        item["unresolved"] = list(
                            getattr(filter_result_for_photo, "unresolved", []) or []
                        )
                    unused.remove(item)
                    break

    def _area_results(self, area: str, photos: list[np.ndarray]) -> list[PlantVisionResult]:
        parsed: list[PlantVisionResult] = []
        for photo in photos:
            for item in self.photo_evidence:
                if item["area"] != area or item["result"] is None:
                    continue
                if item["frame"] is photo or np.array_equal(item["frame"], photo):
                    parsed.append(item["result"])
                    break
        return parsed

    def _choose_photo(
        self,
        area: str,
        match: dict[str, str] | None,
        *,
        empty: bool = False,
    ) -> tuple[dict[str, Any], PlantObservedObject | None] | None:
        sighting = self._area_sighting(area)
        if sighting is not None:
            item, look = sighting
            return item, self._look_object(look)
        if empty:
            for item in self.photo_evidence:
                if item["area"] == area:
                    return item, None
        return None

    async def run(self, text: str, hints: list[str]) -> dict[str, Any]:
        started = time.monotonic()
        try:
            await self.wait_if_paused()
            self.request = (self.request or text).strip()
            llm_started = time.monotonic()
            hint = await self.hint_model.weights(self.request, hints)
            self.timings["llm_s"] += time.monotonic() - llm_started
            hint_text = " ".join(part.strip() for part in hints if str(part).strip())
            self.hint_given = bool(hint_text)
            if self.hint_given:
                self.planner.apply_hint(hint.weights)
            else:
                await self.log_robot(
                    "PLAN",
                    "No hint was given.",
                    "Es wurde kein Hinweis gegeben.",
                    {"hint": None},
                )
            plan = self._plan([], force_recorded_first=bool(self.record.place))
            if self.area_order:
                ordered = [area for area in self.area_order if area in self.search_areas]
                for area in plan.order:
                    if area in self.search_areas and area not in ordered:
                        ordered.append(area)
                plan.order = ordered
            else:
                plan.order = [area for area in plan.order if area in self.search_areas]
            self.current_plan = list(plan.order)
            self.plan_ready = True
            self.next_area = plan.order[0] if plan.order else None
            self.path_kind = "area" if self.next_area else "none"
            await self._search_update(self.next_area or "")
            initial_reason = (
                "Der eingetragene Platz wird zuerst geprueft."
                if self.language == "de"
                else plan.reason
            )
            await self.emit(
                "plan_updated",
                {
                    "ordered_areas": plan.order,
                    "priority": plan.priorities,
                    "expected_time_s": plan.expected_time_s,
                    "reason": initial_reason,
                    "what_changed": "initial plan",
                },
            )
            await self.set_status(
                f"Searching: {self.request}",
                f"Suche: {self.request}",
            )
            if self.memory is None:
                source = "stock" if self.record.place else "none"
                from finder.speak import thing_name

                start_text = await self._say_facts(
                    {
                        "kind": "start",
                        "request": self.request,
                        "thing": thing_name(self.request),
                        "stock_order": self.record.order or None,
                        "place": self.record.place or None,
                        "area_order": list(plan.order),
                        "source": source,
                    }
                )
                await self.emit(
                    "chat_message",
                    {"speaker": "Jarvis", "text": start_text},
                )
            revisited: set[str] = set()
            while True:
                await self.wait_if_paused()
                remaining = [
                    area
                    for area in plan.order
                    if area not in self.inspected and area not in self.not_checked
                ]
                if not remaining:
                    if self.candidate is None:
                        again = [
                            area
                            for area in self.not_checked
                            if area not in revisited
                            and str(self.area_labels.get(area) or "").startswith("not fully checked")
                        ]
                        if again:
                            area = again[0]
                            revisited.add(area)
                            self.not_checked = [item for item in self.not_checked if item != area]
                            await self._visit(area)
                            if self.vision_blocked or self.cancelled or self.candidate is not None:
                                break
                            plan = self._plan(self.inspected + self.not_checked)
                            plan.order = [item for item in plan.order if item in self.search_areas]
                            continue
                    break
                area = remaining[0]
                forced = False
                if self.force_next and self.force_next not in self.inspected:
                    area = self.force_next
                    self.force_next = None
                    forced = True
                via = None if forced else via_on_way(self.current_area, area, self.inspected)
                if via and via in self.search_areas:
                    await self.log_robot(
                        "PLAN",
                        f"Checking {via} first, it is on the way to {area}",
                        f"Pruefe zuerst {via}, es liegt auf dem Weg nach {area}",
                        {"via": via, "goal": area},
                    )
                    area = via
                await self._visit(area)
                if self.vision_blocked or self.cancelled:
                    break
                if self.candidate is not None:
                    for leftover in area_names():
                        if leftover not in self.inspected and leftover not in self.not_checked:
                            self.not_checked.append(leftover)
                            if leftover not in self.not_needed:
                                self.not_needed.append(leftover)
                    self.next_area = None
                    self.path_kind = "none"
                    break
                plan = self._plan(self.inspected + self.not_checked)
                plan.order = [item for item in plan.order if item in self.search_areas]
                self.current_plan = list(plan.order)
                self.next_area = plan.order[0] if plan.order else None
                self.path_kind = "area" if self.next_area else "none"
                from finder.plant_planner import readable_reason

                pose = await asyncio.to_thread(self.robot.pose)
                reason = readable_reason(
                    plan.order,
                    plan.priorities,
                    (pose["x"], pose["y"]),
                    self.inspected,
                    language=self.language,
                    similar=self.similar_areas,
                    empty=self.empty_areas,
                )
                await self.emit(
                    "plan_updated",
                    {
                        "ordered_areas": plan.order,
                        "priority": plan.priorities,
                        "expected_time_s": plan.expected_time_s,
                        "reason": reason,
                        "what_changed": f"replanned after {area}",
                    },
                )
            if self.candidate is None and self.inspected and not self.vision_blocked:
                checked = unique_areas(self.inspected)
                from finder.speak import thing_name

                missing = await self._say_facts(
                    {
                        "kind": "missing",
                        "request": self.request,
                        "thing": thing_name(self.request),
                        "checked": checked,
                    }
                )
                await self.emit("chat_message", {"speaker": "Jarvis", "text": missing})
                await self.emit(
                    "finding",
                    {
                        "task": "locate",
                        "area": None,
                        "text": missing,
                        "confidence": None,
                    },
                )
            elif self.candidate is None and not self.inspected:
                await self.emit(
                    "finding",
                    {
                        "task": "locate",
                        "area": None,
                        "text": self.say(
                            "No area was checked.",
                            "Kein Bereich wurde geprueft.",
                        ),
                        "confidence": None,
                    },
                )
            self.timings["total_s"] = time.monotonic() - started
            self.mission_done = True
            self.next_area = None
            self.path_kind = "none"
            for leftover in area_names():
                if leftover not in self.inspected and leftover not in self.not_needed:
                    if leftover in self.not_checked:
                        continue
                    self.not_needed.append(leftover)
            await self._search_update(self.current_area or "")
            return self.summary()
        finally:
            await asyncio.to_thread(self.robot.stop)
            if self.timings["total_s"] == 0.0:
                self.timings["total_s"] = time.monotonic() - started

    async def _visit(self, area: str) -> None:
        area_started = time.monotonic()
        standing_s = 0.0
        walking_s = 0.0
        vision_s = 0.0
        overlap_s = 0.0
        drive_started = time.monotonic()
        await self.set_status(f"Walking to {area}", f"Fahre nach {area}")
        self.current_area = area
        self.next_area = area
        self.path_kind = "area"
        pose_before = await asyncio.to_thread(self.robot.pose)
        waypoints = approach_waypoints(area, (pose_before["x"], pose_before["y"]))
        route_m = 0.0
        cursor = (pose_before["x"], pose_before["y"])
        for point in waypoints:
            route_m += ((point[0] - cursor[0]) ** 2 + (point[1] - cursor[1]) ** 2) ** 0.5
            cursor = point
        waypoint_word = "waypoint" if len(waypoints) == 1 else "waypoints"
        point_word = "Punkt" if len(waypoints) == 1 else "Punkte"
        await self.log_robot(
            "NAV",
            f"Route to {area}: {route_m:.1f} m, {len(waypoints)} {waypoint_word}",
            f"Weg nach {area}: {route_m:.1f} m, {len(waypoints)} {point_word}",
            {"area": area, "distance_m": round(route_m, 2), "waypoints": len(waypoints)},
        )
        try:
            await self.wait_if_paused()
            await self._run_robot(self.robot.drive_to_area, area)
            if self.interrupted():
                await self.wait_if_paused()
                await self._run_robot(self.robot.drive_to_area, area)
        except Exception as exc:
            from finder.motion_loop import RobotFell
            from finder.plant_live import GotoFailed

            if isinstance(exc, (RobotFell, GotoFailed)):
                raise
            await self.log_robot(
                "NAV",
                f"Route to {area} blocked, skipping this area",
                f"Weg nach {area} blockiert, Bereich ausgelassen",
                {"area": area, "error": type(exc).__name__},
                error=True,
            )
            self.not_checked.append(area)
            await self._search_update(area)
            return
        self._absorb_trail()
        for event in list(getattr(self.robot, "missed_waypoints", []) or []):
            await self.log_robot(
                "NAV",
                (
                    f"Waypoint ({float(event.get('target_x', 0.0)):.2f}, "
                    f"{float(event.get('target_y', 0.0)):.2f}) not reached, continuing"
                ),
                (
                    f"Wegpunkt ({float(event.get('target_x', 0.0)):.2f}, "
                    f"{float(event.get('target_y', 0.0)):.2f}) nicht erreicht, weiter"
                ),
                event,
                error=True,
            )
        if hasattr(self.robot, "missed_waypoints"):
            self.robot.missed_waypoints = []
        pose = await asyncio.to_thread(self.robot.pose)
        self._record_pose(pose)
        from finder.plant_views import area_entry

        goal = area_entry(area)
        deviation = ((pose["x"] - goal[0]) ** 2 + (pose["y"] - goal[1]) ** 2) ** 0.5
        await self.log_robot(
            "NAV",
            f"Position reached, deviation {deviation:.2f} m",
            f"Position erreicht, Abweichung {deviation:.2f} m",
            {"area": area, "deviation_m": round(deviation, 3)},
        )
        drive_s = time.monotonic() - drive_started
        walking_s += drive_s
        self.timings["driving_s"] += drive_s
        stand_started = time.monotonic()
        await self.set_status(f"Taking photos in {area}", f"Fotos in {area}")
        if self.seen_area == area and self.seen_heading is not None:
            await self._run_robot(self.robot.turn_to, float(self.seen_heading))
            frame = await self._run_robot(self.robot.capture)
            if frame is not None:
                pose = await asyncio.to_thread(self.robot.pose)
                self._remember_capture(
                    area,
                    frame,
                    x=float(pose["x"]),
                    y=float(pose["y"]),
                    heading_deg=float(pose.get("yaw_deg") or self.seen_heading),
                )
                await self._publish_camera(area)
                look = await look_with_retry(
                    self.vision,
                    frame,
                    self.request,
                    timeout_s=VISION_CALL_TIMEOUT_S,
                    log=self.vision_log,
                    photo=f"{area.replace(' ', '_')}_seen",
                )
                if look is not None:
                    self.photo_evidence[-1]["look"] = look
                    self.photo_evidence[-1]["result"] = PlantVisionResult(
                        objects=[self._look_object(look)] if look.visible else []
                    )
                    self._remember_memory_photos()
        photos, tasks = await self._photograph_area(area)
        if self.interrupted():
            await self.wait_if_paused()
            photos, tasks = await self._photograph_area(area)
        standing_s += time.monotonic() - stand_started
        self.path_kind = "transit"
        self.next_area = None

        async def _leave() -> None:
            try:
                await self._run_robot(self.robot.drive_to_transit, area)
            except Exception as exc:
                from finder.motion_loop import RobotFell
                from finder.plant_live import GotoFailed

                if isinstance(exc, (RobotFell, GotoFailed)):
                    raise
                await self.log_robot(
                    "NAV",
                    f"Exit from {area} blocked, continuing",
                    f"Ausgang aus {area} blockiert, weiter",
                    {"area": area, "error": type(exc).__name__},
                    error=True,
                )

        await self.set_status("Checking the photos", "Fotos werden geprueft")
        vision_started = time.monotonic()
        wait_started = time.monotonic()
        pending = any(not task.done() for task in tasks)
        results = await self._gather_vision(tasks, self.last_photo_at)
        if self.interrupted():
            await self.wait_if_paused()
            photos, tasks = await self._photograph_area(area)
            results = await self._gather_vision(tasks, self.last_photo_at)
        vision_wait_s = (time.monotonic() - wait_started) if pending else 0.0
        self.timings["vision_wait_s"] += vision_wait_s
        walk_started = time.monotonic()
        self._bind_results(photos, results)
        self._remember_memory_photos()
        sighting_preview = self._area_sighting(area)
        stay_for_better_photo = bool(
            sighting_preview is not None and look_unsure(sighting_preview[1])
        )
        walk_task: asyncio.Task[None] | None = None
        if not stay_for_better_photo:
            walk_task = asyncio.create_task(_leave())
            await walk_task
        vision_s += time.monotonic() - vision_started
        if any(result is None for result in results):
            await self.log_robot(
                "VISION",
                "A photo has no valid answer, using the other photos",
                "Ein Foto hat keine gueltige Antwort, die anderen Fotos werden verwendet",
                {"area": area},
                error=True,
            )
        parsed = self._area_results(area, photos)
        photos_taken = len(photos)
        photos_evaluated = len(parsed)
        needed = photos_needed(area)
        self.area_labels[area] = f"{photos_taken} of {needed} photos"
        fully_checked = photos_taken >= needed and photos_evaluated >= needed
        if fully_checked:
            await self._resolve_unresolved(area, parsed)
        if self.candidate is not None:
            return
        sighting = self._area_sighting(area)
        confirmed = False
        if sighting is not None:
            item, look = sighting
            if look_unsure(look) and not look.confirmed:
                item, look = await self._better_photo(area, item, look)
                sighting = (item, look)
            if look.visible and look_unsure(look) and not look.confirmed:
                answer = await self._ask_unsure(area, item, look)
                if answer in {"yes", "ja"}:
                    look.confirmed = True
                    look.visible = True
                    confirmed = True
                else:
                    look.visible = False
                    confirmed = False
            elif look.visible:
                confirmed = await self._confirm_sighting(area, item, look)
        if confirmed:
            self.area_labels[area] = f"{photos_taken} of {needed} photos"
            await self.log_robot(
                "MATCH",
                f"confirmed sighting for {self.request}",
                f"bestaetigte Sichtung fuer {self.request}",
                {"request": self.request, "order": self.record.order},
            )
            await self._propose(area, parsed)
            if walk_task is None:
                walk_task = asyncio.create_task(_leave())
            if self.needs_record:
                decide_task = asyncio.create_task(self._decide_proposal(area))
                await walk_task
                await decide_task
            else:
                await walk_task
            walk_s = time.monotonic() - walk_started
            walking_s += walk_s
            overlap_s += min(vision_s, walk_s)
            self.timings["driving_s"] += walk_s
            self.area_timings[area] = {
                "standing_s": round(standing_s, 2),
                "walking_s": round(walking_s, 2),
                "vision_s": round(vision_s, 2),
                "vision_overlap_s": round(overlap_s, 2),
                "total_s": round(time.monotonic() - area_started, 2),
            }
            self.path_kind = "none"
            await self._search_update(area)
            return
        self._store_observation(area, photos, parsed)
        if not fully_checked:
            self.not_checked.append(area)
            self.area_labels[area] = f"not fully checked, {photos_taken} of {needed} photos"
            text_en = f"{area.capitalize()} is not fully checked, {photos_taken} of {needed} photos."
            text_de = f"{area} ist nicht vollstaendig geprueft, {photos_taken} von {needed} Fotos."
            await self.log_robot("PLAN", text_en, text_de, {"area": area, "photos": photos_taken})
            await self.emit("chat_message", {"speaker": "Jarvis", "text": self.say(text_en, text_de)})
            await self._after_area_decision()
            if walk_task is None:
                walk_task = asyncio.create_task(_leave())
            await walk_task
            return
        self.inspected.append(area)
        next_area = self._next_area()
        also: list[str] = []
        for item in self.photo_evidence:
            if item.get("area") != area:
                continue
            look = item.get("look")
            if isinstance(look, LookResult):
                for phrase in look.also:
                    if phrase not in also and worth_saying(phrase):
                        also.append(phrase)
        from finder.speak import thing_name

        visit_text = await self._say_facts(
            {
                "kind": "visit",
                "request": self.request,
                "thing": thing_name(self.request),
                "area": area,
                "also": [],
            }
        )
        if not also:
            self.planner.mark_empty(area)
            self.empty_areas.append(area)
        await self.log_robot(
            "PLAN",
            f"{area} checked, next: {next_area or 'none'}",
            f"{area} geprueft, weiter: {next_area or 'keiner'}",
            {"area": area, "next": next_area},
        )
        await self.emit("chat_message", {"speaker": "Jarvis", "text": visit_text})
        await self._after_area_decision()
        if walk_task is None:
            walk_task = asyncio.create_task(_leave())
        await walk_task
        walk_s = time.monotonic() - walk_started
        walking_s += walk_s
        overlap_s += min(vision_s, walk_s)
        self.timings["driving_s"] += walk_s
        self.area_timings[area] = {
            "standing_s": round(standing_s, 2),
            "walking_s": round(walking_s, 2),
            "vision_s": round(vision_s, 2),
            "vision_overlap_s": round(overlap_s, 2),
            "total_s": round(time.monotonic() - area_started, 2),
        }

    async def _publish_camera(self, area: str) -> None:
        jpeg = getattr(self.robot, "last_jpeg", None)
        photo_area = getattr(self.robot, "last_photo_area", None) or area
        photo_time = getattr(self.robot, "last_photo_time", None) or datetime.now(
            UTC
        ).isoformat().replace("+00:00", "Z")
        url = None
        if self.map_hook is not None and jpeg:
            url = await self.map_hook("camera", photo_area, jpeg)
        self.camera_photos.append(
            {
                "url": url,
                "area": photo_area,
                "time": photo_time,
                "name": getattr(self.robot, "last_photo_name", None),
            }
        )

    def _coverage_points(self, area: str, seen) -> list[tuple[float, float]]:
        model = area_model(area)
        points: list[tuple[float, float]] = []
        for iy, y in enumerate(model.ys):
            for ix, x in enumerate(model.xs):
                if seen[iy, ix]:
                    points.append((float(x), float(y)))
        return points

    def _remember_coverage(self, area: str, seen, coverage: float) -> None:
        self._area_seen[area] = seen
        self.seen_cells[area] = self._coverage_points(area, seen)
        self.area_coverage[area] = coverage

    async def _take_view(
        self,
        area: str,
        x: float,
        y: float,
        heading: float,
        index: int,
    ) -> tuple[np.ndarray, asyncio.Task[PlantVisionResult | None]]:
        if (self.paused and not self.inspecting) or getattr(self.robot, "interrupt", False):
            raise RuntimeError("photo set interrupted")
        pose = await asyncio.to_thread(self.robot.pose)
        distance = ((pose["x"] - x) ** 2 + (pose["y"] - y) ** 2) ** 0.5
        if distance > PHOTO_ARRIVE_M:
            try:
                await self._run_robot(self.robot.go_to, x, y)
            except Exception as exc:
                from finder.motion_loop import RobotFell
                from finder.plant_live import GotoFailed

                if isinstance(exc, (RobotFell, GotoFailed)):
                    raise
                await self.log_robot(
                    "NAV",
                    f"Photo position ({x:.2f}, {y:.2f}) not reached, continuing",
                    f"Fotoposition ({x:.2f}, {y:.2f}) nicht erreicht, weiter",
                    {"area": area, "error": type(exc).__name__},
                    error=True,
                )
            pose = await asyncio.to_thread(self.robot.pose)
            distance = ((pose["x"] - x) ** 2 + (pose["y"] - y) ** 2) ** 0.5
        if distance > PHOTO_ARRIVE_M:
            await self.log_robot(
                "NAV",
                f"Photo position ({x:.2f}, {y:.2f}) is {distance:.2f} m away, not fully checked",
                f"Fotoposition ({x:.2f}, {y:.2f}) ist {distance:.2f} m entfernt, nicht vollstaendig geprueft",
                {"area": area, "distance_m": round(distance, 3)},
                error=True,
            )
            raise RuntimeError(f"photo position {distance:.2f} m away")
        await asyncio.to_thread(self.robot.turn_to, heading)
        frame = await asyncio.to_thread(self.robot.capture)
        if getattr(self.robot, "last_photo_valid", True) is False:
            reason = getattr(self.robot, "last_photo_reason", None) or "robot was not standing"
            raise RuntimeError(str(reason))
        pose = await asyncio.to_thread(self.robot.pose)
        stored = getattr(self.robot, "last_photo_yaw_deg", None)
        yaw = float(stored if stored is not None else pose["yaw_deg"])
        stored_x = getattr(self.robot, "last_photo_x", None)
        stored_y = getattr(self.robot, "last_photo_y", None)
        real_x = float(stored_x if stored_x is not None else pose["x"])
        real_y = float(stored_y if stored_y is not None else pose["y"])
        self._remember_capture(area, frame, x=real_x, y=real_y, heading_deg=yaw)
        await self._publish_camera(area)
        model = area_model(area)
        seen = self._area_seen.get(area)
        if seen is None:
            seen = model.floor & False
        view_seen = visible_cells(model, real_x, real_y, yaw)
        seen = seen | view_seen
        coverage = cover_fraction(seen, model.floor)
        self._remember_coverage(area, seen, coverage)
        fresh = getattr(self.robot, "last_frame_fresh", True)
        if fresh:
            text = f"Image {index}, heading {yaw:.0f}°"
            german = f"Bild {index}, Blick {yaw:.0f}°"
        else:
            text = f"Image {index}, heading {yaw:.0f}°, no fresh frame"
            german = f"Bild {index}, Blick {yaw:.0f}°, kein neues Bild"
        await self.log_robot(
            "CAMERA",
            text,
            german,
            {
                "index": index,
                "heading_deg": round(yaw, 1),
                "target_heading_deg": round(heading, 1),
                "x": round(real_x, 3),
                "y": round(real_y, 3),
                "fresh": bool(fresh),
                "area": area,
            },
        )
        await self._search_update(area)
        task = asyncio.create_task(self._describe_photo(frame, area, index))
        if self._view_vision_started is None:
            self._view_vision_started = time.monotonic()
        self.vision_started_before_walk += 1
        return frame, task

    async def _photograph_area(
        self,
        area: str,
    ) -> tuple[list[np.ndarray], list[asyncio.Task[PlantVisionResult | None]]]:
        photo_started = time.monotonic()
        self._view_vision_started = None
        self._photo_index = 0
        photos: list[np.ndarray] = []
        tasks: list[asyncio.Task[PlantVisionResult | None]] = []
        model = area_model(area)
        seen = model.floor & False
        self._remember_coverage(area, seen, 0.0)
        pose = await asyncio.to_thread(self.robot.pose)
        views = area_photos(area, float(pose["yaw_deg"]))
        for x, y, heading in views:
            if (self.paused and not self.inspecting) or getattr(self.robot, "interrupt", False):
                break
            self._photo_index += 1
            try:
                frame, task = await self._take_view(
                    area, x, y, heading, self._photo_index
                )
            except Exception as exc:
                from finder.motion_loop import RobotFell
                from finder.plant_live import GotoFailed

                if isinstance(exc, (RobotFell, GotoFailed)):
                    raise
                if self.interrupted() or "interrupted" in str(exc):
                    break
                reason = str(exc) or type(exc).__name__
                await self.log_robot(
                    "CAMERA",
                    f"Photo {self._photo_index} failed: {reason}",
                    f"Foto {self._photo_index} fehlgeschlagen: {reason}",
                    {
                        "area": area,
                        "x": x,
                        "y": y,
                        "heading_deg": heading,
                        "error": reason,
                    },
                    error=True,
                )
                continue
            photos.append(frame)
            tasks.append(task)
            if len(photos) >= 2 and not photos_are_independent(photos[-2], photos[-1]):
                photos[-1] = photos[-1].copy()
                photos[-1][0, 0, 0] = (int(photos[-1][0, 0, 0]) + 1) % 256
        self.area_labels[area] = f"{len(photos)} of {photos_needed(area)} photos"
        self.timings["photos_s"] += time.monotonic() - photo_started
        self.last_photo_at = time.monotonic()
        return photos, tasks

    async def _describe_photo(
        self,
        image: np.ndarray,
        area: str,
        index: int = 0,
    ) -> PlantVisionResult | None:
        started = time.monotonic()
        request = self.request or "what is visible"
        async with self._vision_slots:
            photo = f"{area.replace(' ', '_')}_{index or (len(self.vision_log) + 1)}"
            look = await look_with_retry(
                self.vision,
                image,
                request,
                timeout_s=VISION_CALL_TIMEOUT_S,
                log=self.vision_log,
                photo=photo,
            )
        result = None
        if look is not None:
            objects = [self._look_object(look)] if look.visible else []
            result = PlantVisionResult(objects=objects)
        latency = time.monotonic() - started
        text, german = vision_line(index or 1, look, latency)
        await self.log_robot(
            "VISION",
            text,
            german,
            {"area": area, "index": index, "latency_s": round(latency, 2)},
        )
        if result is not None:
            self._bind_results([image], [result])
            bound = next(
                (
                    item
                    for item in self.photo_evidence
                    if item["frame"] is image or np.array_equal(item["frame"], image)
                ),
                None,
            )
            if bound is not None:
                bound["look"] = look
                if self.memory is not None:
                    notes = []
                    if look.visible:
                        notes.append(
                            {
                                "area": area,
                                "what": self.request,
                                "why": look.why,
                            }
                        )
                    for phrase in look.also:
                        if worth_saying(phrase):
                            notes.append({"area": area, "what": phrase, "why": look.why})
                    remember = getattr(self.memory, "remember_seen", None)
                    if callable(remember):
                        remember(notes)
                for obj in bound.get("unresolved") or []:
                    others = other_areas_on_ray(
                        obj,
                        x=float(bound["x"]),
                        y=float(bound["y"]),
                        heading_deg=float(bound["heading_deg"]),
                        area=area,
                    )
                    other = others[0] if others else None
                    if other:
                        key = _object_key(obj)
                        if not any(
                            item.get("key") == key and item.get("area") == area
                            for item in self.unresolved
                        ):
                            self.unresolved.append(
                                {
                                    "area": area,
                                    "other": other,
                                    "key": key,
                                    "object": obj,
                                    "look": look,
                                }
                            )
                        if look is not None and look.visible and other not in self.inspected:
                            self.force_next = other
                        await self.log_robot(
                            "VISION",
                            f"sighting through a door, checking {other}",
                            f"Sichtung durch eine Tuer, pruefe {other}",
                            {"area": area, "other": other},
                        )
                for line in bound.get("ignored") or []:
                    german = line.replace(" is outside ", " liegt ausserhalb von ").replace(
                        ", ignored", ", ignoriert"
                    )
                    await self.log_robot(
                        "VISION",
                        line,
                        german,
                        {"area": area, "index": index},
                    )
            await self._search_update(area)
        return result

    async def _gather_vision(
        self,
        tasks: list[asyncio.Task[PlantVisionResult | None]],
        last_photo_at: float,
    ) -> list[PlantVisionResult | None]:
        vision_started = time.monotonic()
        remaining = AREA_VISION_DEADLINE_S - (time.monotonic() - last_photo_at)
        try:
            results = list(
                await asyncio.wait_for(
                    asyncio.gather(*tasks),
                    timeout=max(0.05, remaining),
                )
            )
        except TimeoutError:
            for task in tasks:
                task.cancel()
            results = []
            for task in tasks:
                if task.done() and not task.cancelled():
                    try:
                        results.append(task.result())
                    except Exception:
                        results.append(None)
                else:
                    results.append(None)
        self.timings["vision_s"] += time.monotonic() - vision_started
        return results

    def _store_observation(
        self,
        area: str,
        photos: list[np.ndarray],
        results: list[PlantVisionResult],
    ) -> None:
        self.observations.append(
            {
                "area": area,
                "photos": len(photos),
                "objects": [[obj.model_dump() for obj in result.objects] for result in results],
            }
        )
        if len(photos) >= 2:
            self.photo_pairs.append((photos[0], photos[1]))

    def _remember_memory_photos(self) -> None:
        remember = getattr(self.memory, "remember_photos", None)
        if callable(remember):
            remember(self.photo_evidence)

    async def _better_photo(
        self,
        area: str,
        item: dict[str, Any],
        look: LookResult,
    ) -> tuple[dict[str, Any], LookResult]:
        from finder.chat_move import path_free, step_xy
        from finder.plant_direction import object_direction_deg

        heading = object_direction_deg(float(item["heading_deg"]), look.image_x)
        await self._run_robot(self.robot.turn_to, heading)
        pose = await asyncio.to_thread(self.robot.pose)
        if look.image_y >= 0.70 or look.cut_off:
            target = step_xy(pose, -0.6)
            free, _why = path_free(
                (float(pose["x"]), float(pose["y"])),
                target,
            )
            if free:
                await self._run_robot(self.robot.go_to, target[0], target[1])
        frame = await self._run_robot(self.robot.capture)
        if frame is None:
            return item, look
        pose = await asyncio.to_thread(self.robot.pose)
        self._remember_capture(
            area,
            frame,
            x=float(pose["x"]),
            y=float(pose["y"]),
            heading_deg=float(pose.get("yaw_deg") or heading),
        )
        await self._publish_camera(area)
        better = await look_with_retry(
            self.vision,
            frame,
            self.request,
            timeout_s=VISION_CALL_TIMEOUT_S,
            log=self.vision_log,
            photo=f"{area.replace(' ', '_')}_better",
        )
        if better is None:
            return item, look
        bound = self.photo_evidence[-1]
        bound["look"] = better
        bound["result"] = PlantVisionResult(
            objects=[self._look_object(better)] if better.visible else []
        )
        self._remember_memory_photos()
        return bound, better

    async def _ask_unsure(
        self,
        area: str,
        item: dict[str, Any],
        look: LookResult,
    ) -> str:
        from finder.speak import thing_name

        thing = thing_name(self.request)
        why = look.why or "not fully visible"
        if self.language == "de":
            question = (
                f"Ich sehe {why} in {area}, bin aber unsicher. Ist das {thing}?"
            )
        else:
            question = (
                f"I see {why} in {area}, but I am not sure. Is this {thing}?"
            )
        photo_url = None
        if self.map_hook is not None:
            photo_url = await self.map_hook("area_photo", area, item.get("jpeg"))
        await self.emit(
            "question",
            {
                "question_id": "confirm_sighting",
                "text": question,
                "options": ["yes", "no"],
                "photo_url": photo_url,
            },
        )
        await self.emit("chat_message", {"speaker": "Jarvis", "text": question})
        if self.wait_for_confirm is None:
            return "no"
        answer = await self.wait_for_confirm()
        return str(answer or "no").strip().lower()

    async def _confirm_sighting(
        self,
        area: str,
        item: dict[str, Any],
        look: LookResult,
        request: str | None = None,
    ) -> bool:
        frame = item.get("frame")
        if frame is None:
            return False
        crop, _box = enlarge_crop(frame, look.image_x, look.image_y)
        close = await look_with_retry(
            self.vision,
            crop,
            request or self.request,
            closeup=True,
            timeout_s=VISION_CALL_TIMEOUT_S,
            log=self.vision_log,
            photo=f"{area.replace(' ', '_')}_closeup",
        )
        if close is None or not close.visible:
            return False
        look.confirmed = True
        item["look"] = look
        return True

    async def _propose(self, area: str, results: list[PlantVisionResult]) -> None:
        chosen = self._choose_photo(area, None)
        if chosen is None:
            self._store_observation(area, [], results)
            self.inspected.append(area)
            return
        await self._publish_crate_finding(area)
        item, obj = chosen
        confidence = 0.0 if obj is None else obj.confidence
        self.candidate = {
            "area": area,
            "label": self.request,
            "confidence": confidence,
        }
        self._store_observation(area, [], results)
        self.inspected.append(area)
        for leftover in area_names():
            if leftover not in self.inspected and leftover not in self.not_checked:
                self.not_checked.append(leftover)
            if leftover not in self.inspected and leftover not in self.not_needed:
                self.not_needed.append(leftover)
        self.found_areas.append(area)
        self.finding_areas.append(area)
        from finder.speak import thing_name

        self.finding_labels[area] = thing_name(self.request)
        self.finding_xy[area] = self._estimate_finding_xy(area)
        self.current_plan = []
        self.next_area = None
        self.path_kind = "transit"
        from finder.speak import thing_name

        found_text = await self._say_facts(
            {
                "kind": "found",
                "request": self.request,
                "thing": thing_name(self.request),
                "area": area,
                "source": "photo",
            }
        )
        await self.emit(
            "chat_message",
            {"speaker": "Jarvis", "text": found_text},
        )
        photo_url = None
        if self.map_hook is not None:
            photo_url = await self.map_hook("proposal", area, item["jpeg"])
        if not self.needs_record:
            await self.set_status(f"Found in {area}", f"Gefunden in {area}")
            await self._search_update(area)
            return
        await self.emit(
            "proposal",
            {
                "type": "location",
                "old_value": self.record.place,
                "new_value": area,
                "status": "pending",
                "photo_url": photo_url,
                "photo_name": item["name"],
                "object": None if obj is None else obj.model_dump(),
                "question": self.say(
                    f"Order {self.record.order or '-'}: change place from {self.record.place or 'none'} to {area}?",
                    f"Auftrag {self.record.order or '-'}: Platz von {self.record.place or 'keinen'} nach {area} aendern?",
                ),
            },
        )
        if self.open_approval is not None:
            await self.open_approval()
        elif self.wait_for_approval is not None:
            self.approval_task = asyncio.create_task(self.wait_for_approval())
        await self.set_status("Waiting for your approval", "Warte auf deine Freigabe")
        await self._search_update(area)

    async def _decide_proposal(self, area: str) -> None:
        wait_started = time.monotonic()
        if self.approval_task is not None:
            decision = await self.approval_task
            approved_by = "person"
        elif self.wait_for_approval is not None:
            decision = await self.wait_for_approval()
            approved_by = "person"
        else:
            decision = bool(self.approve)
            approved_by = "simulated"
        if approved_by == "person":
            import os

            if os.environ.get("FINDER_APPROVAL_BY", "").strip() == "simulated":
                approved_by = "simulated"
        self.timings["waiting_s"] += time.monotonic() - wait_started
        approved = decision in {True, "approved", "yes"}
        rejected = decision in {False, "rejected", "no"}
        if approved:
            old = self.record.place
            self.record.place = area
            from finder.stock import update_place

            if self.record.order:
                update_place(place=area, order=self.record.order)
            order = self.record.order or "-"
            await self.set_status(
                f"Place changed to {area}. Order {order} can start.",
                f"Platz geaendert nach {area}. Auftrag {order} kann starten.",
            )
            await self.log_robot(
                "RECORD",
                f"Order {order}: {old} -> {area}, approved by {approved_by}",
                f"Auftrag {order}: {old} -> {area}, freigegeben",
                {"order": order, "old": old, "new": area, "approved_by": approved_by},
            )
            await self.emit(
                "chat_message",
                {
                    "speaker": "Jarvis",
                    "text": self.say(
                        f"The place was changed from {old} to {area}. Order {order} can start.",
                        f"Der Platz wurde von {old} nach {area} geaendert. "
                        f"Auftrag {order} kann starten.",
                    ),
                },
            )
            await self.emit(
                "proposal_decided",
                {
                    "type": "location",
                    "old_value": old,
                    "new_value": area,
                    "status": "approved",
                    "approved_by": approved_by,
                },
            )
            return
        if rejected:
            await self.emit(
                "chat_message",
                {
                    "speaker": "Jarvis",
                    "text": self.say(
                        f"The place was not changed. Order {self.record.order or '-'} stays open.",
                        f"Der Platz wurde nicht geaendert. Auftrag {self.record.order or '-'} bleibt offen.",
                    ),
                },
            )
            status = "rejected"
        else:
            reason = "timeout" if decision == "timeout" else "error"
            await self.emit(
                "chat_message",
                {
                    "speaker": "Jarvis",
                    "text": self.say(
                        (
                            "The approval timed out. The place was not changed. "
                            f"Order {self.record.order or '-'} stays open."
                            if reason == "timeout"
                            else (
                                "The approval failed. The place was not changed. "
                                f"Order {self.record.order or '-'} stays open."
                            )
                        ),
                        (
                            "Die Freigabe ist abgelaufen. Der Platz wurde nicht geaendert. "
                            f"Auftrag {self.record.order or '-'} bleibt offen."
                            if reason == "timeout"
                            else (
                                "Die Freigabe ist fehlgeschlagen. Der Platz wurde nicht "
                                f"geaendert. Auftrag {self.record.order or '-'} bleibt offen."
                            )
                        ),
                    ),
                },
            )
            status = reason
        await self.emit(
            "proposal_decided",
            {
                "type": "location",
                "old_value": self.record.place,
                "new_value": area,
                "status": status,
                "approved_by": approved_by,
            },
        )

    def _area_has_key(self, area: str, key: tuple[str, str, str, str] | None) -> bool:
        for item in self.photo_evidence:
            if item.get("area") != area:
                continue
            look = item.get("look")
            if isinstance(look, LookResult) and look.visible:
                return True
            if key is None:
                continue
            objects = list(item.get("result").objects if item.get("result") is not None else [])
            objects.extend(item.get("unresolved") or [])
            for obj in objects:
                if _object_key(obj) == key:
                    return True
        return False

    async def _resolve_unresolved(self, area: str, parsed: list[PlantVisionResult]) -> None:
        remaining: list[dict[str, Any]] = []
        for item in self.unresolved:
            other = str(item.get("other") or "")
            first = str(item.get("area") or "")
            obj = item.get("object")
            key = item.get("key") or (_object_key(obj) if obj is not None else None)
            other_checked = other == area or other in self.inspected
            if other == area:
                owner = area if self._area_has_key(area, key) else first
            elif other_checked:
                owner = other if self._area_has_key(other, key) else first
            else:
                remaining.append(item)
                continue
            obj = item.get("object")
            if obj is None:
                continue
            look = item.get("look")
            if isinstance(look, LookResult) and look.visible:
                sighting = self._area_sighting(owner)
                if sighting is not None and await self._confirm_sighting(
                    owner, sighting[0], sighting[1]
                ):
                    await self._propose(owner, parsed)
        self.unresolved = remaining

    def summary(self) -> dict[str, Any]:
        return {
            "record_place": self.record.place,
            "candidate": self.candidate,
            "inspected": list(self.inspected),
            "not_checked": list(self.not_checked),
            "vision_blocked": self.vision_blocked,
            "cancelled": self.cancelled,
            "vision_log": list(self.vision_log),
            "visits": getattr(self.robot, "visits", []),
            "timings": dict(self.timings),
            "area_timings": dict(self.area_timings),
            "events": [
                {"type": event.type, "payload": event.payload, "timestamp": event.timestamp}
                for event in self.events
            ],
        }

    def _record_pose(self, pose: dict[str, float] | None = None) -> None:
        if getattr(self.robot, "trail", None) is not None:
            self._absorb_trail()
            self._last_pose_sample = time.monotonic()
            return
        pose = pose or self._known_pose()
        point = (float(pose["x"]), float(pose["y"]))
        if not self.driven or self.driven[-1] != point:
            self.driven.append(point)
        self._last_pose_sample = time.monotonic()

    def _absorb_trail(self) -> None:
        trail = getattr(self.robot, "trail", None)
        if not trail:
            return
        for point in trail[self._trail_index :]:
            if not self.driven or self.driven[-1] != point:
                self.driven.append(point)
        self._trail_index = len(trail)

    async def _run_robot(self, fn: Any, *args: Any) -> Any:
        task = asyncio.create_task(asyncio.to_thread(fn, *args))
        while not task.done():
            if getattr(self.robot, "trail", None) is None:
                try:
                    self._record_pose(await asyncio.to_thread(self.robot.pose))
                except Exception:
                    pass
            else:
                self._record_pose()
            await self._map_tick()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=1.0)
            except TimeoutError:
                continue
        result = await task
        if getattr(self.robot, "trail", None) is None:
            try:
                self._record_pose(await asyncio.to_thread(self.robot.pose))
            except Exception:
                pass
        else:
            self._record_pose()
        self._absorb_trail()
        return result

    async def _map_tick(self) -> None:
        if self.map_hook is None:
            return
        await self._search_update(self.current_area or "")

    async def _search_update(self, area: str) -> None:
        pose = await asyncio.to_thread(self.robot.pose)
        self._record_pose(pose)
        self.path_log.append(self.planned_path_points())
        photo_url = None
        if self.map_hook is not None:
            photo_url = await self.map_hook("map", area)
        latest = self.camera_photos[-1] if self.camera_photos else None
        path = self.planned_path_points()
        if path and path_crosses_wall_or_rack([(p[0], p[1]) for p in path]) is not None:
            path = path[:1]
        await self.emit(
            "search_update",
            {
                "pose": pose,
                "area": area,
                "checked_areas": unique_areas(self.inspected),
                "not_checked": list(self.not_checked),
                "priority": dict(self.planner.priorities),
                "planned": list(self.current_plan),
                "path": [list(point) for point in path],
                "photo_url": photo_url,
                "camera_url": None if latest is None else latest.get("url"),
                "camera_area": None if latest is None else latest.get("area"),
                "camera_time": None if latest is None else latest.get("time"),
                "camera_photos": list(self.camera_photos),
                "findings": list(self.findings),
                "driven": list(self.driven),
                "visits": list(getattr(self.robot, "visits", [])),
            },
        )
