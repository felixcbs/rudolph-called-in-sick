"""LangGraph mission that drives, photographs, and applies deterministic policy."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from finder.chat import plan_chat, plan_reason, text
from finder.events import (
    ChatMessagePayload,
    ItemState,
    ItemUpdatedPayload,
    MissionFinishedPayload,
    MissionStartedPayload,
    QuestionPayload,
    RouteChangedPayload,
    WaypointReachedPayload,
)
from finder.planner import (
    DEFAULT_ORDER,
    FakePlanner,
    PlannerPort,
    hint_prefers_fireplace,
    validate_order,
)
from finder.policy import Policy
from finder.robot import (
    PHOTO_OFFSET_RAD,
    SECOND_LOOK_RAD,
    Interrupted,
    RobotPort,
    SimulationExpired,
)
from finder.store import MissionRecord, MissionStore
from finder.vision import ObservedObject, VisionPort, encode_jpeg

ROOT = Path(__file__).resolve().parents[2]


class MissionGraphState(TypedDict):
    mission_id: str
    phase: str


class MissionRuntime:
    def __init__(
        self,
        store: MissionStore,
        robot: RobotPort,
        vision: VisionPort,
        planner: PlannerPort | None = None,
        *,
        answer_wait_s: float = 300.0,
        photos_root: Path | None = None,
    ) -> None:
        self.store = store
        self.robot = robot
        self.vision = vision
        self.planner = planner or FakePlanner()
        self.answer_wait_s = answer_wait_s
        self.photos_root = photos_root or (ROOT / "runs")
        self.ready = False
        self.timings: dict[str, dict[str, float]] = {}
        self._lock = asyncio.Lock()

    async def run(self, record: MissionRecord) -> None:
        self.timings[record.mission_id] = {
            "driving_s": 0.0,
            "photos_s": 0.0,
            "vision_s": 0.0,
            "llm_s": 0.0,
            "waiting_s": 0.0,
            "total_s": 0.0,
        }
        started = time.monotonic()
        try:
            graph = self._build_graph(record)
            await graph.ainvoke({"mission_id": record.mission_id, "phase": "prepare"})
        except asyncio.CancelledError:
            raise
        except SimulationExpired as exc:
            await self._fail(record, str(exc), code="simulation_expired")
        except Exception as exc:
            await self._fail(record, f"{type(exc).__name__}: {exc}")
        finally:
            self.timings[record.mission_id]["total_s"] = time.monotonic() - started
            self.robot.set_interrupt(False)
            try:
                self.robot.stop()
            except Exception:
                pass

    def _build_graph(self, record: MissionRecord) -> Any:
        graph = StateGraph(MissionGraphState)

        async def prepare(state: MissionGraphState) -> MissionGraphState:
            await self._prepare(record)
            return {**state, "phase": "plan"}

        async def plan(state: MissionGraphState) -> MissionGraphState:
            await self._plan(record)
            return {**state, "phase": "visit"}

        async def visit(state: MissionGraphState) -> MissionGraphState:
            more = await self._visit_next(record)
            return {**state, "phase": "visit" if more else "questions"}

        async def questions(state: MissionGraphState) -> MissionGraphState:
            await self._finish_questions(record)
            return {**state, "phase": "finish"}

        async def finish(state: MissionGraphState) -> MissionGraphState:
            await self._finish(record)
            return {**state, "phase": "done"}

        def after_visit(state: MissionGraphState) -> Literal["visit", "questions", "finish"]:
            if record.cancel_requested or record.outcome is not None:
                return "finish"
            if state["phase"] == "visit":
                return "visit"
            return "questions"

        graph.add_node("prepare", prepare)
        graph.add_node("plan", plan)
        graph.add_node("visit", visit)
        graph.add_node("questions", questions)
        graph.add_node("finish", finish)
        graph.add_edge(START, "prepare")
        graph.add_edge("prepare", "plan")
        graph.add_edge("plan", "visit")
        graph.add_conditional_edges("visit", after_visit)
        graph.add_edge("questions", "finish")
        graph.add_edge("finish", END)
        return graph.compile()

    async def _prepare(self, record: MissionRecord) -> None:
        record.status = "preparing"
        await self._chat(record, "preparing")
        while not self.ready:
            if record.cancel_requested:
                await self._finish_cancelled(record)
                return
            await asyncio.sleep(0.05)
        if record.outcome is not None:
            return
        record.status = "running"
        await self.store.append_event(
            record,
            "mission_started",
            MissionStartedPayload(
                expected_items=record.expected_items,
                search_points=record.search_points,
            ),
        )
        await self._publish_open_items(record)

    async def _plan(self, record: MissionRecord) -> None:
        if record.outcome is not None:
            return
        known = [point.point_id for point in record.search_points]
        plan = await self._plan_llm(record, record.text, list(record.hints), known, [])
        order = validate_order(plan.order, known, [])
        if not plan.valid:
            order = [point for point in DEFAULT_ORDER if point in known]
        record.route = order
        record.language = plan.language  # type: ignore[attr-defined]
        hinted = hint_prefers_fireplace(" ".join([record.text, *record.hints]))
        await self.store.append_event(
            record,
            "route_changed",
            RouteChangedPayload(
                new_order=list(record.route),
                reason=plan_reason(record.language, record.route, hinted),
            ),
        )
        await self._emit_chat(record, plan_chat(record.language, record.route))

    async def _visit_next(self, record: MissionRecord) -> bool:
        if record.outcome is not None or record.cancel_requested:
            if record.cancel_requested and record.outcome is None:
                await self._finish_cancelled(record)
            return False
        await self._apply_pending_hints(record)
        attempted = getattr(record, "attempted", [])
        remaining = [
            point
            for point in record.route
            if point not in record.inspected and point not in attempted
        ]
        if not remaining:
            return False
        point = remaining[0]
        drive_started = time.monotonic()
        self.robot.set_interrupt(False)
        drive_task = asyncio.create_task(asyncio.to_thread(self.robot.drive_to_point, point))
        await self._chat(record, "going", point=point)
        try:
            while not drive_task.done():
                if record.cancel_requested or record.halt_requested or self._new_hint(record):
                    self.robot.set_interrupt(True)
                    self.robot.stop()
                await asyncio.sleep(0.05)
            await drive_task
        except Interrupted:
            self.timings[record.mission_id]["driving_s"] += time.monotonic() - drive_started
            self.robot.set_interrupt(False)
            if record.cancel_requested:
                await self._finish_cancelled(record)
                return False
            if record.halt_requested:
                await self._handle_halt(record)
            await self._apply_pending_hints(record)
            return True
        except SimulationExpired:
            raise
        except Exception as exc:
            self.timings[record.mission_id]["driving_s"] += time.monotonic() - drive_started
            await self.store.append_event(
                record,
                "error",
                {
                    "code": "unreachable_point",
                    "text": f"Could not reach {point}: {exc}",
                    "continues": True,
                },
            )
            record.route = [item for item in record.route if item != point]
            await self._chat(record, "unreachable", point=point)
            return True
        self.timings[record.mission_id]["driving_s"] += time.monotonic() - drive_started
        if record.cancel_requested:
            await self._finish_cancelled(record)
            return False
        if record.halt_requested:
            await self._handle_halt(record)
        await self._apply_pending_hints(record)
        if point not in record.route or point in record.inspected:
            return True
        attempted = getattr(record, "attempted", [])
        if (
            record.route
            and record.route[0] != point
            and point not in record.inspected
            and point not in attempted
        ):
            remaining_after_hint = [
                item
                for item in record.route
                if item not in record.inspected and item not in attempted
            ]
            if remaining_after_hint and remaining_after_hint[0] != point:
                return True
        await self._inspect(record, point)
        return True

    async def _inspect(self, record: MissionRecord, point: str) -> None:
        self.robot.stop()
        await self._chat(record, "arrived", point=point)
        await asyncio.to_thread(self.robot.look_at_point, point)
        photos, results, vision_failed = await self._capture_and_describe(record)
        if vision_failed:
            self._store_photos(record, point, photos)
            await self._mark_not_inspected(record, point)
            return
        policy: Policy = record.policy  # type: ignore[attr-defined]
        decisions = policy.observe_photos(results, point)
        if any(decision.needs_second_look for decision in decisions):
            await self._chat(record, "second_look")
            await asyncio.to_thread(self.robot.turn_by, SECOND_LOOK_RAD)
            photos, results, vision_failed = await self._capture_and_describe(record)
            if vision_failed:
                self._store_photos(record, point, photos)
                await self._mark_not_inspected(record, point)
                return
            decisions = policy.observe_photos(results, point, second_look=True)
        photo_id = self._store_photos(record, point, photos)
        for decision in decisions:
            await self._apply_decision(record, decision, photo_id)
            if decision.status == "unknown":
                await self._ask_unknown(record, decision)
                if record.cancel_requested:
                    return
        record.inspected.append(point)
        record.points_checked = len(record.inspected)
        await self.store.append_event(
            record,
            "waypoint_reached",
            WaypointReachedPayload(search_point=point, inspected=True),
        )
        await self._refresh_progress(record)

    async def _mark_not_inspected(self, record: MissionRecord, point: str) -> None:
        attempted = getattr(record, "attempted", [])
        if point not in attempted:
            attempted.append(point)
            record.attempted = attempted  # type: ignore[attr-defined]
        await self.store.append_event(
            record,
            "waypoint_reached",
            WaypointReachedPayload(search_point=point, inspected=False),
        )

    async def _capture_and_describe(
        self, record: MissionRecord
    ) -> tuple[list[np.ndarray], list[list[ObservedObject]], bool]:
        photo_started = time.monotonic()
        photos: list[np.ndarray] = []
        photos.append(await asyncio.to_thread(self.robot.capture))
        await asyncio.to_thread(self.robot.turn_by, PHOTO_OFFSET_RAD)
        photos.append(await asyncio.to_thread(self.robot.capture))
        await asyncio.to_thread(self.robot.turn_by, -2 * PHOTO_OFFSET_RAD)
        photos.append(await asyncio.to_thread(self.robot.capture))
        self.timings[record.mission_id]["photos_s"] += time.monotonic() - photo_started
        vision_started = time.monotonic()
        described = await asyncio.gather(
            *[self._describe_one(record, photo) for photo in photos]
        )
        self.timings[record.mission_id]["vision_s"] += time.monotonic() - vision_started
        failed = any(item is None for item in described)
        results = [item or [] for item in described]
        return photos, results, failed

    async def _describe_one(
        self, record: MissionRecord, photo: np.ndarray
    ) -> list[ObservedObject] | None:
        try:
            result = await self.vision.describe(photo)
            return list(result.objects)
        except Exception as exc:
            await self.store.append_event(
                record,
                "error",
                {
                    "code": _vision_error_code(exc),
                    "text": f"{type(exc).__name__}: {exc}",
                    "continues": True,
                },
            )
            return None

    async def _apply_decision(
        self,
        record: MissionRecord,
        decision: Any,
        photo_id: str | None,
    ) -> None:
        item_id = decision.item_id
        existing = record.items.get(item_id)
        if existing is not None and existing.status == "found" and decision.status == "found":
            return
        if item_id not in record.items:
            record.items[item_id] = ItemState(
                item_id=item_id,
                description=_unknown_description(item_id),
                expected_qty=0,
                actual_qty=0,
                difference=0,
                status="unknown",
                points_checked=record.points_checked,
                points_total=record.points_total,
            )
        await self._update_item(
            record,
            item_id=item_id,
            status=decision.status,
            actual_qty=decision.actual_qty,
            location=decision.location,
            confidence=decision.confidence,
            photo_id=photo_id,
        )
        if decision.status == "found":
            item = record.items[item_id]
            await self._chat(
                record,
                "found",
                description=item.description,
                location=decision.location or "",
            )

    async def _ask_unknown(self, record: MissionRecord, decision: Any) -> None:
        item = record.items[decision.item_id]
        language = getattr(record, "language", "en")
        question = QuestionPayload(
            question_id=f"add_{decision.item_id}",
            text=text(
                language,
                "question_unknown",
                description=item.description,
                location=decision.location or "",
            ),
            options=["yes", "no"],
        )
        answer = await self._ask(record, question)
        if answer == "yes":
            record.added_ids.add(decision.item_id)  # type: ignore[attr-defined]
            await self._update_item(
                record,
                item_id=decision.item_id,
                status="found",
                actual_qty=1,
                location=item.location,
                confidence=item.confidence,
                photo_id=None,
                user_decision="added",
                keep_photo=True,
            )
            await self._chat(record, "added", description=item.description)
        else:
            record.ignored_ids.add(decision.item_id)  # type: ignore[attr-defined]
            await self._update_item(
                record,
                item_id=decision.item_id,
                status="unknown",
                actual_qty=item.actual_qty,
                location=item.location,
                confidence=item.confidence,
                photo_id=None,
                user_decision="ignored",
                keep_photo=True,
            )
            await self._chat(record, "ignored", description=item.description)

    async def _finish_questions(self, record: MissionRecord) -> None:
        if record.outcome is not None or record.cancel_requested:
            if record.cancel_requested and record.outcome is None:
                await self._finish_cancelled(record)
            return
        known = [point.point_id for point in record.search_points]
        inspected_ok = all(point in record.inspected for point in known)
        if not inspected_ok:
            return
        language = getattr(record, "language", "en")
        for item in list(record.items.values()):
            if item.expected_qty <= 0 or item.status == "found":
                continue
            question = QuestionPayload(
                question_id=f"confirm_{item.item_id}",
                text=text(language, "question_shortage", description=item.description),
                options=["yes", "no"],
            )
            answer = await self._ask(record, question)
            if record.cancel_requested:
                await self._finish_cancelled(record)
                return
            if answer == "yes":
                await self._update_item(
                    record,
                    item_id=item.item_id,
                    status="not_found",
                    actual_qty=0,
                    location=None,
                    confidence=None,
                    photo_id=None,
                    user_decision="confirmed",
                )
                await self._chat(record, "confirmed", description=item.description)
            else:
                await self._update_item(
                    record,
                    item_id=item.item_id,
                    status="uncertain",
                    actual_qty=0,
                    location=None,
                    confidence=None,
                    photo_id=None,
                )
                await self._chat(record, "uncertain", description=item.description)

    async def _finish(self, record: MissionRecord) -> None:
        if record.outcome is not None:
            return
        if record.cancel_requested:
            await self._finish_cancelled(record)
            return
        summary = _summary(record)
        record.pending_question = None
        record.status = "completed"
        record.outcome = "completed"
        await self.store.append_event(
            record,
            "mission_finished",
            MissionFinishedPayload(summary=summary, outcome="completed"),
        )

    async def _finish_cancelled(self, record: MissionRecord) -> None:
        self.robot.stop()
        record.pending_question = None
        record.status = "cancelled"
        record.outcome = "cancelled"
        await self.store.append_event(
            record,
            "mission_finished",
            MissionFinishedPayload(summary="Mission cancelled.", outcome="cancelled"),
        )

    async def _fail(
        self, record: MissionRecord, text_value: str, *, code: str = "mission_failed"
    ) -> None:
        await self.store.append_event(
            record,
            "error",
            {"code": code, "text": text_value, "continues": False},
        )
        record.status = "failed"
        record.outcome = "failed"
        await self.store.append_event(
            record,
            "mission_finished",
            MissionFinishedPayload(summary="Mission failed.", outcome="failed"),
        )

    async def _apply_pending_hints(self, record: MissionRecord) -> None:
        hints = list(record.hints)
        applied = getattr(record, "applied_hints", 0)
        if len(hints) <= applied:
            return
        known = [point.point_id for point in record.search_points]
        plan = await self._plan_llm(record, record.text, hints, known, list(record.inspected))
        order = validate_order(plan.order, known, list(record.inspected))
        inspected = [point for point in record.route if point in record.inspected]
        new_route = inspected + [point for point in order if point not in inspected]
        record.applied_hints = len(hints)  # type: ignore[attr-defined]
        if new_route != record.route:
            record.route = new_route
            language = getattr(record, "language", plan.language)
            await self.store.append_event(
                record,
                "route_changed",
                RouteChangedPayload(
                    new_order=list(record.route),
                    reason=plan_reason(language, record.route, True),
                ),
            )
            await self._emit_chat(record, plan_chat(language, record.route))

    def _new_hint(self, record: MissionRecord) -> bool:
        applied = getattr(record, "applied_hints", 0)
        return len(record.hints) > applied

    async def _handle_halt(self, record: MissionRecord) -> None:
        self.robot.stop()
        record.status = "halted"
        await self._chat(record, "halted")
        record.halt_requested = False
        record.status = "running"

    async def _ask(self, record: MissionRecord, question: QuestionPayload) -> str:
        self.robot.stop()
        record.pending_question = question
        record.status = "waiting"
        await self.store.append_event(record, "question", question)
        started = time.monotonic()
        deadline = asyncio.get_running_loop().time() + self.answer_wait_s
        while asyncio.get_running_loop().time() < deadline:
            if record.cancel_requested:
                self.timings[record.mission_id]["waiting_s"] += time.monotonic() - started
                return "no"
            if question.question_id in record.answers:
                record.pending_question = None
                record.status = "running"
                self.timings[record.mission_id]["waiting_s"] += time.monotonic() - started
                return record.answers[question.question_id]
            await asyncio.sleep(0.05)
        record.pending_question = None
        record.status = "running"
        self.timings[record.mission_id]["waiting_s"] += time.monotonic() - started
        await self.store.append_event(
            record,
            "error",
            {
                "code": "answer_timeout",
                "text": f"No answer for question {question.question_id}.",
                "continues": True,
            },
        )
        return "no"

    def _store_photos(
        self, record: MissionRecord, point: str, photos: list[np.ndarray]
    ) -> str | None:
        first_id: str | None = None
        folder = self.photos_root / record.mission_id / "photos"
        folder.mkdir(parents=True, exist_ok=True)
        for photo in photos:
            photo_id = f"{point}_{len(record.photos) + 1}"
            jpeg = encode_jpeg(photo)
            record.photos[photo_id] = jpeg
            (folder / f"{photo_id}.jpg").write_bytes(jpeg)
            if first_id is None:
                first_id = photo_id
        return first_id

    async def _publish_open_items(self, record: MissionRecord) -> None:
        for item in record.items.values():
            await self._emit_item(record, item)

    async def _refresh_progress(self, record: MissionRecord) -> None:
        for item in record.items.values():
            item.points_checked = record.points_checked
            item.points_total = record.points_total
            await self._emit_item(record, item)

    async def _update_item(
        self,
        record: MissionRecord,
        *,
        item_id: str,
        status: str,
        actual_qty: int,
        location: str | None,
        confidence: float | None,
        photo_id: str | None,
        user_decision: str | None = None,
        keep_photo: bool = False,
    ) -> None:
        item = record.items[item_id]
        item.status = status  # type: ignore[assignment]
        item.actual_qty = actual_qty
        item.difference = actual_qty - item.expected_qty
        item.location = location
        item.confidence = confidence
        if user_decision is not None:
            item.user_decision = user_decision  # type: ignore[assignment]
        if photo_id:
            item.photo_url = f"/missions/{record.mission_id}/photos/{photo_id}"
        elif not keep_photo and status in {"not_found", "uncertain", "open"}:
            item.photo_url = item.photo_url
        item.points_checked = record.points_checked
        item.points_total = record.points_total
        await self._emit_item(record, item)

    async def _emit_item(self, record: MissionRecord, item: Any) -> None:
        await self.store.append_event(
            record,
            "item_updated",
            ItemUpdatedPayload(
                item_id=item.item_id,
                description=item.description,
                expected_qty=item.expected_qty,
                actual_qty=item.actual_qty,
                difference=item.difference,
                status=item.status,
                location=item.location,
                confidence=item.confidence,
                photo_url=item.photo_url,
                points_checked=record.points_checked,
                points_total=record.points_total,
                user_decision=item.user_decision,
            ),
        )

    async def _chat(self, record: MissionRecord, key: str, **kwargs: str) -> None:
        language = getattr(record, "language", "en")
        await self._emit_chat(record, text(language, key, **kwargs))

    async def _emit_chat(self, record: MissionRecord, message: str) -> None:
        await self.store.append_event(record, "chat_message", ChatMessagePayload(text=message))

    async def _plan_llm(
        self,
        record: MissionRecord,
        user_text: str,
        hints: list[str],
        known: list[str],
        inspected: list[str],
    ) -> Any:
        started = time.monotonic()
        plan = await self.planner.plan(user_text, hints, known, inspected)
        self.timings[record.mission_id]["llm_s"] += time.monotonic() - started
        return plan


def attach_mission_fields(record: MissionRecord) -> None:
    record.inspected = []  # type: ignore[attr-defined]
    record.attempted = []  # type: ignore[attr-defined]
    record.policy = Policy(record.expected_items)  # type: ignore[attr-defined]
    record.language = "en"  # type: ignore[attr-defined]
    record.applied_hints = 0  # type: ignore[attr-defined]
    record.added_ids = set()  # type: ignore[attr-defined]
    record.ignored_ids = set()  # type: ignore[attr-defined]


def _vision_error_code(exc: Exception) -> str:
    text_value = str(exc).lower()
    if "timeout" in text_value:
        return "vlm_timeout"
    if "403" in text_value:
        return "vlm_forbidden"
    if "429" in text_value:
        return "vlm_rate_limited"
    if "json" in text_value or "invalid" in text_value:
        return "vlm_invalid_json"
    return "vlm_error"


def _unknown_description(item_id: str) -> str:
    if item_id == "yellow_purple":
        return "Yellow box, purple ribbon"
    parts = item_id.replace("unknown_", "").split("_")
    if len(parts) >= 2:
        return f"{parts[0].title()} box, {parts[1]} ribbon"
    return item_id


def _summary(record: MissionRecord) -> str:
    found = [
        item.description
        for item in record.items.values()
        if item.status == "found" and item.user_decision != "added"
    ]
    added = [
        item.description
        for item in record.items.values()
        if item.user_decision == "added"
    ]
    missing = [item.description for item in record.items.values() if item.status == "not_found"]
    ignored = [
        item.description
        for item in record.items.values()
        if item.user_decision == "ignored"
    ]
    unknown = [
        item.description
        for item in record.items.values()
        if item.status == "unknown" and item.user_decision != "ignored"
    ]
    parts = ["Search finished."]
    if found:
        parts.append("Found: " + ", ".join(found) + ".")
    if added:
        parts.append("Added: " + ", ".join(added) + ".")
    if missing:
        parts.append("Not found: " + ", ".join(missing) + ".")
    if ignored:
        parts.append("Ignored: " + ", ".join(ignored) + ".")
    if unknown:
        parts.append("Unknown: " + ", ".join(unknown) + ".")
    return " ".join(parts)
