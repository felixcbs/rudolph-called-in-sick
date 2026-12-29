"""Scripted demo mission used by the mock service."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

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
from finder.photos import solid_jpeg
from finder.planner import detect_language, hint_prefers_fireplace
from finder.store import MissionRecord, MissionStore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROUTE = ["tree", "sofa", "fireplace"]
HINT_ROUTE = ["fireplace", "tree", "sofa"]


def _wait_s(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return float(raw)


class MockMissionRunner:
    def __init__(self, store: MissionStore, *, photos_root: Path | None = None) -> None:
        self.store = store
        self.photos_root = photos_root or (ROOT / "runs")
        self.step_s = _wait_s("FINDER_MOCK_STEP_S", 0.4)
        self.prepare_s = _wait_s("FINDER_MOCK_PREPARE_S", 0.4)
        self.answer_wait_s = _wait_s("FINDER_MOCK_ANSWER_WAIT_S", 120.0)

    async def run(self, record: MissionRecord) -> None:
        try:
            await self._run(record)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.store.append_event(
                record,
                "error",
                {
                    "code": "mock_failed",
                    "text": f"{type(exc).__name__}: {exc}",
                    "continues": False,
                },
            )
            record.status = "failed"
            record.outcome = "failed"
            await self.store.append_event(
                record,
                "mission_finished",
                MissionFinishedPayload(summary="Mock mission failed.", outcome="failed"),
            )

    async def _run(self, record: MissionRecord) -> None:
        record.language = detect_language(record.text)  # type: ignore[attr-defined]
        record.inspected = []  # type: ignore[attr-defined]
        record.added_ids = set()  # type: ignore[attr-defined]
        record.ignored_ids = set()  # type: ignore[attr-defined]
        record.status = "preparing"
        record.route = list(DEFAULT_ROUTE)
        await self._chat(record, "preparing")
        await asyncio.sleep(self.prepare_s)
        if record.cancel_requested:
            await self._finish(record, "cancelled", "Mission cancelled.")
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
        await self._apply_hints(record, initial=True)

        while True:
            if record.cancel_requested:
                await self._finish(record, "cancelled", "Mission cancelled.")
                return
            await self._apply_hints(record, initial=False)
            remaining = [point for point in record.route if point not in record.inspected]
            if not remaining:
                break
            await self._visit(record, remaining[0])

        if record.cancel_requested:
            await self._finish(record, "cancelled", "Mission cancelled.")
            return
        await self._confirm_green(record)
        if record.cancel_requested:
            await self._finish(record, "cancelled", "Mission cancelled.")
            return
        await self._finish(record, "completed", _summary(record))

    async def _apply_hints(self, record: MissionRecord, *, initial: bool) -> None:
        combined = " ".join([record.text, *record.hints])
        hinted = hint_prefers_fireplace(combined)
        language = getattr(record, "language", "en")
        if initial:
            record.route = list(HINT_ROUTE if hinted else DEFAULT_ROUTE)
            await self.store.append_event(
                record,
                "route_changed",
                RouteChangedPayload(
                    new_order=list(record.route),
                    reason=plan_reason(language, record.route, hinted),
                ),
            )
            await self._emit_chat(record, plan_chat(language, record.route))
            record.applied_hints = len(record.hints)  # type: ignore[attr-defined]
            return
        applied = getattr(record, "applied_hints", 0)
        if len(record.hints) <= applied:
            return
        inspected = [point for point in record.route if point in record.inspected]
        remaining = [point for point in HINT_ROUTE if point not in inspected]
        new_route = inspected + remaining
        record.applied_hints = len(record.hints)  # type: ignore[attr-defined]
        if new_route != record.route:
            record.route = new_route
            await self.store.append_event(
                record,
                "route_changed",
                RouteChangedPayload(
                    new_order=list(record.route),
                    reason=plan_reason(language, record.route, True),
                ),
            )
            await self._emit_chat(record, plan_chat(language, record.route))

    async def _visit(self, record: MissionRecord, point: str) -> None:
        drive = asyncio.create_task(asyncio.sleep(self.step_s))
        await self._chat(record, "going", point=point)
        while not drive.done():
            if record.cancel_requested or record.halt_requested or self._new_hint(record):
                drive.cancel()
                try:
                    await drive
                except asyncio.CancelledError:
                    pass
                break
            await asyncio.sleep(0.01)
        else:
            await drive
        if record.cancel_requested:
            return
        if record.halt_requested:
            await self._chat(record, "halted")
            record.halt_requested = False
            record.status = "running"
        if self._new_hint(record):
            await self._apply_hints(record, initial=False)
            remaining = [item for item in record.route if item not in record.inspected]
            if remaining and remaining[0] != point:
                return
        await self._chat(record, "arrived", point=point)
        await asyncio.sleep(self.step_s)
        if point == "tree":
            await self._found(
                record,
                item_id="red_gold",
                location="tree",
                confidence=0.93,
                photo_id="tree_1",
                color=(20, 20, 180),
                label="red gold ribbon",
            )
        elif point == "fireplace":
            await self._found(
                record,
                item_id="blue_white",
                location="fireplace",
                confidence=0.91,
                photo_id="fireplace_1",
                color=(180, 80, 20),
                label="blue white ribbon",
            )
        elif point == "sofa":
            await self._sofa_unknown(record)
        record.inspected.append(point)
        record.points_checked = len(record.inspected)
        await self.store.append_event(
            record,
            "waypoint_reached",
            WaypointReachedPayload(search_point=point, inspected=True),
        )
        await self._refresh_progress(record)

    async def _sofa_unknown(self, record: MissionRecord) -> None:
        photo_id = "sofa_1"
        self._save_photo(record, photo_id, solid_jpeg((0, 220, 220), "yellow purple ribbon"))
        record.items["yellow_purple"] = ItemState(
            item_id="yellow_purple",
            description="Yellow box, purple ribbon",
            expected_qty=0,
            actual_qty=0,
            difference=0,
            status="unknown",
            points_checked=record.points_checked,
            points_total=record.points_total,
        )
        await self._update_item(
            record,
            item_id="yellow_purple",
            status="unknown",
            actual_qty=1,
            location="sofa",
            confidence=0.88,
            photo_id=photo_id,
        )
        language = getattr(record, "language", "en")
        question = QuestionPayload(
            question_id="add_yellow_purple",
            text=text(
                language,
                "question_unknown",
                description="Yellow box, purple ribbon",
                location="sofa",
            ),
            options=["yes", "no"],
        )
        answer = await self._ask(record, question)
        if record.cancel_requested:
            return
        item = record.items["yellow_purple"]
        if answer == "yes":
            record.added_ids.add("yellow_purple")  # type: ignore[attr-defined]
            await self._update_item(
                record,
                item_id="yellow_purple",
                status="found",
                actual_qty=1,
                location="sofa",
                confidence=item.confidence,
                photo_id=None,
                user_decision="added",
                keep_photo=True,
            )
            await self._chat(record, "added", description=item.description)
        else:
            record.ignored_ids.add("yellow_purple")  # type: ignore[attr-defined]
            await self._update_item(
                record,
                item_id="yellow_purple",
                status="unknown",
                actual_qty=1,
                location="sofa",
                confidence=item.confidence,
                photo_id=None,
                user_decision="ignored",
                keep_photo=True,
            )
            await self._chat(record, "ignored", description=item.description)

    async def _confirm_green(self, record: MissionRecord) -> None:
        green = record.items["green_red"]
        if green.status == "found":
            return
        language = getattr(record, "language", "en")
        question = QuestionPayload(
            question_id="confirm_green_red",
            text=text(language, "question_shortage", description=green.description),
            options=["yes", "no"],
        )
        answer = await self._ask(record, question)
        if record.cancel_requested:
            return
        if answer == "yes":
            await self._update_item(
                record,
                item_id="green_red",
                status="not_found",
                actual_qty=0,
                location=None,
                confidence=None,
                photo_id=None,
                user_decision="confirmed",
            )
            await self._chat(record, "confirmed", description=green.description)
        else:
            await self._update_item(
                record,
                item_id="green_red",
                status="uncertain",
                actual_qty=0,
                location=None,
                confidence=None,
                photo_id=None,
            )
            await self._chat(record, "uncertain", description=green.description)

    async def _found(
        self,
        record: MissionRecord,
        *,
        item_id: str,
        location: str,
        confidence: float,
        photo_id: str,
        color: tuple[int, int, int],
        label: str,
    ) -> None:
        self._save_photo(record, photo_id, solid_jpeg(color, label))
        await self._update_item(
            record,
            item_id=item_id,
            status="found",
            actual_qty=1,
            location=location,
            confidence=confidence,
            photo_id=photo_id,
        )
        item = record.items[item_id]
        await self._chat(record, "found", description=item.description, location=location)

    def _save_photo(self, record: MissionRecord, photo_id: str, data: bytes) -> None:
        record.photos[photo_id] = data
        folder = self.photos_root / record.mission_id / "photos"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{photo_id}.jpg").write_bytes(data)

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
        elif not keep_photo:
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
        await asyncio.sleep(self.step_s)

    async def _emit_chat(self, record: MissionRecord, message: str) -> None:
        await self.store.append_event(record, "chat_message", ChatMessagePayload(text=message))

    async def _ask(self, record: MissionRecord, question: QuestionPayload) -> str:
        record.pending_question = question
        record.status = "waiting"
        await self.store.append_event(record, "question", question)
        return await self._wait_for_answer(record, question.question_id)

    def _new_hint(self, record: MissionRecord) -> bool:
        applied = getattr(record, "applied_hints", 0)
        return len(record.hints) > applied

    async def _wait_for_answer(self, record: MissionRecord, question_id: str) -> str:
        deadline = asyncio.get_running_loop().time() + self.answer_wait_s
        while asyncio.get_running_loop().time() < deadline:
            if record.cancel_requested:
                return "no"
            if question_id in record.answers:
                record.pending_question = None
                record.status = "running"
                return record.answers[question_id]
            await asyncio.sleep(0.05)
        record.pending_question = None
        record.status = "running"
        await self.store.append_event(
            record,
            "error",
            {
                "code": "answer_timeout",
                "text": f"No answer for question {question_id}.",
                "continues": True,
            },
        )
        return "no"

    async def _finish(self, record: MissionRecord, outcome: str, summary: str) -> None:
        record.pending_question = None
        record.status = "cancelled" if outcome == "cancelled" else outcome
        if outcome == "completed":
            record.status = "completed"
        record.outcome = outcome
        await self.store.append_event(
            record,
            "mission_finished",
            MissionFinishedPayload(summary=summary, outcome=outcome),  # type: ignore[arg-type]
        )


def _summary(record: MissionRecord) -> str:
    found = [
        item.description
        for item in record.items.values()
        if item.status == "found" and item.user_decision != "added"
    ]
    added = [item.description for item in record.items.values() if item.user_decision == "added"]
    missing = [item.description for item in record.items.values() if item.status == "not_found"]
    ignored = [
        item.description for item in record.items.values() if item.user_decision == "ignored"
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
    return " ".join(parts)
