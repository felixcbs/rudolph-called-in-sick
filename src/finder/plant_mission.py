"""Run the plant search through the existing mission store and event stream."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import numpy as np

from finder.events import (
    ChatMessagePayload,
    ExpectedItem,
    MissionFinishedPayload,
    MissionStartedPayload,
    QuestionPayload,
    SearchPoint,
)
from finder.plant_map import render_search_map
from finder.plant_planner import AREAS, LlmHintModel
from finder.plant_search import PlantSearch
from finder.store import MissionRecord, MissionStore

PLANT_ITEM = ExpectedItem(
    item_id="crate-2412",
    description="blue crate with white ribbon",
    expected_qty=1,
)
PLANT_POINTS = [SearchPoint(point_id=area, name=area) for area in AREAS]


def detect_language(text: str) -> str:
    lowered = text.lower()
    markers = (
        "finde",
        "auftrag",
        "kiste",
        "bitte",
        "hinweis",
        "halle",
        "wahrscheinlich",
        "sonst",
    )
    if any(word in lowered for word in markers):
        return "de"
    return "en"


def hint_from_text(text: str) -> tuple[str, str]:
    match = re.search(
        r"(?:hint from|hinweis von)\s+([^:]+):\s*(.+)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        return match.group(1).strip(), match.group(2).strip()
    if "santa" in text.lower():
        return "Santa", text
    return "shift lead", text


def plant_store() -> MissionStore:
    return MissionStore(
        search_points=PLANT_POINTS,
        expected_items=[PLANT_ITEM],
        default_route=list(AREAS),
    )


class PlantMissionRuntime:
    def __init__(
        self,
        store: MissionStore,
        robot: Any,
        vision: Any,
        hint_model: Any | None = None,
        *,
        answer_wait_s: float = 300.0,
    ) -> None:
        self.store = store
        self.robot = robot
        self.vision = vision
        self.hint_model = hint_model or LlmHintModel()
        self.answer_wait_s = answer_wait_s
        self.ready = False
        self.search: PlantSearch | None = None

    async def run(self, record: MissionRecord) -> None:
        language = detect_language(record.text)
        record.status = "preparing"
        while not self.ready:
            if record.cancel_requested:
                await self._finish(
                    record,
                    "cancelled",
                    "Mission cancelled." if language == "en" else "Mission abgebrochen.",
                )
                return
            await asyncio.sleep(0.05)
        record.status = "running"
        if getattr(self.vision, "real_gateway", False):
            probe = np.zeros((64, 64, 3), dtype=np.uint8)
            probe[:, :] = (40, 80, 120)
            try:
                await asyncio.wait_for(self.vision.describe_plant(probe), timeout=20.0)
            except Exception:
                await self._finish(
                    record,
                    "failed",
                    (
                        "Vision is not available. The mission was not started."
                        if language == "en"
                        else (
                            "Die Bilderkennung ist nicht verfuegbar. "
                            "Die Mission wurde nicht gestartet."
                        )
                    ),
                )
                return
        await self.store.append_event(
            record,
            "mission_started",
            MissionStartedPayload(
                expected_items=record.expected_items,
                search_points=record.search_points,
            ),
        )
        await self.store.append_event(
            record,
            "order_context",
            {
                "order": "2412",
                "item": "blue crate with white ribbon",
                "recorded_place": "staging",
                "consequence": "packing order cannot start",
            },
        )
        giver, hint_text = hint_from_text(record.text)
        await self.store.append_event(
            record,
            "chat_message",
            ChatMessagePayload(text=hint_text, speaker=giver or "Santa"),
        )

        async def hook(event_type: str, payload: dict[str, Any]) -> None:
            await self.store.append_event(record, event_type, payload)

        async def map_hook(
            kind: str,
            area: str,
            jpeg: bytes | None = None,
        ) -> str | None:
            search = self.search
            if search is None:
                return None
            if kind in {"proposal", "area_photo", "camera"}:
                jpeg = jpeg or getattr(self.robot, "last_jpeg", None)
                if not jpeg:
                    return None
                suffix = {"proposal": "proof", "area_photo": "finding", "camera": "camera"}[
                    kind
                ]
                photo_id = f"{area.replace(' ', '_')}_{suffix}_{len(record.photos) + 1}"
                record.photos[photo_id] = jpeg
                return f"/missions/{record.mission_id}/photos/{photo_id}"
            pose = await asyncio.to_thread(search.robot.pose)
            image = await asyncio.to_thread(
                render_search_map,
                planned=search.current_plan,
                path_points=search.planned_path_points(),
                driven=search.driven,
                findings=search.findings,
                pose=pose,
                visits=list(getattr(search.robot, "visits", [])),
                current=search.current_area,
                next_area=search.next_area,
                empty=search.empty_areas,
                similar=search.similar_areas,
                found=search.found_areas,
                not_checked=list(search.not_checked),
                not_needed=[],
                finding_areas=search.finding_areas,
                finding_labels=search.finding_labels,
                finding_xy=search.finding_xy,
                show_states=search.plan_ready,
                seen_cells=search.seen_cells,
                area_coverage=search.area_coverage,
                area_labels=search.area_labels,
            )
            photo_id = f"map_{len(record.photos) + 1}"
            record.photos[photo_id] = image
            return f"/missions/{record.mission_id}/photos/{photo_id}"

        async def wait_for_vision_retry() -> str:
            question = QuestionPayload(
                question_id="vision_retry",
                text=(
                    "Ich kann Fotos im Moment nicht auswerten. Nochmal versuchen oder abbrechen?"
                    if language == "de"
                    else "I cannot evaluate photos at the moment. Retry or cancel?"
                ),
                options=["retry", "cancel"],
            )
            record.pending_question = question
            record.status = "paused"
            await self.store.append_event(record, "question", question)
            deadline = asyncio.get_running_loop().time() + self.answer_wait_s
            while asyncio.get_running_loop().time() < deadline:
                if record.cancel_requested:
                    record.pending_question = None
                    return "cancel"
                answer = record.answers.get(question.question_id)
                if answer is not None:
                    record.pending_question = None
                    record.answers.pop(question.question_id, None)
                    if answer in {"retry", "yes"}:
                        record.status = "running"
                        return "retry"
                    return "cancel"
                await asyncio.sleep(0.05)
            record.pending_question = None
            return "cancel"

        approval_question = QuestionPayload(
            question_id="approve_location",
            text=(
                "Die Kiste ist gefunden. Soll der neue Platz eingetragen werden?"
                if language == "de"
                else "The crate was found. Should the new place be recorded?"
            ),
            options=["yes", "no"],
        )
        approval_opened = False

        async def open_approval() -> None:
            nonlocal approval_opened
            if approval_opened:
                return
            approval_opened = True
            record.pending_question = approval_question
            record.status = "waiting"
            await self.store.append_event(record, "question", approval_question)

        async def wait_for_approval() -> str:
            await open_approval()
            while True:
                if record.cancel_requested:
                    record.pending_question = None
                    record.status = "running"
                    return "error"
                if approval_question.question_id in record.answers:
                    record.pending_question = None
                    record.status = "running"
                    answer = record.answers[approval_question.question_id]
                    if answer in {"yes", "approve", "approved"}:
                        return "approved"
                    return "rejected"
                running = getattr(self.robot, "simulation_running", None)
                if callable(running) and not running():
                    record.pending_question = None
                    record.status = "running"
                    return "timeout"
                await asyncio.sleep(0.05)

        search = PlantSearch(
            self.robot,
            self.vision,
            self.hint_model,
            approve=None,
            approval_mode="api",
            wait_for_approval=wait_for_approval,
            open_approval=open_approval,
            wait_for_vision_retry=wait_for_vision_retry,
            event_hook=hook,
            language=language,
            map_hook=map_hook,
        )
        self.search = search
        try:
            giver, hint_text = hint_from_text(record.text)
            hints = list(record.hints)
            if hint_text.strip() and (
                giver != "shift lead" or hint_text.strip() != record.text.strip()
            ):
                hints.insert(0, hint_text)
            search.request = record.text
            result = await search.run(record.text, hints)
        except Exception as exc:
            from finder.motion_loop import RobotFell

            if isinstance(exc, RobotFell):
                await self._finish(record, "failed", "robot fell")
                record.status = "robot fell"
                return
            from finder.plant_live import GotoFailed

            if isinstance(exc, GotoFailed):
                record.reason = str(exc)
                await self._finish(record, "failed", str(exc))
                record.status = "failed"
                return
            record.reason = f"{type(exc).__name__}: {exc}"
            await self._finish(
                record,
                "failed",
                f"Mission failed: {type(exc).__name__}",
            )
            return
        if result.get("cancelled"):
            await self._finish(
                record,
                "cancelled",
                "Mission cancelled." if language == "en" else "Mission abgebrochen.",
            )
            return
        if result.get("vision_blocked"):
            await self._finish(
                record,
                "failed",
                (
                    "I cannot evaluate photos at the moment."
                    if language == "en"
                    else "Ich kann Fotos im Moment nicht auswerten."
                ),
            )
            return
        record.route = list(result.get("inspected") or AREAS)
        item = record.items.get(PLANT_ITEM.item_id)
        if result["record_place"] != "staging" and result.get("candidate") is not None:
            if item is not None:
                item.status = "found"
                item.actual_qty = 1
                item.difference = 0
                item.location = result["record_place"]
            summary = (
                f"Recorded place is {result['record_place']}."
                if language == "en"
                else f"Eingetragener Platz ist {result['record_place']}."
            )
        else:
            if item is not None:
                item.status = "open"
                item.location = result["record_place"]
            summary = (
                "The record stayed unchanged. The order stays open."
                if language == "en"
                else "Der Eintrag blieb unveraendert. Der Auftrag bleibt offen."
            )
        await self._finish(record, "completed", summary)

    async def _finish(self, record: MissionRecord, outcome: str, summary: str) -> None:
        record.pending_question = None
        record.status = outcome if outcome != "completed" else "completed"
        record.outcome = outcome
        await self.store.append_event(
            record,
            "mission_finished",
            MissionFinishedPayload(summary=summary, outcome=outcome),  # type: ignore[arg-type]
        )
