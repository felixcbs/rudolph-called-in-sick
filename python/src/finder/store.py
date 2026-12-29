"""In-memory mission store shared by the stub API and the mock."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from finder.config import load_expected_items
from finder.events import (
    EventEnvelope,
    ExpectedItem,
    ItemState,
    MissionState,
    QuestionPayload,
    SearchPoint,
    new_event,
)

DEMO_ITEMS = load_expected_items()
DEMO_POINTS = [
    SearchPoint(point_id="tree", name="tree"),
    SearchPoint(point_id="sofa", name="sofa"),
    SearchPoint(point_id="door", name="door"),
]


@dataclass
class MissionRecord:
    mission_id: str
    text: str
    expected_items: list[ExpectedItem]
    search_points: list[SearchPoint]
    route: list[str]
    items: dict[str, ItemState]
    events: list[EventEnvelope] = field(default_factory=list)
    photos: dict[str, bytes] = field(default_factory=dict)
    seen_commands: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_question: QuestionPayload | None = None
    status: str = "preparing"
    outcome: str | None = None
    reason: str | None = None
    points_checked: int = 0
    halt_requested: bool = False
    cancel_requested: bool = False
    answers: dict[str, str] = field(default_factory=dict)
    hints: list[str] = field(default_factory=list)
    condition: asyncio.Condition = field(default_factory=asyncio.Condition)
    inspected: list[str] = field(default_factory=list)
    chat_session: bool = False
    live: dict[str, Any] | None = None
    live_version: int = 0

    @property
    def points_total(self) -> int:
        return len(self.search_points)

    def snapshot(self) -> MissionState:
        return MissionState(
            mission_id=self.mission_id,
            text=self.text,
            status=self.status,  # type: ignore[arg-type]
            expected_items=self.expected_items,
            search_points=self.search_points,
            route=list(self.route),
            items=list(self.items.values()),
            points_checked=self.points_checked,
            points_total=self.points_total,
            pending_question=self.pending_question,
            last_seq=self.events[-1].seq if self.events else 0,
            outcome=self.outcome,  # type: ignore[arg-type]
            reason=self.reason,
        )


class MissionStore:
    def __init__(
        self,
        search_points: list[SearchPoint] | None = None,
        expected_items: list[ExpectedItem] | None = None,
        default_route: list[str] | None = None,
    ) -> None:
        self._missions: dict[str, MissionRecord] = {}
        self.search_points = list(search_points or DEMO_POINTS)
        self.expected_items = list(expected_items or DEMO_ITEMS)
        self.default_route = list(
            default_route or [point.point_id for point in self.search_points]
        )

    def create(self, text: str) -> MissionRecord:
        mission_id = str(uuid4())
        items = {
            item.item_id: ItemState(
                item_id=item.item_id,
                description=item.description,
                expected_qty=item.expected_qty,
                difference=-item.expected_qty,
                points_total=len(self.search_points),
            )
            for item in self.expected_items
        }
        record = MissionRecord(
            mission_id=mission_id,
            text=text,
            expected_items=list(self.expected_items),
            search_points=list(self.search_points),
            route=list(self.default_route),
            items=items,
        )
        self._missions[mission_id] = record
        return record

    def get(self, mission_id: str) -> MissionRecord | None:
        return self._missions.get(mission_id)

    def active(self) -> MissionRecord | None:
        for record in self._missions.values():
            if record.outcome is None and not record.chat_session:
                return record
        return None

    def set_live(self, record: MissionRecord, payload: dict[str, Any]) -> None:
        """Newest pose and map for the page. Overwritten, never added to the events."""
        record.live = payload
        record.live_version += 1

    async def append_event(
        self,
        record: MissionRecord,
        event_type: str,
        payload: Any,
    ) -> EventEnvelope:
        async with record.condition:
            event = new_event(
                mission_id=record.mission_id,
                seq=len(record.events) + 1,
                event_type=event_type,  # type: ignore[arg-type]
                payload=payload,
            )
            record.events.append(event)
            record.condition.notify_all()
            return event
