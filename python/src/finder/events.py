"""Pydantic models for the BTP contract: events, commands, and mission state."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

ItemStatus = Literal["open", "found", "not_found", "unknown", "uncertain"]
UserDecision = Literal["added", "ignored", "confirmed"]
MissionOutcome = Literal["completed", "cancelled", "failed"]
CommandType = Literal["hint", "answer", "halt", "cancel"]
EventType = Literal[
    "mission_started",
    "chat_message",
    "route_changed",
    "waypoint_reached",
    "item_updated",
    "question",
    "error",
    "mission_finished",
    "order_context",
    "plan_updated",
    "search_update",
    "finding",
    "proposal",
    "proposal_decided",
    "activity",
    "robot_log",
    "agent_step",
]


def utc_now() -> datetime:
    return datetime.now(UTC)


def isoformat_utc(value: datetime | None = None) -> str:
    stamp = value or utc_now()
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return stamp.astimezone(UTC).isoformat().replace("+00:00", "Z")


class ExpectedItem(BaseModel):
    item_id: str
    description: str
    expected_qty: int = 1


class SearchPoint(BaseModel):
    point_id: str
    name: str


class ItemState(BaseModel):
    item_id: str
    description: str
    expected_qty: int
    actual_qty: int = 0
    difference: int = 0
    status: ItemStatus = "open"
    location: str | None = None
    confidence: float | None = None
    photo_url: str | None = None
    points_checked: int = 0
    points_total: int = 0
    user_decision: UserDecision | None = None


class MissionStartedPayload(BaseModel):
    expected_items: list[ExpectedItem]
    search_points: list[SearchPoint]


class ChatMessagePayload(BaseModel):
    text: str
    speaker: str = "Jarvis"
    photo_url: str | None = None


class RouteChangedPayload(BaseModel):
    new_order: list[str]
    reason: str


class WaypointReachedPayload(BaseModel):
    search_point: str
    inspected: bool


class ItemUpdatedPayload(BaseModel):
    item_id: str
    description: str
    expected_qty: int
    actual_qty: int
    difference: int
    status: ItemStatus
    location: str | None = None
    confidence: float | None = None
    photo_url: str | None = None
    points_checked: int
    points_total: int
    user_decision: UserDecision | None = None


class QuestionPayload(BaseModel):
    question_id: str
    text: str
    options: list[str]


class MissionFinishedPayload(BaseModel):
    summary: str
    outcome: MissionOutcome


class EventEnvelope(BaseModel):
    event_id: str
    seq: int
    mission_id: str
    timestamp: str
    type: EventType
    payload: dict[str, Any]


class CreateMissionRequest(BaseModel):
    text: str = Field(min_length=1)


class CreateMissionResponse(BaseModel):
    mission_id: str


class CommandRequest(BaseModel):
    command_id: str = Field(min_length=1)
    type: CommandType
    payload: dict[str, Any] = Field(default_factory=dict)


class CommandResponse(BaseModel):
    command_id: str
    accepted: bool
    duplicate: bool = False


class MissionState(BaseModel):
    mission_id: str
    text: str
    status: Literal[
        "preparing",
        "running",
        "waiting",
        "halted",
        "paused",
        "completed",
        "cancelled",
        "failed",
        "robot fell",
    ]
    expected_items: list[ExpectedItem]
    search_points: list[SearchPoint]
    route: list[str]
    items: list[ItemState]
    points_checked: int
    points_total: int
    pending_question: QuestionPayload | None = None
    last_seq: int = 0
    outcome: MissionOutcome | None = None
    reason: str | None = None


def new_event(
    *,
    mission_id: str,
    seq: int,
    event_type: EventType,
    payload: BaseModel | dict[str, Any],
) -> EventEnvelope:
    body = payload.model_dump() if isinstance(payload, BaseModel) else payload
    return EventEnvelope(
        event_id=str(uuid4()),
        seq=seq,
        mission_id=mission_id,
        timestamp=isoformat_utc(),
        type=event_type,
        payload=body,
    )
