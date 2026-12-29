"""One chat session: an inbox, one agent run at a time, and a Stop that needs no model."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from finder.agent_graph import AgentCallFailed, AgentModel, GatewayAgentModel, JarvisAgent
from finder.agent_memory import AgentMemory, Photo
from finder.agent_tools import MAX_TOOL_CALLS, AgentTools
from finder.chat_command import is_stop
from finder.events import ChatMessagePayload, QuestionPayload
from finder.hall_map import area_entry, area_names, start_heading_deg, start_xy, walkway_length_m
from finder.language import NAMES, message_language
from finder.plant_map import render_search_map
from finder.robot_jobs import CHECKING, Job, PhotoKit, RobotJobs
from finder.stock import update_place
from finder.store import MissionRecord, MissionStore

TICK_S = 0.4
TRAIL_STEP_M = 0.05
MAP_PHOTO = "map_live"
STEP_CHARS = 400


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


@dataclass
class InboxEvent:
    kind: str
    lines: list[str]
    stops: int = 0


class ChatSession:
    def __init__(
        self,
        store: MissionStore,
        robot: Any,
        vision: Any,
        model: AgentModel | None = None,
        *,
        log_path: Path | None = None,
        live_frame: Callable[[], Any] = lambda: None,
    ) -> None:
        self.store = store
        self.robot = robot
        self.log_path = log_path
        self.record: MissionRecord | None = None
        self.memory = AgentMemory()
        self.jobs = RobotJobs(
            robot,
            lambda on_look: PhotoKit(
                robot,
                vision,
                self.memory,
                event_hook=self._emit,
                store_photo=self._store_photo,
                on_look=on_look,
            ),
            self.memory,
            self.post,
        )
        self.tools = AgentTools(
            self.memory,
            self.jobs,
            self.jobs.kit,
            say=self._agent_say,
            propose=self._propose,
            live_frame=live_frame,
            outdated=self._outdated,
        )
        self.agent = JarvisAgent(model or GatewayAgentModel(), self.tools, self._step)
        self.events: list[InboxEvent] = []
        self.thinking = False
        self.stopping = False
        self.driven: list[tuple[float, float]] = []
        self.proposal: str | None = None
        self.language = "en"
        self._wake = asyncio.Event()
        self._proposals = 0
        self._stops = 0
        self._run_stops = 0
        self._ready_said = False
        self._map_version = 0
        self._live_key: Any = None
        self._map_key: Any = None
        self._map_url: str | None = None
        self._loop_task: asyncio.Task[None] | None = None
        self._ticker: asyncio.Task[None] | None = None
        self._side_tasks: set[asyncio.Task[Any]] = set()

    # session record and chat lines

    def current_mission_id(self) -> str | None:
        if self.record is None or self.record.outcome is not None:
            return None
        return self.record.mission_id

    def _ensure_record(self) -> MissionRecord:
        if self.record is None or self.record.outcome is not None:
            self.record = self.store.create("chat session")
            self.record.chat_session = True
            self.record.status = "ready"
        return self.record

    async def _emit(self, event_type: str, payload: Any) -> None:
        await self.store.append_event(self._ensure_record(), event_type, payload)

    async def say(self, text: str, speaker: str = "Jarvis", photo: Photo | None = None) -> None:
        shown = text if photo is None else f"{text} (photo {photo.number} shown)"
        self.memory.add_chat(speaker, shown)
        await self._emit(
            "chat_message",
            ChatMessagePayload(
                text=text, speaker=speaker, photo_url=None if photo is None else photo.url
            ),
        )

    async def _agent_say(self, text: str, photo: Photo | None) -> None:
        await self.say(text, photo=photo)

    def _outdated(self) -> bool:
        """The user wrote or stopped while the model was answering."""
        return self._stops != self._run_stops or any(row.kind == "user" for row in self.events)

    async def _step(self, kind: str, text: str) -> None:
        """What he thinks and does, for the page. The agent does not get it back."""
        shown = text if len(text) <= STEP_CHARS else text[: STEP_CHARS - 1] + "…"
        await self._emit("agent_step", {"kind": kind, "text": shown})

    def _next_text(self) -> str:
        german = self.language == "de"
        job = self.jobs.active()
        if self.events:
            return "neue Ereignisse bearbeiten" if german else "handle the news that came in"
        if self.tools.locked:
            return "stehen bleiben, bis du schreibst" if german else "stand still until you write"
        if self.proposal and not self.tools.started:
            return "auf deinen Klick warten" if german else "wait for your click"
        if job is not None:
            return self._after_movement(job, german)
        return "auf deine Nachricht warten" if german else "wait for your message"

    @staticmethod
    def _after_movement(job: Job, german: bool) -> str:
        if job.take_photos:
            what = f"'{job.looking_for}'" if job.looking_for else ""
            if german:
                return f"auf den Fotos {what} suchen" if what else "die Fotos ansehen"
            return f"look for {what} on the photos" if what else "look at the photos"
        if job.kind == "go_to_area":
            if german:
                return f"in {job.area} ankommen, dann entscheiden"
            return f"arrive in {job.area}, then decide"
        if german:
            return "die Bewegung beenden, dann entscheiden"
        return "finish this small move, then decide"

    def _store_photo(self, photo: Photo) -> str:
        record = self._ensure_record()
        photo_id = f"photo_{photo.number}"
        record.photos[photo_id] = photo.item["jpeg"]
        return f"/missions/{record.mission_id}/photos/{photo_id}"

    # messages

    def start(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._agent_loop())
        if self._ticker is None or self._ticker.done():
            self._ticker = asyncio.create_task(self._live_loop())

    async def close(self) -> None:
        for task in (self._loop_task, self._ticker, *self._side_tasks):
            if task is not None:
                task.cancel()

    async def handle(self, text: str) -> dict[str, Any]:
        """Take the message and return at once. The answer comes through the event stream."""
        message = text.strip()
        if not message:
            return {"ok": False, "detail": "empty message"}
        print(f"{_stamp()} chat received", flush=True)
        record = self._ensure_record()
        self.start()
        if is_stop(message):
            return await self.stop(message)
        self.language = message_language(message, self.language)
        self.tools.language = self.language
        await self.say(message, "You")
        self.post("user", [f'user message: "{message}"'])
        await self._publish_live()
        return {"ok": True, "mission_id": record.mission_id, "command": "message", "reply": ""}

    async def stop(self, message: str = "stop") -> dict[str, Any]:
        """Stop works without the model. The agent only hears about it afterwards."""
        record = self._ensure_record()
        self.start()
        self._stops += 1
        self.tools.locked = True
        self.stopping = True
        job = self.jobs.active()
        halted = self.jobs.halt("stopped")
        task = self.memory.pause_active()
        print(f"{_stamp()} stop sent", flush=True)
        await self.say(message, "You")
        await self._publish_live()
        self._later(self._after_stop(halted, job, task))
        return {"ok": True, "mission_id": record.mission_id, "command": "stop", "reply": ""}

    async def _after_stop(self, halted: asyncio.Task[None], job: Any, task: Any) -> None:
        text = "the user stopped the robot, it stands"
        try:
            await halted
        except Exception as exc:
            text = f"the user sent Stop, but it is not confirmed that the robot stands: {exc}"
        if halted is self.jobs._halt_task:
            self.stopping = False
        text += f", {job.label} was interrupted" if job is not None else ", nothing was running"
        if task is not None:
            text += f", task [{task.id}] {task.title} is paused"
        print(f"{_stamp()} robot stands after stop", flush=True)
        self.post("stopped", [f"{text}. Do not move before he writes again"])

    async def robot_ready(self) -> None:
        self.start()
        if not self._ready_said:
            self._ready_said = True
            if not self.events and not self.thinking and not self.memory.chat:
                await self.say("I am ready. What should I do?")
        if self.jobs.wanted_early:
            self.jobs.wanted_early = False
            self.post("ready", ["the robot is ready now, movements are possible"])

    async def release_robot(self) -> None:
        """The old mission route takes the robot over."""
        if self.jobs.active() is not None:
            self.tools.locked = True
            await self.jobs.halt("stopped")

    def busy(self) -> bool:
        return self.thinking or bool(self._wake.is_set()) or self.jobs.active() is not None

    # inbox and agent runs

    def post(self, kind: str, lines: list[str]) -> None:
        self.events.append(InboxEvent(kind, lines, self._stops))
        self._wake.set()

    def _later(self, work: Any) -> None:
        task = asyncio.create_task(work)
        self._side_tasks.add(task)
        task.add_done_callback(self._side_tasks.discard)

    async def _agent_loop(self) -> None:
        while True:
            await self._wake.wait()
            self.thinking = True
            self._wake.clear()
            news, self.events = self.events, []
            try:
                await self._run_agent(news)
            except Exception as exc:
                print(f"{_stamp()} agent run failed: {type(exc).__name__}: {exc}", flush=True)
                self.events = [*news, *self.events]
                await self.say(self._failure_text(exc))
            finally:
                self.thinking = False

    def _failure_text(self, exc: Exception) -> str:
        german = self.language == "de"
        if isinstance(exc, AgentCallFailed):
            if german:
                text = f"Mein Sprachmodell hat zweimal nicht geantwortet ({exc})"
                return f"{text}, bitte schreib noch einmal."
            return f"My language model did not answer twice ({exc}), please write again."
        name = type(exc).__name__
        if german:
            return f"Bei mir ist ein Fehler aufgetreten ({name}), bitte schreib noch einmal."
        return f"I had an internal error ({name}), please write again."

    async def _run_agent(self, news: list[InboxEvent]) -> None:
        from_user = any(event.kind == "user" for event in news)
        if any(event.kind == "user" and event.stops == self._stops for event in news):
            self.tools.locked = False  # he wrote after the last Stop
        if from_user:
            self.tools.calls = 0
        self.tools.new_run(from_user=from_user)
        self._run_stops = self._stops
        snapshot = self.snapshot(news)
        started = time.perf_counter()
        error = None
        try:
            text = await self.agent.run(snapshot)
            if from_user and not self.tools.said and text and self._outdated():
                self.tools.held = True
            if self.tools.held:
                self.events = [*self._with_done(news), *self.events]
                return
            if from_user and not self.tools.said and text:
                await self.say(text)
            elif text and not self.tools.used:
                await self._step("thinks", text)
            await self._step("next", self._next_text())
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            row = {
                "time": datetime.now(UTC).isoformat(),
                "woken_by": [event.kind for event in news],
                "duration_s": round(time.perf_counter() - started, 3),
                "snapshot": snapshot,
                "steps": self.agent.steps,
                "error": error,
            }
            await asyncio.to_thread(self._write_run, row)

    def _with_done(self, news: list[InboxEvent]) -> list[InboxEvent]:
        """The same events for the next run, with what was already done for them."""
        done = [
            f"{step['tool']}: {step['result'].partition('. The result comes')[0]}"
            for step in self.agent.steps
            if "tool" in step and step["tool"] != "say" and not step["result"].startswith("error")
        ]
        if not done:
            return news
        last = news[-1]
        lines = [*last.lines, "  already done for this, do not repeat it: " + " | ".join(done)]
        return [*news[:-1], InboxEvent(last.kind, lines, last.stops)]

    def _write_run(self, row: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        with self.log_path.open("a") as handle:
            handle.write(json.dumps(row, default=str) + "\n")

    def snapshot(self, news: list[InboxEvent]) -> str:
        now = self.jobs.now()
        if self.tools.locked:
            now += ". Stopped by the user"
        if self.proposal:
            now += f". Open proposal: {self.proposal}, waiting for his click"
        if self.tools.at_limit():
            now += f". {MAX_TOOL_CALLS} tool calls are used, ask the user how to go on"
        text = self.memory.snapshot([event.lines for event in news], now, self._distances())
        name = NAMES[self.language]
        return f"{text}\nLANGUAGE: the user writes {name}. Everything you write is in {name}"

    def _distances(self) -> dict[str, float]:
        pose = self.jobs.pose()
        here = self.jobs.place()
        if pose is None:
            return {}
        start = (pose["x"], pose["y"])
        return {
            name: walkway_length_m(start, area_entry(name))
            for name in area_names()
            if name != here
        }

    # proposal

    async def _propose(self, order: str, old: str, area: str, photo: Photo) -> str:
        if self.proposal:
            return f"error: a proposal is already open: {self.proposal}"
        record = self._ensure_record()
        self._proposals += 1
        self.proposal = f"order {order} from {old} to {area}"
        question = QuestionPayload(
            question_id=f"approve_location_{self._proposals}",
            text=f"Order {order}: change place from {old} to {area}?",
            options=["yes", "no"],
        )
        if self.language == "de":
            question.text = f"Auftrag {order}: Platz von {old} nach {area} ändern?"
        record.pending_question = question
        await self._emit(
            "proposal",
            {
                "type": "location",
                "question_id": question.question_id,
                "question": question.text,
                "old_value": old,
                "new_value": area,
                "status": "pending",
                "photo_url": photo.url,
            },
        )
        self._later(self._wait_for_click(record, question.question_id, order, old, area))
        return "the proposal is shown, the decision comes as an event"

    async def _wait_for_click(
        self, record: MissionRecord, question_id: str, order: str, old: str, area: str
    ) -> None:
        async with record.condition:
            await record.condition.wait_for(lambda: question_id in record.answers)
        approved = record.answers[question_id] in {"yes", "approve", "approved"}
        record.pending_question = None
        try:
            if approved:
                await asyncio.to_thread(lambda: update_place(place=area, order=order))
        except Exception as exc:
            self.post("failure", [f"the record of order {order} could not be written: {exc}"])
            approved = False
        else:
            word = "approved" if approved else "rejected"
            now = f"the record now says {area}" if approved else f"the record still says {old}"
            self.post(word, [f"the user {word} the change of order {order}, {now}"])
        self.proposal = None
        await self._emit(
            "proposal_decided",
            {
                "type": "location",
                "old_value": old,
                "new_value": area,
                "status": "approved" if approved else "rejected",
                "approved_by": "person",
            },
        )

    # live state for the page, never stored in the event list

    def status_text(self) -> str:
        job = self.jobs.active()
        running = getattr(self.robot, "simulation_running", None)
        parts = []
        if not getattr(self.robot, "ready", True):
            parts.append("Starting")
        elif self.jobs.broken or (callable(running) and not running()):
            parts.append("Simulation ended")
        elif self.stopping:
            parts.append("Stopping")
        elif job is not None:
            place = job.area or self.jobs.place()
            suffix = f" in {place}" if place else ""
            parts.append(
                {
                    "waiting": f"Starting: {job.label}",
                    "walking": f"Walking: {job.label}",
                    "turning": "Turning",
                    "photos": f"Taking photos{suffix}",
                    CHECKING: f"Checking photos{suffix}",
                }.get(job.phase, job.label)
            )
        if self.thinking or self._wake.is_set():
            parts.append("Thinking")
        if self.proposal:
            parts.append("Waiting for your approval")
        if not parts:
            parts.append("Stopped" if self.tools.locked else "Ready")
        return " · ".join(parts)

    async def _live_loop(self) -> None:
        while True:
            try:
                await self._publish_live(with_map=True)
            except Exception as exc:
                print(f"live state failed: {type(exc).__name__}: {exc}", flush=True)
            await asyncio.sleep(TICK_S)

    async def _publish_live(self, *, with_map: bool = False) -> None:
        record = self.record
        if record is None:
            return
        pose = self.jobs.pose()
        if pose is not None:
            point = (pose["x"], pose["y"])
            last = self.driven[-1] if self.driven else None
            if last is None or abs(point[0] - last[0]) + abs(point[1] - last[1]) > TRAIL_STEP_M:
                self.driven.append(point)
        if with_map:
            await self._render_map(record, pose)
        photo = self.memory.photos[-1] if self.memory.photos else None
        payload = {
            "status": self.status_text(),
            "tasks": self.memory.task_rows(),
            "checked": {name: check.text() for name, check in self.memory.checks.items()},
            "photo_url": self._map_url,
            "camera_url": None if photo is None else photo.url,
            "camera_area": None if photo is None else photo.area,
            "camera_number": None if photo is None else photo.number,
            "camera_time": None if photo is None else photo.item.get("time"),
        }
        if payload != self._live_key:
            self._live_key = payload
            self.store.set_live(record, payload)

    async def _render_map(self, record: MissionRecord, pose: dict[str, float] | None) -> None:
        kit = self.jobs.kit
        key = (
            None
            if pose is None
            else (round(pose["x"], 2), round(pose["y"], 2), round(pose["yaw_deg"])),
            kit.next_area,
            self.memory.version,
        )
        if key == self._map_key:
            return
        path = kit.planned_path_points() if pose is not None and kit.next_area else []
        labels = {name: check.text() for name, check in self.memory.checks.items()}
        markers = [
            (item.what, item.area, item.xy) for item in self.memory.findings if item.sure
        ]
        others = [
            (row.label(), row.name, row.xy) for row in self.memory.sightings if not row.hit
        ]
        image = await asyncio.to_thread(
            render_search_map,
            path_points=path,
            driven=list(self.driven),
            pose=pose
            or {"x": start_xy()[0], "y": start_xy()[1], "yaw_deg": start_heading_deg()},
            seen_cells=dict(kit.seen_cells),
            area_labels=labels,
            markers=markers,
            sightings=others,
        )
        self._map_key = key
        self._map_version += 1
        record.photos[MAP_PHOTO] = image
        self._map_url = f"/missions/{record.mission_id}/photos/{MAP_PHOTO}?v={self._map_version}"
