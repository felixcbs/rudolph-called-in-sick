"""The ten tools of Jarvis. Thin wrappers, every rule that must hold is checked here."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from finder.agent_memory import FAILED, MATCH, NOT_VISIBLE, UNSURE, AgentMemory, Photo
from finder.hall_map import area_names
from finder.language import NAMES, is_other_language
from finder.robot_jobs import WAKE_MODES, Job, PhotoKit, RobotJobs, check_step
from finder.stock import find_record, load_stock, record_text, recorded_place

MAX_TOOL_CALLS = 40
COLORS = set(
    "red blue green yellow gold white black brown orange silver grey gray purple pink".split()
)
AFTER_LIMIT = ("say", "update_tasks")
# the result of a started movement comes as an event, asking again in the same run is no use
NOT_AFTER_START = (
    "go_to_area", "move", "turn", "take_photos", "check_saved_photos", "look_now",
)  # fmt: skip

Say = Callable[[str, Photo | None], Awaitable[None]]
Propose = Callable[[str, str, str, Photo], Awaitable[str]]
LiveFrame = Callable[[], Any]


def _tool(name: str, text: str, fields: dict[str, Any], required: list[str]) -> dict[str, Any]:
    if name not in NO_WHY:
        fields, required = {"why": WHY, **fields}, ["why", *required]
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": text,
            "parameters": {"type": "object", "properties": fields, "required": required},
        },
    }


LOOKING_FOR = {
    "type": "string",
    "description": "The thing to look for, described by how it looks, for example "
    "'blue box with a white ribbon'. Only for this one movement and only what the active task "
    "searches for. Leave it empty in every other case, all objects are noted anyway.",
}
WHY = {
    "type": "string",
    "description": "One short sentence for the log on the page, in the language named under "
    "LANGUAGE and in plain words without tool names: what you conclude from the news and what "
    "you do next because of it.",
}
NO_WHY = ("say", "update_tasks")
WAKE_WHEN = {
    "type": "string",
    "enum": list(WAKE_MODES),
    "description": "found_or_done (default): event at a confirmed hit, else after all photos. "
    "done: one event after all photos. each: one event per photo.",
}


def tool_schemas() -> list[dict[str, Any]]:
    area = {"type": "string", "enum": area_names()}
    return [
        _tool(
            "go_to_area",
            "Walk to an area. Returns 'started' at once, the result comes later as an event. "
            "A new movement replaces the running one. With take_photos the area is photographed "
            "after the arrival and you get one event for both.",
            {
                "area": area,
                "take_photos": {"type": "boolean"},
                "looking_for": LOOKING_FOR,
                "wake_when": WAKE_WHEN,
            },
            ["area", "take_photos"],
        ),
        _tool(
            "move",
            "Small side step forward or back, 0.3 to 3 m, only on a free way. "
            "Returns 'started' at once, the result comes as an event.",
            {
                "direction": {"type": "string", "enum": ["forward", "back"]},
                "meters": {"type": "number"},
            },
            ["direction", "meters"],
        ),
        _tool(
            "turn",
            "Turn on the spot. Without degrees left and right are 90. "
            "Returns 'started' at once, the result comes as an event.",
            {
                "direction": {"type": "string", "enum": ["left", "right", "around"]},
                "degrees": {"type": "number", "description": "1 to 180, for left or right"},
            },
            ["direction"],
        ),
        _tool(
            "take_photos",
            "Take new photos where the robot stands: the photo set of the area, or one photo in "
            "the current direction after a move or turn. Returns 'started' at once, the result "
            "comes as an event.",
            {"looking_for": LOOKING_FOR, "wake_when": WAKE_WHEN},
            [],
        ),
        _tool(
            "look_now",
            "Look through the camera right now, also while walking and without stopping. Answers "
            "at once with what is in view, use it for questions like 'what can you see?'. It does "
            "not count as checking an area.",
            {},
            [],
        ),
        _tool(
            "check_saved_photos",
            "Look for one thing on all photos taken so far. Answers with photo numbers and areas. "
            "Not visible there does not mean that the thing does not exist.",
            {
                "question": {
                    "type": "string",
                    "description": "The thing to look for, for example 'Christmas tree'",
                }
            },
            ["question"],
        ),
        _tool(
            "read_stock_record",
            "Read the stock record of an order or of a described box. Answers with the record or "
            "'no record'. The record can be wrong. Before the first walk of a search for a "
            "box or present, read it: the thing can belong to an order.",
            {
                "order": {"type": "string"},
                "description": {
                    "type": "string",
                    "description": "box and ribbon colour in English, for example "
                    "'blue box with white ribbon'",
                },
            },
            [],
        ),
        _tool(
            "propose_record_change",
            "Show the user a proposal to change the recorded place of an order, with the photo "
            "that shows the thing. Only his click on Approve changes the record. The decision "
            "comes as an event.",
            {
                "order": {"type": "string"},
                "area": area,
                "photo": {"type": "integer", "description": "photo number"},
            },
            ["order", "area", "photo"],
        ),
        _tool(
            "update_tasks",
            "Add or change tasks in your task list. Tasks you do not name stay as they are. "
            "Only one task is active, the one active before becomes paused.",
            {
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer", "description": "leave out for a new task"},
                            "title": {
                                "type": "string",
                                "description": "short, only what is to be done, no progress notes",
                            },
                            "status": {
                                "type": "string",
                                "enum": ["open", "active", "paused", "done"],
                            },
                            "result": {
                                "type": "string",
                                "description": "always give it with done: what came out, for "
                                "example the area where the thing is",
                            },
                        },
                        "required": ["status"],
                    },
                }
            },
            ["tasks"],
        ),
        _tool(
            "say",
            "Write to the user, in the language named under LANGUAGE. This is the only way to "
            "reach him, other text is not shown. Add a photo number to show that photo.",
            {
                "text": {"type": "string"},
                "photo": {"type": "integer", "description": "photo number, optional"},
            },
            ["text"],
        ),
    ]


class AgentTools:
    def __init__(
        self,
        memory: AgentMemory,
        jobs: RobotJobs,
        kit: PhotoKit,
        *,
        say: Say,
        propose: Propose,
        live_frame: LiveFrame = lambda: None,
        outdated: Callable[[], bool] = lambda: False,
    ) -> None:
        self.memory = memory
        self.jobs = jobs
        self.kit = kit
        self._say = say
        self._propose = propose
        self._live_frame = live_frame
        self.outdated = outdated
        self.held = False
        self.calls = 0
        self.said = 0
        self.used = 0
        self.locked = False
        self.started = False
        self.language = "en"
        self.refused_language = False
        self.may_look = True

    def new_run(self, *, from_user: bool = True) -> None:
        self.refused_language = False
        self.said = 0
        self.used = 0
        self.started = False
        self.held = False
        # the live picture answers a question of the user, it is no way to wait for an event
        self.may_look = from_user

    def _start(self, job: Job, work: Any) -> str:
        self.started = True
        task = self.memory.active_task()
        job.task_id = None if task is None else task.id
        started = self.jobs.start(job, work)
        return f"{started}. It is not done yet. The result comes as an event, end this run"

    def at_limit(self) -> bool:
        return self.calls >= MAX_TOOL_CALLS

    def schemas(self) -> list[dict[str, Any]]:
        return [row for row in tool_schemas() if not self.refused(row["function"]["name"])]

    def refused(self, name: str) -> str | None:
        """Why a tool is not offered at this point of the run."""
        if self.at_limit() and name not in AFTER_LIMIT:
            return f"error: {MAX_TOOL_CALLS} tool calls are used, ask the user how to go on"
        if self.started and name in NOT_AFTER_START:
            return "error: a movement was started in this run, wait for its event"
        if name == "look_now" and not self.may_look:
            return "error: the live picture is only for a question of the user, once per message"
        return None

    async def run(self, name: str, args: dict[str, Any]) -> str:
        handler = {
            "go_to_area": self.go_to_area,
            "move": self.move,
            "turn": self.turn,
            "take_photos": self.take_photos,
            "look_now": self.look_now,
            "check_saved_photos": self.check_saved_photos,
            "read_stock_record": self.read_stock_record,
            "propose_record_change": self.propose_record_change,
            "update_tasks": self.update_tasks,
            "say": self.say,
        }.get(name)
        if handler is None:
            return f"error: there is no tool {name}"
        refused = self.refused(name)
        if refused:
            return refused
        self.calls += 1
        self.used += 1
        try:
            return await handler(args)
        except Exception as exc:
            return f"error: {type(exc).__name__}: {exc}"

    def _refuse_movement(self) -> str | None:
        if self.locked:
            return "error: the user stopped the robot, wait for his next message"
        reason = self.jobs.refuse()
        return f"error: {reason}" if reason else None

    @staticmethod
    def _photo_fields(args: dict[str, Any]) -> dict[str, str]:
        wake = str(args.get("wake_when") or WAKE_MODES[0])
        return {
            "looking_for": str(args.get("looking_for") or "").strip(),
            "wake_when": wake if wake in WAKE_MODES else WAKE_MODES[0],
        }

    async def go_to_area(self, args: dict[str, Any]) -> str:
        refused = self._refuse_movement()
        if refused:
            return refused
        area = str(args.get("area") or "").strip().lower()
        if area not in area_names():
            return f"error: unknown area, the areas are {', '.join(area_names())}"
        photos = bool(args.get("take_photos"))
        fields = self._photo_fields(args)
        running = self.jobs.active()
        if (
            running is not None
            and (running.kind, running.area, running.take_photos) == ("go_to_area", area, photos)
            and running.looking_for == fields["looking_for"]
        ):
            return f"already running: {running.label}"
        job = self.jobs.new_job(
            "go_to_area", f"go to {area}", area=area, take_photos=photos, **fields
        )
        return self._start(job, self.jobs.go_to_area)

    async def move(self, args: dict[str, Any]) -> str:
        refused = self._refuse_movement()
        if refused:
            return refused
        direction = str(args.get("direction") or "")
        meters, wrong = check_step(direction, args.get("meters"))
        if wrong:
            return f"error: {wrong}"
        job = self.jobs.new_job("move", f"{abs(meters):g} m {direction}")
        return self._start(job, lambda row: self.jobs.move(row, meters))

    async def turn(self, args: dict[str, Any]) -> str:
        refused = self._refuse_movement()
        if refused:
            return refused
        direction = str(args.get("direction") or "")
        if direction not in {"left", "right", "around"}:
            return "error: direction must be left, right or around"
        degrees = None
        if args.get("degrees") is not None and direction != "around":
            degrees = abs(float(args["degrees"]))
            if not 1.0 <= degrees <= 180.0:
                return "error: degrees must be between 1 and 180"
        label = f"turn {direction}" + (f" {degrees:g} degrees" if degrees else "")
        job = self.jobs.new_job("turn", label)
        return self._start(job, lambda row: self.jobs.turn(row, direction, degrees))

    async def take_photos(self, args: dict[str, Any]) -> str:
        refused = self._refuse_movement()
        if refused:
            return refused
        job = self.jobs.new_job(
            "take_photos", "take photos", take_photos=True, **self._photo_fields(args)
        )
        return self._start(job, self.jobs.take_photos)

    async def look_now(self, args: dict[str, Any]) -> str:
        del args
        self.may_look = False
        frame = self._live_frame()
        if frame is None:
            return "error: there is no live picture at the moment"
        return await self.kit.look_live(frame)

    async def check_saved_photos(self, args: dict[str, Any]) -> str:
        question = str(args.get("question") or "").strip()
        if not question:
            return "error: question is missing"
        photos = list(self.memory.photos)
        if not photos:
            return "there are no photos yet"

        async def one(photo: Photo):
            return photo.look_for(question) or await self.kit.check_photo(photo, question)

        looks = await asyncio.gather(*(one(photo) for photo in photos))
        rows: list[str] = []
        empty: list[str] = []
        for photo, look in zip(photos, looks, strict=True):
            if look.status == NOT_VISIBLE:
                empty.append(f"{photo.number} ({photo.area})")
            elif look.status == FAILED:
                rows.append(f"photo {photo.number}, {photo.area}: the check failed, no answer")
            else:
                rows.append(f"photo {photo.number}, {photo.area}: {look.text()}")
        if empty:
            rows.append("not visible on photos " + ", ".join(empty))
        states = {look.status for look in looks}
        if UNSURE in states and MATCH not in states:
            rows.append("unsure is not 'not found': show that photo to the user and ask him")
        return "\n".join(rows)

    async def read_stock_record(self, args: dict[str, Any]) -> str:
        order = str(args.get("order") or "").strip()
        if order:
            row = await asyncio.to_thread(lambda: find_record(order=order))
            return self._record_line(row) if row else "no record"
        words = str(args.get("description") or "").lower().replace(",", " ").split()
        if not words:
            return "error: give an order or a description"
        named = COLORS.intersection(words)
        stock = await asyncio.to_thread(load_stock)
        rows = [
            self._record_line(row)
            for row in stock.get("records") or []
            if named and named <= {row.get("box_color"), row.get("ribbon")}
        ]
        return "\n".join(rows) or "no record, the thing belongs to no order"

    @staticmethod
    def _record_line(row: dict[str, Any]) -> str:
        order = f"order {row['order']}" if row.get("order") else "no order"
        return f"{order}: {record_text(row)}, recorded place: {recorded_place(row) or 'none'}"

    async def propose_record_change(self, args: dict[str, Any]) -> str:
        order = str(args.get("order") or "").strip()
        area = str(args.get("area") or "").strip().lower()
        photo = self.memory.photo(args.get("photo"))
        row = await asyncio.to_thread(lambda: find_record(order=order))
        if row is None:
            return "error: no record for this order"
        if area not in area_names():
            return "error: unknown area"
        if photo is None:
            return "error: there is no photo with this number"
        if photo.area != area:
            return f"error: photo {photo.number} was taken in {photo.area}, not in {area}"
        old = recorded_place(row) or "none"
        if old == area:
            return f"error: the record already says {area}"
        return await self._propose(order, old, area, photo)

    async def update_tasks(self, args: dict[str, Any]) -> str:
        rows = args.get("tasks")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            return "error: tasks must be a list"
        wrong = self.memory.update_tasks(rows)
        if wrong:
            return f"error: {wrong}"
        if not self.memory.live_tasks():
            return "no open tasks, nobody is searching for anything"
        return "tasks: " + ", ".join(
            f"[{row.id}] {row.title} ({row.status})" for row in self.memory.live_tasks()
        )

    async def say(self, args: dict[str, Any]) -> str:
        text = str(args.get("text") or "").strip()
        if not text:
            return "error: text is missing"
        if is_other_language(text, self.language) and not self.refused_language:
            self.refused_language = True  # only once per run, so that he can always answer
            return f"error: not shown, write it in {NAMES[self.language]}"
        photo = None
        if args.get("photo") is not None:
            photo = self.memory.photo(args["photo"])
            if photo is None:
                return "error: there is no photo with this number"
        if self.outdated():
            self.held = True  # he wrote meanwhile, both are answered together in the next run
            return "error: not shown, the user has written again"
        self.said += 1
        await self._say(text, photo)
        return "shown to the user"
