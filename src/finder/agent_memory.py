"""What Jarvis remembers in one session, and the short snapshot he gets per call.

Only facts from the user, the stock record and his own photos are kept here.
No coordinates and no places of objects from the hall map reach the snapshot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from finder.hall_map import area_names, areas
from finder.sightings import Sighting, merge, same_thing

TASK_STATES = ("open", "active", "paused", "done")
CHAT_LINES = 6
DONE_SHOWN = 3
HISTORY_SHOWN = 5
THINGS_PER_AREA = 10

MATCH = "match"
UNSURE = "unsure"
NOT_VISIBLE = "not visible"
OTHER_AREA = "through a door"
FAILED = "check failed"
SEEN = "seen"


def clock() -> str:
    return datetime.now().strftime("%H:%M")


def things_text(things: list[Sighting]) -> str:
    return "; ".join(
        f"{row.text()} (photo {', '.join(str(number) for number in sorted(row.photos))})"
        for row in things[-THINGS_PER_AREA:]
    )


@dataclass
class Look:
    """One vision answer for one photo and one request."""

    request: str
    status: str
    why: str = ""
    confidence: float = 0.0
    outside: list[str] = field(default_factory=list)
    note: str = ""
    xy: tuple[float, float] | None = None

    def text(self) -> str:
        sure = f"{self.confidence * 100:.0f} %"
        if self.status == MATCH:
            return f"{self.why}, {sure}, matches the request, second look confirmed"
        if self.status == UNSURE:
            return f"UNSURE: {self.why}, {sure}, {self.note or 'only partly visible'}"
        if self.status == OTHER_AREA:
            return f"{self.why}, {sure}, seen through a door, {self.note}"
        if self.status == FAILED:
            return "the photo check failed, no answer for this photo"
        if self.status == SEEN:
            return "nothing was searched for on this photo"
        return f"'{self.request}' not visible"


@dataclass
class Photo:
    number: int
    area: str
    time: str
    item: dict[str, Any]
    url: str | None = None
    looks: list[Look] = field(default_factory=list)
    described: bool = False

    def look_for(self, request: str) -> Look | None:
        wanted = request.strip().lower()
        for look in reversed(self.looks):
            if look.request.strip().lower() == wanted and look.status != FAILED:
                return look
        return None

    def line(self, look: Look) -> list[str]:
        return [f"  - photo {self.number}: {look.text()}"]


@dataclass
class Task:
    id: int
    title: str
    status: str = "open"
    paused_at: int = 0
    result: str = ""
    photos_before: int = 0


@dataclass
class Finding:
    what: str
    area: str
    photo: int
    sure: bool
    xy: tuple[float, float] | None = None


@dataclass
class AreaCheck:
    taken: int
    needed: int
    time: str

    def text(self) -> str:
        if self.taken >= self.needed:
            return f"checked {self.time}"
        return f"partly checked {self.time}, {self.taken} of {self.needed} photos"


class AgentMemory:
    def __init__(self) -> None:
        self.tasks: list[Task] = []
        self.photos: list[Photo] = []
        self.findings: list[Finding] = []
        self.sightings: list[Sighting] = []
        self.checks: dict[str, AreaCheck] = {}
        self.chat: list[dict[str, str]] = []
        self.version = 0
        self._pauses = 0

    # tasks

    def update_tasks(self, rows: list[dict[str, Any]]) -> str | None:
        """Change or add tasks. Tasks that are not named stay as they are."""
        for row in rows:
            status = str(row.get("status") or "open").strip().lower()
            if status not in TASK_STATES:
                return f"unknown status {status}, use {', '.join(TASK_STATES)}"
            title = str(row.get("title") or "").strip()
            task = self._find_task(row.get("id"), title)
            if task is None:
                if not title:
                    return "a new task needs a title"
                task = Task(len(self.tasks) + 1, title, photos_before=len(self.photos))
                self.tasks.append(task)
            elif title:
                task.title = title
            if status == "active":
                for other in self.tasks:
                    if other is not task and other.status == "active":
                        self._pause(other)
            if status == "paused" and task.status != "paused":
                self._pause(task)
            task.status = status
            task.result = ""
            if status == "done":
                task.result = str(row.get("result") or "").strip() or self._found_for(task)
        self.version += 1
        return None

    def _found_for(self, task: Task) -> str:
        """What was found while the task was open, in case the model gives no result."""
        return "; ".join(
            f"{row.what} found in {row.area}, photo {row.photo}"
            for row in self.findings
            if row.sure and row.photo > task.photos_before
        )

    def _find_task(self, task_id: Any, title: str) -> Task | None:
        for task in self.tasks:
            if task_id is not None and str(task.id) == str(task_id):
                return task
        for task in self.tasks:
            if title and task.title.lower() == title.lower() and task.status != "done":
                return task
        return None

    def _pause(self, task: Task) -> None:
        self._pauses += 1
        task.status = "paused"
        task.paused_at = self._pauses

    def active_task(self) -> Task | None:
        return next((task for task in self.tasks if task.status == "active"), None)

    def pause_active(self) -> Task | None:
        task = self.active_task()
        if task is not None:
            self._pause(task)
            self.version += 1
        return task

    def live_tasks(self) -> list[Task]:
        """The only tasks the model gets as tasks."""
        return [task for task in self.tasks if task.status != "done"]

    def task_rows(self) -> list[dict[str, Any]]:
        """For the page, with the last finished ones."""
        done = [task for task in self.tasks if task.status == "done"][-DONE_SHOWN:]
        return [
            {"id": task.id, "title": task.title, "status": task.status}
            for task in self.tasks
            if task.status != "done" or task in done
        ]

    # photos and findings

    def add_photo(self, area: str, item: dict[str, Any]) -> Photo:
        photo = Photo(number=len(self.photos) + 1, area=area, time=clock(), item=item)
        self.photos.append(photo)
        self.version += 1
        return photo

    def photo(self, number: Any) -> Photo | None:
        try:
            index = int(number)
        except (TypeError, ValueError):
            return None
        return self.photos[index - 1] if 1 <= index <= len(self.photos) else None

    def add_finding(self, photo: Photo, look: Look) -> bool:
        """True when this is a new finding, or an unsure one that is sure now."""
        if look.status not in {MATCH, UNSURE} or not look.request:
            return False
        sure = look.status == MATCH
        for known in self.findings:
            if known.what.lower() == look.request.lower() and known.area == photo.area:
                if known.sure or not sure:
                    return False
                known.sure, known.photo, known.xy = True, photo.number, look.xy
                self.version += 1
                return True
        self.findings.append(
            Finding(look.request, photo.area, photo.number, sure, look.xy if sure else None)
        )
        self.version += 1
        return True

    def add_sighting(self, new: Sighting) -> Sighting:
        """The same thing on several photos stays one entry."""
        near = [known for known in self.sightings if same_thing(known, new)]
        self.version += 1
        if not near:
            self.sightings.append(new)
            return new
        known = min(near, key=lambda row: math.dist(row.xy, new.xy))
        merge(known, new)
        return known

    def things_in(self, area: str, photos: list[int] | None = None) -> list[Sighting]:
        return [
            row
            for row in self.sightings
            if row.area == area and (photos is None or set(photos) & set(row.photos))
        ]

    def mark_area(self, area: str, taken: int, needed: int) -> None:
        old = self.checks.get(area)
        if old is not None and old.taken >= old.needed and taken < needed:
            return
        self.checks[area] = AreaCheck(taken, needed, clock())
        self.version += 1

    def add_chat(self, speaker: str, text: str) -> None:
        self.chat.append({"speaker": speaker, "text": text})
        self.chat = self.chat[-CHAT_LINES:]

    # snapshot

    def _tasks_line(self) -> str:
        if not self.live_tasks():
            return "none, nobody is searching for anything"
        last = max((task.paused_at for task in self.tasks if task.status == "paused"), default=0)
        rows = []
        for task in self.live_tasks():
            state = task.status
            if state == "paused" and task.paused_at == last:
                state = "paused, paused last"
            rows.append(f"[{task.id}] {task.title} ({state})")
        return ", ".join(rows)

    def _history_lines(self) -> list[str]:
        done = [task for task in self.tasks if task.status == "done"][-HISTORY_SHOWN:]
        if not done:
            return []
        rows = "; ".join(f"{task.title}: {task.result or 'finished'}" for task in done)
        return [f"HISTORY (finished, only for questions about the past): {rows}"]

    def _areas_line(self, distances: dict[str, float]) -> str:
        rows = []
        info = areas()
        for name in area_names():
            check = self.checks.get(name)
            text = f"{name} {check.text() if check else 'not checked'}"
            if name in distances:
                text += f", {distances[name]:.1f} m away"
            via = info[name].get("via")
            if via:
                text += f", reached through {via}"
            rows.append(text)
        return "; ".join(rows)

    def _seen_lines(self) -> list[str]:
        rows = [
            f"{item.what}, {item.area}, photo {item.photo}" + ("" if item.sure else " (unsure)")
            for item in self.findings
        ]
        lines = ["SEEN: " + ("; ".join(rows) if rows else "nothing confirmed yet")]
        for area in area_names():
            things = self.things_in(area)
            if things:
                lines.append(f"  objects in {area}: {things_text(things)}")
        return lines

    def snapshot(self, news: list[list[str]], now: str, distances: dict[str, float]) -> str:
        lines: list[str] = []
        for event in news:
            lines.append("NEW: " + event[0])
            lines.extend(event[1:])
        lines.append("TASKS: " + self._tasks_line())
        lines.append("NOW: " + now)
        lines.extend(self._history_lines())
        lines.append("AREAS: " + self._areas_line(distances))
        lines.extend(self._seen_lines())
        lines.append(f"PHOTOS: {len(self.photos)} saved")
        lines.append("CHAT:")
        lines.extend(f"  {row['speaker']}: {row['text']}" for row in self.chat)
        return "\n".join(lines)
