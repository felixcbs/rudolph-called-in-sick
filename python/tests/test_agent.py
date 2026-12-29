"""Jarvis agent: inbox, wake rules, movement order, Stop. Fake model, no simulation."""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from finder.agent_tools import MAX_TOOL_CALLS
from finder.chat_session import ChatSession
from finder.hall_map import area_entry, area_names, areas, start_xy, walkway_path
from finder.language import message_language
from finder.motion_loop import RobotFell
from finder.plant_live import GotoFailed, LivePlantRobot
from finder.plant_mission import plant_store
from finder.plant_search import photos_needed
from finder.plant_vision import LookResult, SceneObject, SceneResult, TargetResult
from finder.vision import encode_jpeg


class WalkingRobot:
    """Walks in real time, sends stops slowly and complains when two workers overlap."""

    def __init__(self, *, speed: float = 8.0, stop_s: float = 0.0) -> None:
        self.x, self.y = start_xy()
        self.heading = 90.0
        self.speed = speed
        self.stop_s = stop_s
        self.interrupt = False
        self.ready = True
        self.current: str | None = None
        self.captures = 0
        self.stops = 0
        self.workers = 0
        self.overlaps = 0
        self.arrivals: list[str] = []
        self.walk_error: Exception = RuntimeError("failed")
        self.photo_jpeg = encode_jpeg(np.zeros((24, 32, 3), dtype=np.uint8))

    def _walk(self, x: float, y: float) -> None:
        self.workers += 1
        self.overlaps += self.workers > 1
        try:
            for px, py in [*walkway_path((self.x, self.y), (x, y)), (x, y)]:
                while not self.interrupt:
                    dx, dy = px - self.x, py - self.y
                    left = math.hypot(dx, dy)
                    if left < 0.01:
                        break
                    self.heading = math.degrees(math.atan2(dy, dx))
                    step = min(left, self.speed * 0.01)
                    self.x += dx / left * step
                    self.y += dy / left * step
                    time.sleep(0.01)
        finally:
            self.workers -= 1

    def drive_to_area(self, area: str) -> None:
        self._walk(*area_entry(area))
        self.current = area
        if not self.interrupt:
            self.arrivals.append(area)

    def go_to(self, x: float, y: float) -> None:
        self._walk(x, y)

    def turn_to(self, heading_deg: float) -> None:
        self.heading = heading_deg

    def fail_walk(self, area: str) -> None:
        raise self.walk_error

    def capture(self) -> np.ndarray:
        self.captures += 1
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        frame[0, 0, 0] = self.captures
        return frame

    @property
    def last_jpeg(self) -> bytes:
        return self.photo_jpeg

    def stop(self) -> None:
        self.interrupt = True
        time.sleep(self.stop_s)
        self.stops += 1

    def pose(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "yaw_deg": self.heading}

    last_pose = pose


class Eyes:
    """Answers per photo number. Everything else is not visible."""

    def __init__(self, answers: dict[int, LookResult] | None = None) -> None:
        self.answers = answers or {}
        self.closeups = 0
        self.targets: list[str] = []

    async def describe_scene(self, image: np.ndarray, target: str = "") -> SceneResult:
        self.targets.append(target)
        answer = self.answers.get(int(image[0, 0, 0]), LookResult())
        return SceneResult(
            objects=[SceneObject(name="barrel", color="orange", bottom_y=0.8)],
            target=TargetResult(**answer.model_dump()) if target else None,
        )

    async def look(self, image: np.ndarray, request: str, *, closeup: bool = False) -> LookResult:
        assert closeup
        self.closeups += 1
        return LookResult(visible=True, confidence=0.9, why="close")


def call(name: str, **args: Any) -> dict[str, Any]:
    return {
        "id": f"call-{time.monotonic_ns()}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


class RuleModel:
    """rule(snapshot) gives the tool calls of the first answer. The second answer ends the run."""

    def __init__(self, rule: Any) -> None:
        self.rule = rule
        self.snapshots: list[str] = []
        self.failures = 0
        self.delay = 0.0

    async def complete(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        await asyncio.sleep(self.delay)
        if self.failures:
            self.failures -= 1
            raise TimeoutError
        if len(messages) > 2:
            return {"content": ""}
        self.snapshots.append(messages[1]["content"])
        return {"content": "", "tool_calls": self.rule(messages[1]["content"]) or None}


def make(rule: Any, robot: WalkingRobot | None = None, eyes: Eyes | None = None):
    model = RuleModel(rule)
    robot = robot or WalkingRobot()
    return ChatSession(plant_store(), robot, eyes or Eyes(), model), model, robot


async def until(check: Any, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        assert time.monotonic() < deadline, "timeout"
        await asyncio.sleep(0.01)


def news(snapshot: str) -> str:
    return snapshot.split("TASKS:")[0]


def texts(session: ChatSession, speaker: str = "Jarvis") -> list[str]:
    return [
        event.payload["text"]
        for event in session.record.events
        if event.type == "chat_message" and event.payload["speaker"] == speaker
    ]


@pytest.fixture(autouse=True)
def quiet(capsys):
    yield


async def test_slow_stop_never_blocks_the_event_loop() -> None:
    session, _model, robot = make(
        lambda text: [call("go_to_area", area="staging", take_photos=False)]
        if "go to" in news(text)
        else [],
        WalkingRobot(speed=0.5, stop_s=1.0),
    )
    gaps: list[float] = []

    async def watch() -> None:
        while True:
            before = time.monotonic()
            await asyncio.sleep(0.01)
            gaps.append(time.monotonic() - before)

    watcher = asyncio.create_task(watch())
    await session.handle("go to staging")
    await until(lambda: robot.workers == 1)
    begin = time.monotonic()
    await session.handle("stop")
    assert time.monotonic() - begin < 0.2
    assert robot.interrupt
    await until(lambda: "stopped the robot" in news(_model.snapshots[-1]))
    watcher.cancel()
    assert max(gaps) < 0.4
    await session.close()


async def test_go_stop_continue_stop_back_continue_arrives() -> None:
    def rule(text: str) -> list[dict]:
        new = news(text)
        if '"go to staging"' in new:
            return [
                call("update_tasks", tasks=[{"title": "go to staging", "status": "active"}]),
                call("go_to_area", area="staging", take_photos=False),
            ]
        if '"continue"' in new:
            assert "paused last" in text
            return [
                call("update_tasks", tasks=[{"id": 1, "status": "active"}]),
                call("go_to_area", area="staging", take_photos=False),
            ]
        if "1 meter back" in new:
            return [call("move", direction="back", meters=1)]
        if "arrived in staging" in new:
            return [call("update_tasks", tasks=[{"id": 1, "status": "done"}])]
        return []

    session, model, robot = make(rule, WalkingRobot(speed=1.5, stop_s=0.1))

    async def send(text: str, seen: str) -> None:
        count = len(model.snapshots)
        await session.handle(text)
        await until(lambda: any(seen in news(row) for row in model.snapshots[count:]))

    await session.handle("go to staging")
    await until(lambda: robot.workers == 1)
    await asyncio.sleep(1.0)
    await send("stop", "go to staging was interrupted")
    assert session.memory.tasks[0].status == "paused"
    await session.handle("continue")
    await until(lambda: robot.workers == 1)
    await asyncio.sleep(0.3)
    await send("stop", "go to staging was interrupted")
    await send("1 meter back", "1 m back finished")
    assert "Interrupted walk, not finished: go to staging" in model.snapshots[-1]
    assert robot.arrivals == []
    await send("continue", "arrived in staging")
    assert robot.arrivals == ["staging"]
    assert robot.overlaps == 0
    await until(lambda: session.memory.tasks[0].status == "done")
    await session.close()


def sure(**fields: Any) -> LookResult:
    return LookResult(visible=True, confidence=0.9, why="blue box, white ribbon", **fields)


def photo_rule(wake_when: str):
    def rule(text: str) -> list[dict]:
        if "user message" in news(text):
            return [
                call(
                    "go_to_area",
                    area="staging",
                    take_photos=True,
                    looking_for="blue box",
                    wake_when=wake_when,
                )
            ]
        return []

    return rule


async def test_arrival_with_photos_gives_one_event_after_the_set(monkeypatch) -> None:
    session, model, robot = make(photo_rule("found_or_done"))
    await session.handle("find the blue box")
    await until(lambda: len(model.snapshots) == 2)
    needed = photos_needed("staging")
    assert robot.captures == needed
    assert f"photos done in staging, {needed} of {needed}" in news(model.snapshots[1])
    assert "'blue box' not visible" in news(model.snapshots[1])
    assert "arrived" not in "".join(model.snapshots)
    assert "staging checked" in model.snapshots[1]
    await asyncio.sleep(0.2)
    assert len(model.snapshots) == 2
    await session.close()


@pytest.fixture
def in_area(monkeypatch):
    monkeypatch.setattr("finder.robot_jobs.object_is_unresolved", lambda *_a, **_k: False)
    monkeypatch.setattr("finder.robot_jobs.object_in_photographed_area", lambda *_a, **_k: True)


async def test_confirmed_hit_wakes_at_once_and_skips_the_rest(in_area) -> None:
    eyes = Eyes({1: sure()})
    session, model, robot = make(photo_rule("found_or_done"), eyes=eyes)
    await session.handle("find the blue box")
    await until(lambda: len(model.snapshots) == 2)
    assert "found in staging" in news(model.snapshots[1])
    assert "second look confirmed" in news(model.snapshots[1])
    assert eyes.closeups == 1
    await until(lambda: session.jobs.active() is None)
    assert robot.captures < photos_needed("staging") or photos_needed("staging") == 1
    assert len(model.snapshots) == 2
    assert any(event.type == "finding" for event in session.record.events)
    await session.close()


async def test_partly_visible_is_unsure_and_never_a_hit(in_area) -> None:
    session, model, _robot = make(photo_rule("found_or_done"), eyes=Eyes({1: sure(cut_off=True)}))
    await session.handle("find the blue box")
    await until(lambda: len(model.snapshots) == 2)
    assert "photo 1: UNSURE" in news(model.snapshots[1])
    assert "blue box, staging, photo 1 (unsure)" in model.snapshots[1]
    await session.close()


async def test_message_while_walking_does_not_stop_and_events_are_collected() -> None:
    def rule(text: str) -> list[dict]:
        if "go to" in news(text):
            return [call("go_to_area", area="staging", take_photos=False)]
        if "what did you find" in news(text):
            return [call("say", text="Nothing yet.")]
        return []

    session, model, robot = make(rule, WalkingRobot(speed=3.0))
    await session.handle("go to staging")
    await until(lambda: robot.workers == 1)
    model.delay = 0.3
    await session.handle("what did you find so far?")
    await until(lambda: session.thinking and not session.events)
    await session.handle("and one more thing")
    await session.handle("and another one")
    await until(lambda: robot.arrivals == ["staging"])
    assert robot.stops == 0
    assert "Nothing yet." in texts(session)
    await until(lambda: any("and another one" in news(row) for row in model.snapshots))
    both = next(row for row in model.snapshots if "and another one" in news(row))
    assert "and one more thing" in news(both)
    await session.close()


async def test_failed_model_call_is_repeated_once_and_keeps_the_events() -> None:
    session, model, _robot = make(lambda _text: [])
    model.failures = 1
    await session.handle("hello")
    await until(lambda: len(model.snapshots) == 1)
    assert texts(session) == []
    model.failures = 2
    await session.handle("first question")
    await until(lambda: len(texts(session)) == 1)
    assert "twice" in texts(session)[0]
    await session.handle("second question")
    await until(lambda: len(model.snapshots) == 2)
    assert "first question" in news(model.snapshots[1])
    assert "second question" in news(model.snapshots[1])
    await session.close()


async def test_no_movement_after_stop_until_the_user_writes_again() -> None:
    session, model, robot = make(
        lambda text: [call("go_to_area", area="staging", take_photos=False)]
        if "user message" in news(text)
        else []
    )
    await session.handle("go to staging")
    await session.handle("stop")
    await until(lambda: any("stopped the robot" in news(row) for row in model.snapshots))
    await asyncio.sleep(0.2)
    assert robot.arrivals == [] and robot.workers == 0
    assert session.tools.locked
    await session.handle("go on")
    await until(lambda: robot.arrivals == ["staging"])
    await session.close()


async def test_only_a_click_changes_the_record(monkeypatch) -> None:
    written: list[dict] = []
    monkeypatch.setattr(
        "finder.chat_session.update_place", lambda **fields: written.append(fields)
    )
    session, _model, _robot = make(lambda _text: [])
    await session.handle("hello")
    area = next(name for name in area_names() if name != "staging")
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    photo = session.memory.add_photo(area, {"frame": frame, "jpeg": b"x"})
    wrong = await session.tools.run(
        "propose_record_change", {"order": "2412", "area": "staging", "photo": photo.number}
    )
    assert wrong.startswith("error")
    for number, answer in ((1, "no"), (2, "yes")):
        shown = await session.tools.run(
            "propose_record_change", {"order": "2412", "area": area, "photo": photo.number}
        )
        assert "shown" in shown
        await session.handle("yes")
        await asyncio.sleep(0.05)
        assert session.proposal and len(written) == 0
        question = session.record.pending_question.question_id
        assert question == f"approve_location_{number}"
        async with session.record.condition:
            session.record.answers[question] = answer
            session.record.condition.notify_all()
        await until(lambda: session.proposal is None)
    assert written == [{"place": area, "order": "2412"}]
    await session.close()


async def test_tool_limit_then_only_the_user_can_go_on() -> None:
    session, _model, _robot = make(lambda _text: [])
    for _ in range(MAX_TOOL_CALLS):
        await session.tools.run("read_stock_record", {"order": "2412"})
    assert "ask the user" in await session.tools.run("check_saved_photos", {"question": "tree"})
    names = {row["function"]["name"] for row in session.tools.schemas()}
    assert names == {"say", "update_tasks"}
    assert "ask the user" in session.snapshot([])


async def test_snapshot_and_tools_know_no_object_places() -> None:
    session, model, _robot = make(lambda _text: [])
    await session.handle("hello")
    await until(lambda: len(model.snapshots) == 1)
    known = (model.snapshots[0] + json.dumps(session.tools.schemas())).lower()
    for word in ("santa", "standing-barrel", "fallen barrel", "table", "yaw", "heading"):
        assert word not in known
    assert "not checked" in known and "m away" in known
    session.memory.checks.clear()
    await session.close()


async def test_live_state_is_not_stored_as_event() -> None:
    session, _model, robot = make(
        lambda text: [call("go_to_area", area="staging", take_photos=False)]
        if "go to" in news(text)
        else []
    )
    await session.handle("go to staging")
    await until(lambda: robot.arrivals == ["staging"])
    await until(lambda: (session.record.live or {}).get("photo_url"))
    assert all(event.type != "search_update" for event in session.record.events)
    assert "tasks" in session.record.live and "status" in session.record.live
    await session.close()


async def test_a_started_movement_is_not_replaced_or_polled_in_the_same_run() -> None:
    results: list[str] = []

    class Polling(RuleModel):
        async def complete(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
            results.extend(row["content"] for row in messages[-2:] if row["role"] == "tool")
            names = {row["function"]["name"] for row in tools}
            if len(messages) == 2 and "user message" in messages[1]["content"]:
                go = call("go_to_area", area="staging", take_photos=False)
                return {"content": "", "tool_calls": [go]}
            if len(messages) == 4:
                assert "check_saved_photos" not in names and "say" in names
                poll = [
                    call("check_saved_photos", question="x"),
                    call("move", direction="back", meters=1),
                ]
                return {"content": "", "tool_calls": poll}
            return {"content": ""}

    robot = WalkingRobot()
    session = ChatSession(plant_store(), robot, Eyes(), Polling(None))
    await session.handle("go to staging")
    await until(lambda: robot.arrivals == ["staging"])
    assert robot.stops == 0
    assert sum("wait for its event" in row for row in results) == 2
    await session.close()


async def test_stock_description_gives_only_fitting_records() -> None:
    session, _model, _robot = make(lambda _text: [])
    read = session.tools.read_stock_record
    assert (await read({"description": "christmas tree"})).startswith("no record")
    assert (await read({"description": "green box with white ribbon"})).startswith("no record")
    fitting = await read({"description": "blue present with the white ribbon"})
    assert fitting.startswith("order 2412") and "\n" not in fitting
    assert await read({"order": "9999"}) == "no record"


async def test_thoughts_actions_and_next_step_are_shown_but_not_given_back() -> None:
    def rule(text: str) -> list[dict]:
        if "user message" in news(text):
            return [
                call(
                    "go_to_area",
                    why="Staging is closest, so I look there first.",
                    area="staging",
                    take_photos=True,
                    looking_for="blue box",
                )
            ]
        return []

    session, model, _robot = make(rule)
    await session.handle("find the blue box")
    await until(lambda: len(model.snapshots) == 2 and not session.thinking)
    steps = [
        (event.payload["kind"], event.payload["text"])
        for event in session.record.events
        if event.type == "agent_step"
    ]
    assert [kind for kind, _text in steps] == ["thinks", "does", "next", "next"]
    assert steps[0][1] == "Staging is closest, so I look there first."
    assert steps[1][1] == "go to staging, take photos there and look for 'blue box'"
    assert steps[2][1] == "look for 'blue box' on the photos"
    assert steps[3][1] == "wait for your message"
    assert "movement 1" not in "".join(model.snapshots)
    assert "Staging is closest" not in model.snapshots[1]
    needs_why = {
        row["function"]["name"]
        for row in session.tools.schemas()
        if "why" in row["function"]["parameters"]["required"]
    }
    assert "go_to_area" in needs_why and not needs_why & {"say", "update_tasks"}
    await session.close()


@pytest.mark.parametrize(
    ("text", "before", "language"),
    [
        ("geh nach staging", "en", "de"),
        ("1 Meter zurück", "en", "de"),
        ("Wo ist der Weihnachtsbaum?", "en", "de"),
        ("Such das blaue Geschenk in packing oder blocked stock", "en", "de"),
        ("weiter", "en", "de"),
        ("go to staging", "de", "en"),
        ("1 meter back", "de", "en"),
        ("turn left", "de", "en"),
        ("find Santa", "de", "en"),
        ("what did you find so far?", "de", "en"),
        ("staging", "de", "de"),
        ("staging", "en", "en"),
        ("ok", "de", "de"),
    ],
)
def test_language_of_a_message(text: str, before: str, language: str) -> None:
    assert message_language(text, before) == language


async def test_answer_in_the_wrong_language_is_not_shown() -> None:
    session, model, _robot = make(lambda _text: [])
    await session.handle("turn left")
    await until(lambda: len(model.snapshots) == 1 and not session.thinking)
    assert "Everything you write is in English" in model.snapshots[0]
    refused = await session.tools.say({"text": "Drehe nach links und warte."})
    assert refused == "error: not shown, write it in English"
    assert "shown" in await session.tools.say({"text": "Turning left."})
    assert texts(session) == ["Turning left."]
    await session.handle("geh nach staging")
    await until(lambda: len(model.snapshots) == 2 and not session.thinking)
    assert "Everything you write is in German" in model.snapshots[1]
    refused = await session.tools.say({"text": "I am going to staging now."})
    assert refused == "error: not shown, write it in German"
    assert "shown" in await session.tools.say({"text": "Ich gehe jetzt nach staging."})
    await session.close()


# finished tasks, one search per movement, outdated answers


async def test_finished_task_is_history_and_its_search_ends(in_area) -> None:
    def rule(text: str) -> list[dict]:
        new = news(text)
        if "find the tree" in new:
            return [
                call("update_tasks", tasks=[{"title": "Find the tree", "status": "active"}]),
                call("go_to_area", area="staging", take_photos=True, looking_for="tree"),
            ]
        if "found in staging" in new:
            done = {"id": 1, "status": "done", "result": "in staging, photo 1"}
            return [call("update_tasks", tasks=[done])]
        if "go to rework" in new:
            return [
                call("update_tasks", tasks=[{"title": "Go to rework", "status": "active"}]),
                call("go_to_area", area="rework", take_photos=True),
            ]
        return []

    eyes = Eyes({1: LookResult(visible=True, confidence=0.9, why="green tree")})
    session, model, _robot = make(rule, eyes=eyes)
    await session.handle("find the tree")
    await until(lambda: any("found in staging" in news(row) for row in model.snapshots))
    await until(lambda: session.memory.tasks[0].status == "done" and not session.thinking)
    searched = len(eyes.targets)
    await session.handle("go to rework")
    await until(lambda: any("photos done in rework" in news(row) for row in model.snapshots))
    last = model.snapshots[-1]
    tasks = next(row for row in last.splitlines() if row.startswith("TASKS:"))
    assert "Go to rework" in tasks and "tree" not in tasks.lower()
    assert "HISTORY" in last and "Find the tree: in staging, photo 1" in last
    assert "nothing was searched for" in news(last) and "not visible" not in news(last)
    assert set(eyes.targets[:searched]) == {"tree"}
    assert set(eyes.targets[searched:]) == {""}
    await session.close()


async def test_same_object_on_several_photos_is_one_entry_inside_the_area() -> None:
    session, model, _robot = make(photo_rule("found_or_done"))
    await session.handle("find the blue box")
    await until(lambda: any("photos done" in news(row) for row in model.snapshots))
    rows = session.memory.sightings
    assert rows and len({tuple(row.photos) for row in rows}) == len(rows)
    bounds = areas()["staging"]
    for row in rows:
        assert bounds["min_x"] <= row.xy[0] <= bounds["max_x"]
        assert bounds["min_y"] <= row.xy[1] <= bounds["max_y"]
    await session.close()


async def test_outdated_answer_is_held_back_and_both_messages_are_handled_together() -> None:
    def rule(text: str) -> list[dict]:
        both = "first" in news(text) and "continue" in news(text)
        return [call("say", text="Both answered." if both else "Let me know if I should go on.")]

    session, model, _robot = make(rule)
    model.delay = 0.3
    await session.handle("first")
    await until(lambda: session.thinking and len(model.snapshots) == 0 and not session.events)
    await session.handle("continue")
    await until(lambda: texts(session) != [])
    assert texts(session) == ["Both answered."]
    assert '"first"' in news(model.snapshots[-1]) and '"continue"' in news(model.snapshots[-1])
    await session.close()


# stop during a turn, failed walk


def test_stop_ends_a_turn_without_waiting_for_the_network() -> None:
    order: list[str] = []

    class Nav:
        abort_turn: Any = None

        def turn_to(self, *_a: Any, **_k: Any) -> None:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not self.abort_turn():
                time.sleep(0.01)

        def stop(self) -> None:
            order.append("local")

        def pose(self) -> dict[str, Any]:
            return {
                "position": {"x": 0.0, "y": 0.0, "z": 0.4},
                "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            }

    class Navigation:
        def stop(self) -> None:
            order.append("network")
            time.sleep(1.0)

    robot = LivePlantRobot()
    robot.nav, robot.goto_mode = Nav(), True
    robot.dog = SimpleNamespace(navigation=Navigation())
    worker = threading.Thread(target=robot.turn_to, args=(180.0,))
    worker.start()
    time.sleep(0.1)
    begin = time.monotonic()
    stopper = threading.Thread(target=robot.stop)
    stopper.start()
    worker.join(2.0)
    assert not worker.is_alive() and time.monotonic() - begin < 0.3
    stopper.join()
    assert order == ["local", "network"]


def test_failed_goto_cancels_the_walk_and_leaves_the_simulation_alone() -> None:
    calls: list[str] = []
    robot = LivePlantRobot()
    robot.environment_id = "x"
    robot.cw = SimpleNamespace()  # any use of the simulation would fail here
    robot.dog = SimpleNamespace(
        navigation=SimpleNamespace(stop=lambda: calls.append("walk cancelled"))
    )
    with pytest.raises(GotoFailed, match="blocked"):
        robot._fail_goto("navigation status blocked")
    assert calls == ["walk cancelled"]


@pytest.mark.parametrize("fell", [False, True])
async def test_only_a_fall_ends_the_run(fell: bool) -> None:
    session, model, robot = make(
        lambda text: [call("go_to_area", area="staging", take_photos=False)]
        if "user message" in news(text)
        else []
    )
    walk = robot.drive_to_area
    robot.walk_error = RobotFell("fell") if fell else GotoFailed("navigation status blocked")
    robot.drive_to_area = robot.fail_walk
    await session.handle("go to staging")
    await until(lambda: any("FAILED" in news(row) for row in model.snapshots))
    assert ("run has ended" if fell else "blocked") in news(model.snapshots[-1])
    robot.drive_to_area = walk
    await until(lambda: not session.thinking)
    await session.handle("try again")
    if fell:
        await until(lambda: len(model.snapshots) == 3 and not session.thinking)
        assert robot.arrivals == [] and session.jobs.broken
    else:
        await until(lambda: robot.arrivals == ["staging"])
        assert session.jobs.broken is None
    await session.close()
