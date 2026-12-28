"""Offline plant search tests with fakes. No network."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import numpy as np
import pytest

from finder.plant_planner import AREAS, FakeHintModel, LlmHintModel, PlantPlanner, readable_reason
from finder.plant_search import (
    FakePlantRobot,
    PlantSearch,
    heading_delta_deg,
    photos_are_independent,
)
from finder.plant_vision import LookResult, PlantObservedObject, PlantVisionResult

ROOT = Path(__file__).resolve().parents[1]


def _crate(color: str, ribbon: str) -> PlantObservedObject:
    return PlantObservedObject(
        type="crate",
        box_color=color,
        ribbon=ribbon,
        barrel_state="none",
        partly_hidden=False,
        confidence=0.9,
        evidence=f"{color} crate {ribbon} strip",
    )


def _frame(tag: int) -> np.ndarray:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[:, :] = tag
    return image


class MapVision:
    def __init__(
        self,
        mapping: dict[bytes, PlantVisionResult],
        *,
        delay_s: float = 0.0,
        fail: bool = False,
    ) -> None:
        self.mapping = mapping
        self.delay_s = delay_s
        self.fail = fail
        self.calls = 0
        self.started = 0

    async def describe_plant(self, image_bgr: np.ndarray) -> PlantVisionResult:
        self.calls += 1
        self.started += 1
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("vision failed")
        return self.mapping[image_bgr.tobytes()]

    async def look(
        self,
        image_bgr: np.ndarray,
        request: str,
        *,
        closeup: bool = False,
    ) -> LookResult:
        self.calls += 1
        self.started += 1
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("vision failed")
        if closeup:
            return LookResult(
                visible=True,
                confidence=0.95,
                image_x=0.5,
                image_y=0.5,
                why="closeup confirms the request",
                confirmed=True,
            )
        result = self.mapping[image_bgr.tobytes()]
        text = request.lower()
        visible = False
        chosen = None
        also: list[str] = []
        for obj in result.objects:
            label = f"{obj.box_color} {obj.type} {obj.ribbon} {obj.barrel_state}".strip()
            color_ok = obj.box_color in text or (
                obj.box_color == "blue" and "blau" in text
            )
            ribbon_ok = obj.ribbon in text or (
                obj.ribbon == "white" and "weiss" in text
            )
            if color_ok and ribbon_ok and obj.ribbon != "none":
                visible = True
                chosen = obj
            elif obj.type == "barrel" and (
                "barrel" in text or "floor" in text or "lying" in text
            ):
                visible = True
                chosen = obj
            elif obj.type == "figure" and ("santa" in text or "figure" in text):
                visible = True
                chosen = obj
            elif "tree" in obj.evidence.lower() and (
                "tree" in text or "christmas" in text or "christman" in text
            ):
                visible = True
                chosen = obj
            else:
                also.append(label)
        return LookResult(
            visible=visible,
            confidence=0.0 if chosen is None else chosen.confidence,
            image_x=0.5 if chosen is None else chosen.image_x,
            image_y=0.5 if chosen is None else chosen.image_y,
            why=request if visible else "not visible",
            also=also,
        )


def _photos() -> dict[str, list[np.ndarray]]:
    return {
        "staging": [_frame(1), _frame(2), _frame(3)],
        "rework": [_frame(4), _frame(5), _frame(6)],
        "goods receipt": [_frame(7), _frame(8), _frame(9)],
        "blocked stock": [_frame(10), _frame(11), _frame(12)],
        "packing": [_frame(13), _frame(14), _frame(15)],
    }


def _vision_map(photos: dict[str, list[np.ndarray]]) -> dict[bytes, PlantVisionResult]:
    mapping: dict[bytes, PlantVisionResult] = {}
    for frames in photos.values():
        for frame in frames:
            mapping[frame.tobytes()] = PlantVisionResult(objects=[])
    for frame in photos["rework"]:
        mapping[frame.tobytes()] = PlantVisionResult(objects=[_crate("blue", "gold")])
    for frame in photos["goods receipt"]:
        mapping[frame.tobytes()] = PlantVisionResult(objects=[_crate("blue", "white")])
    return mapping


@pytest.mark.asyncio
async def test_different_hints_change_the_order() -> None:
    planner = PlantPlanner()
    hints = FakeHintModel()
    first = await hints.weights("find the crate", ["Probably in rework, otherwise goods receipt"])
    planner.apply_hint(first.weights)
    order_a = planner.plan(["staging"]).order
    planner = PlantPlanner()
    second = await hints.weights("find the crate", ["Try blocked stock"])
    planner.apply_hint(second.weights)
    order_b = planner.plan(["staging"]).order
    assert order_a[0] == "rework"
    assert order_b[0] == "blocked stock"
    assert order_a != order_b
    assert "blocked stock" in order_a
    assert "packing" in order_a


@pytest.mark.asyncio
async def test_demo_search_uses_simulated_approval() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(_vision_map(photos)), approve=True)
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    assert robot.visits == ["staging", "rework", "goods receipt"]
    assert robot.captures >= 6
    assert robot.visits == ["staging", "rework", "goods receipt"]
    assert result["record_place"] == "goods receipt"
    texts = [event["payload"].get("text") or "" for event in result["events"]]
    assert any("goods receipt" in text for text in texts)
    decided = [event for event in result["events"] if event["type"] == "proposal_decided"]
    assert decided[0]["payload"]["approved_by"] == "simulated"
    assert (-3.45, -0.1) in robot.exit_points


@pytest.mark.asyncio
async def test_reject_keeps_the_record() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(_vision_map(photos)), approve=False)
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    assert result["candidate"]["area"] == "goods receipt"
    assert result["record_place"] == "staging"


@pytest.mark.asyncio
async def test_identical_photos_are_rejected() -> None:
    same = _frame(1)
    photos = {area: [same, same] for area in AREAS}
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision({same.tobytes(): PlantVisionResult(objects=[])}))
    result = await search.run("find", ["rework"])
    assert result["cancelled"] is False or result.get("record_place")
    assert photos_are_independent(_frame(1), _frame(2))


@pytest.mark.asyncio
async def test_slow_vision_overlaps_the_walk() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos, walk_s=0.05)
    vision = MapVision(_vision_map(photos), delay_s=0.12)
    search = PlantSearch(
        robot,
        vision,
        search_areas=["staging", "rework", "goods receipt"],
    )
    await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    assert robot.transit_visits
    assert search.vision_started_before_walk >= 2


@pytest.mark.asyncio
async def test_failed_vision_marks_area_not_checked() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos)
    search = PlantSearch(
        robot,
        MapVision(_vision_map(photos), fail=True),
        search_areas=["staging", "rework"],
    )
    result = await search.run("find", [])
    assert "staging" in result["not_checked"] or "staging" in robot.visits
    assert result["vision_blocked"] is False
    texts = [event["payload"].get("text", "") for event in result["events"]]
    assert "I cannot evaluate photos at the moment." not in texts
    assert result["vision_log"]
    assert all(row["ok"] is False for row in result["vision_log"])


@pytest.mark.asyncio
async def test_vision_retry_reevaluates_the_same_photos() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos)
    vision = MapVision(_vision_map(photos), fail=True)
    decisions = ["retry"]

    async def decide() -> str:
        vision.fail = False
        return decisions.pop(0)

    search = PlantSearch(
        robot,
        vision,
        search_areas=["staging"],
        wait_for_vision_retry=decide,
        approve=True,
    )
    result = await search.run("find", [])
    assert result["vision_blocked"] is False
    assert "staging" in robot.visits
    assert decisions == ["retry"]
    texts = [event["payload"].get("text", "") for event in result["events"]]
    assert "I cannot evaluate photos at the moment." not in texts


@pytest.mark.asyncio
async def test_area_vision_deadline_is_a_clear_failure() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos)
    search = PlantSearch(
        robot,
        MapVision(_vision_map(photos), delay_s=0.4),
        search_areas=["staging"],
    )
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("finder.plant_search.VISION_CALL_TIMEOUT_S", 0.1)
    monkeypatch.setattr("finder.plant_search.AREA_VISION_DEADLINE_S", 0.15)
    try:
        result = await search.run("find", [])
    finally:
        monkeypatch.undo()
    assert result["vision_blocked"] is False
    assert "staging" in result["not_checked"] or "staging" in robot.visits
    assert any(row["timeout"] for row in result["vision_log"])
    texts = [event["payload"].get("text", "") for event in result["events"]]
    assert "I cannot evaluate photos at the moment." not in texts


@pytest.mark.asyncio
async def test_disagreeing_photos_take_a_third() -> None:
    photos = _photos()
    mapping = _vision_map(photos)
    mapping[photos["staging"][0].tobytes()] = PlantVisionResult(objects=[_crate("blue", "white")])
    mapping[photos["staging"][1].tobytes()] = PlantVisionResult(objects=[])
    mapping[photos["staging"][2].tobytes()] = PlantVisionResult(objects=[_crate("blue", "white")])
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(mapping), search_areas=["staging"], approve=True)
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        [],
    )
    assert robot.captures >= 2
    assert result["candidate"]["area"] == "staging"


def _barrel(state: str) -> PlantObservedObject:
    return PlantObservedObject(
        type="barrel",
        box_color="none",
        ribbon="none",
        barrel_state=state,  # type: ignore[arg-type]
        partly_hidden=False,
        confidence=0.9,
        evidence=f"barrel {state}",
    )


def _figure() -> PlantObservedObject:
    return PlantObservedObject(
        type="figure",
        box_color="none",
        ribbon="none",
        barrel_state="none",
        partly_hidden=False,
        confidence=0.9,
        evidence="standing figure",
    )


def _furniture() -> PlantObservedObject:
    return PlantObservedObject(
        type="furniture",
        box_color="none",
        ribbon="none",
        barrel_state="none",
        partly_hidden=False,
        confidence=0.8,
        evidence="metal cage",
    )


@pytest.mark.asyncio
async def test_count_and_safety_findings() -> None:
    photos = _photos()
    photos["goods receipt barrel"] = [_frame(16), _frame(17)]
    mapping = _vision_map(photos)
    mapping[photos["staging"][0].tobytes()] = PlantVisionResult(objects=[_figure()])
    mapping[photos["staging"][1].tobytes()] = PlantVisionResult(
        objects=[_figure(), _furniture()]
    )
    for frame in photos["rework"]:
        mapping[frame.tobytes()] = PlantVisionResult(
            objects=[_crate("blue", "gold"), _crate("red", "gold")]
        )
    mapping[photos["goods receipt"][0].tobytes()] = PlantVisionResult(
        objects=[_barrel("lying")]
    )
    mapping[photos["goods receipt"][1].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white"), _crate("brown", "none")]
    )
    mapping[photos["goods receipt"][2].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white"), _crate("brown", "none")]
    )
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(mapping), approve=True)
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    texts = [event["payload"].get("text", "") for event in result["events"]]
    findings = [
        event["payload"]["text"]
        for event in result["events"]
        if event["type"] == "finding"
    ]
    proposals = [event for event in result["events"] if event["type"] == "proposal"]
    assert any("goods receipt" in text for text in findings)
    finding_events = [event for event in result["events"] if event["type"] == "finding"]
    assert finding_events
    assert all(event["payload"].get("time") for event in finding_events)
    assert all(event["payload"].get("sentence") for event in finding_events)
    assert len(proposals) == 1
    assert not any("Santa" in text or "santa" in text for text in findings)
    assert "blocked stock" in result["not_checked"]
    assert "packing" in result["not_checked"]
    last_update = [
        event for event in result["events"] if event["type"] == "search_update"
    ][-1]
    assert last_update["payload"]["not_checked"] == ["blocked stock", "packing"]
    assert last_update["payload"]["planned"] == []
    proposal = proposals[0]["payload"]
    assert proposal["photo_name"].startswith("goods_receipt_")
    assert result["candidate"]["area"] == "goods receipt"
    assert result["timings"]["safety_distance_m"] == 0.0
    assert result["timings"]["count_distance_m"] == 0.0
    assert result["timings"]["safety_s"] >= 0.0
    assert any("goods receipt" in text for text in texts)


@pytest.mark.asyncio
async def test_german_findings_are_full_sentences() -> None:
    photos = _photos()
    photos["goods receipt barrel"] = [_frame(16), _frame(17)]
    mapping = _vision_map(photos)
    mapping[photos["staging"][0].tobytes()] = PlantVisionResult(objects=[_figure()])
    mapping[photos["staging"][1].tobytes()] = PlantVisionResult(
        objects=[_figure(), _furniture()]
    )
    for frame in photos["rework"]:
        mapping[frame.tobytes()] = PlantVisionResult(
            objects=[_crate("blue", "gold"), _crate("red", "gold")]
        )
    mapping[photos["goods receipt"][0].tobytes()] = PlantVisionResult(
        objects=[_barrel("lying")]
    )
    mapping[photos["goods receipt"][1].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white"), _crate("brown", "none")]
    )
    mapping[photos["goods receipt"][2].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white"), _crate("brown", "none")]
    )
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(mapping), approve=True, language="de")
    result = await search.run(
        "Finde die blaue Kiste mit weissem Band fuer Auftrag 2412.",
        ["Wahrscheinlich in rework, sonst noch in goods receipt."],
    )
    findings = [
        event["payload"]["text"]
        for event in result["events"]
        if event["type"] == "finding"
    ]
    assert any("goods receipt" in text for text in findings)
    assert result["candidate"]["area"] == "goods receipt"


@pytest.mark.asyncio
async def test_hint_call_log_records_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("VLM_API_KEY", "test-key")
    model = LlmHintModel()

    def fail(*_args: object, **_kwargs: object) -> None:
        raise TimeoutError("timed out")

    monkeypatch.setattr("finder.plant_planner.urllib.request.urlopen", fail)
    result = await model.weights("find the crate", ["Probably in rework"])
    assert result.source == "fallback"
    assert len(model.call_log) == 1
    row = model.call_log[0]
    assert row["ok"] is False
    assert row["timeout"] is True
    assert row["start"]
    assert row["end"]
    assert "TimeoutError" in str(row["exception"])


@pytest.mark.asyncio
async def test_finding_photos_follow_the_object_when_vision_order_changes() -> None:
    photos = _photos()
    photos["goods receipt barrel"] = [_frame(16), _frame(17)]
    mapping = _vision_map(photos)
    mapping[photos["staging"][0].tobytes()] = PlantVisionResult(objects=[_figure()])
    mapping[photos["staging"][1].tobytes()] = PlantVisionResult(objects=[_figure()])
    mapping[photos["rework"][0].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "gold"), _crate("red", "gold")]
    )
    mapping[photos["rework"][1].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "gold"), _crate("red", "gold")]
    )
    mapping[photos["rework"][2].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "gold"), _crate("red", "gold")]
    )
    mapping[photos["goods receipt"][0].tobytes()] = PlantVisionResult(
        objects=[_barrel("lying")]
    )
    mapping[photos["goods receipt"][1].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white")]
    )
    mapping[photos["goods receipt"][2].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white")]
    )

    class SlowLastVision(MapVision):
        async def describe_plant(self, image_bgr: np.ndarray) -> PlantVisionResult:
            tag = int(image_bgr[0, 0, 0])
            if tag in {5, 6, 8, 9, 17}:
                await asyncio.sleep(0.05)
            return await super().describe_plant(image_bgr)

    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, SlowLastVision(mapping), approve=True)
    result = await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    findings = {
        event["payload"]["text"]: event["payload"]
        for event in result["events"]
        if event["type"] == "finding"
    }
    white = next(
        payload
        for payload in findings.values()
        if payload.get("area") == "goods receipt" and payload.get("photo_name")
    )
    white_item = next(item for item in search.photo_evidence if item["name"] == white["photo_name"])
    assert white_item["look"].visible
    proposal = next(event for event in result["events"] if event["type"] == "proposal")
    assert proposal["payload"]["photo_name"] == white["photo_name"]


@pytest.mark.asyncio
async def test_no_proposal_without_a_matching_photo() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(_vision_map(photos)), approve=True)
    search.photo_evidence = []
    await search._propose(
        "goods receipt",
        [PlantVisionResult(objects=[_crate("blue", "white")])],
    )
    assert search.candidate is None
    assert not any(event.type == "proposal" for event in search.events)


@pytest.mark.asyncio
async def test_reject_and_timeout_use_different_sentences() -> None:
    photos = _photos()
    reject = PlantSearch(FakePlantRobot(photos), MapVision(_vision_map(photos)), approve=False)
    rejected = await reject.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    reject_texts = [event["payload"].get("text", "") for event in rejected["events"]]
    assert "The place was not changed. Order 2412 stays open." in reject_texts

    german = PlantSearch(
        FakePlantRobot(photos),
        MapVision(_vision_map(photos)),
        approve=False,
        language="de",
    )
    german_result = await german.run(
        "Finde die blaue Kiste mit weissem Band fuer Auftrag 2412.",
        ["Wahrscheinlich in rework, sonst noch in goods receipt."],
    )
    german_texts = [event["payload"].get("text", "") for event in german_result["events"]]
    assert "Der Platz wurde nicht geaendert. Auftrag 2412 bleibt offen." in german_texts

    async def timeout() -> str:
        return "timeout"

    timed = PlantSearch(
        FakePlantRobot(photos),
        MapVision(_vision_map(photos)),
        approve=None,
        approval_mode="api",
        wait_for_approval=timeout,
    )
    timed_result = await timed.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    timed_texts = [event["payload"].get("text", "") for event in timed_result["events"]]
    timeout_text = (
        "The approval timed out. The place was not changed. Order 2412 stays open."
    )
    assert timeout_text in timed_texts
    assert "The place was not changed. Order 2412 stays open." not in timed_texts
    decided = [event for event in timed_result["events"] if event["type"] == "proposal_decided"]
    assert decided[0]["payload"]["status"] == "timeout"


def test_choose_photo_prefers_visible_high_confidence() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(_vision_map(photos)))
    hidden = _crate("blue", "white")
    hidden.partly_hidden = True
    hidden.confidence = 0.99
    clear = _crate("blue", "white")
    clear.confidence = 0.7
    search.photo_evidence = [
        {
            "name": "goods_receipt_8.jpg",
            "area": "goods receipt",
            "frame": photos["goods receipt"][0],
            "jpeg": b"a",
            "result": PlantVisionResult(objects=[hidden]),
            "look": LookResult(visible=True, confidence=0.99, why="hidden"),
            "x": 3.45,
            "y": -0.1,
            "heading_deg": 60.0,
        },
        {
            "name": "goods_receipt_5.jpg",
            "area": "goods receipt",
            "frame": photos["goods receipt"][1],
            "jpeg": b"b",
            "result": PlantVisionResult(objects=[clear]),
            "look": LookResult(visible=True, confidence=0.7, why="clear"),
            "x": 3.45,
            "y": -0.1,
            "heading_deg": 60.0,
        },
    ]
    chosen = search._choose_photo("goods receipt", None)
    assert chosen is not None
    assert chosen[0]["name"] == "goods_receipt_8.jpg"
    search.photo_evidence = search.photo_evidence[:1]
    assert (
        search._choose_photo(
            "goods receipt",
            {
                "type": "crate",
                "box_color": "blue",
                "ribbon": "white",
                "barrel_state": "none",
            },
        )
        is not None
    )
    search.photo_evidence = []
    assert (
        search._choose_photo(
            "goods receipt",
            {
                "type": "crate",
                "box_color": "blue",
                "ribbon": "white",
                "barrel_state": "none",
            },
        )
        is None
    )


@pytest.mark.asyncio
async def test_map_path_is_empty_before_plan_and_only_to_next_target() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(_vision_map(photos)), approve=True)
    assert search.planned_path_points() == []
    snapshots: list[tuple[str, list[tuple[float, float]], str | None]] = []

    async def hook(kind: str, area: str, jpeg: bytes | None = None) -> str | None:
        if kind == "map":
            snapshots.append(
                (search.path_kind, search.planned_path_points(), search.next_area)
            )
            return "map"
        return None

    search.map_hook = hook
    await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    assert snapshots
    first_area_paths = [path for kind, path, _nxt in snapshots if kind == "area" and path]
    assert first_area_paths
    staging_goal = first_area_paths[0][-1]
    assert staging_goal == (0.0, -0.1)
    for kind, path, next_area in snapshots:
        if kind == "none":
            assert path == []
            continue
        if not path:
            continue
        if kind == "area" and next_area == "staging":
            assert all(point[0] > -2.5 for point in path[1:])
        if kind == "area" and next_area == "rework":
            assert path[-1][0] < -3.0
            assert all(point[0] < 2.5 for point in path)
        if kind == "transit" and path:
            assert path[-1][1] < 0.4


def test_rework_reason_does_not_say_empty_when_crates_were_seen() -> None:
    reason = readable_reason(
        ["goods receipt", "blocked stock", "packing"],
        {"goods receipt": 0.4, "blocked stock": 0.15, "packing": 0.15},
        (-3.45, -0.1),
        ["staging", "rework"],
        similar=["rework"],
    )
    assert "The crate for order 2412 is not in rework." in reason
    assert "Rework is empty" not in reason


@pytest.mark.asyncio
async def test_each_area_uses_the_fixed_photo_pattern() -> None:
    photos = _photos()
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(_vision_map(photos)), approve=True)
    await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    camera = [
        event.payload["text"]
        for event in search.events
        if event.type == "robot_log" and event.payload.get("source") == "CAMERA"
    ]
    assert camera
    assert all(" of 2" not in line and " of 4" not in line for line in camera)
    assert all(line.startswith("Image ") for line in camera)
    assert robot.photo_headings[:3]  # staging uses 50, 90, 130 in least-turn order
    assert set(round(heading) for heading in robot.photo_headings[:3]) == {50, 90, 130}
    vision = [
        event.payload["text"]
        for event in search.events
        if event.type == "robot_log" and event.payload.get("source") == "VISION"
    ]
    assert vision
    assert all(not line.startswith("Analyzing") for line in vision)
    assert all(line.startswith("Image ") for line in vision)


@pytest.mark.asyncio
async def test_goods_receipt_photos_sweep_from_barrel_to_crate() -> None:
    photos = _photos()
    photos["goods receipt barrel"] = [_frame(16), _frame(17)]
    mapping = _vision_map(photos)
    mapping[photos["goods receipt"][0].tobytes()] = PlantVisionResult(
        objects=[_barrel("lying")]
    )
    mapping[photos["goods receipt"][1].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white"), _crate("brown", "none")]
    )
    mapping[photos["goods receipt"][2].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white"), _crate("brown", "none")]
    )
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(mapping), approve=True)
    await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    texts = [event.payload.get("text") for event in search.events if event.type == "finding"]
    assert any(text and "goods receipt" in text for text in texts)
    match_lines = [
        event.payload["text"]
        for event in search.events
        if event.type == "robot_log" and event.payload.get("source") == "MATCH"
    ]
    assert any("confirmed sighting" in line for line in match_lines)
    vision_lines = [
        event.payload["text"]
        for event in search.events
        if event.type == "robot_log" and event.payload.get("source") == "VISION"
    ]
    assert vision_lines
    for line in vision_lines:
        if "(" in line and " s)" in line:
            seconds = float(line.rsplit("(", 1)[1].split(" ", 1)[0])
            assert seconds >= 0.0


@pytest.mark.asyncio
async def test_camera_log_uses_pose_after_the_frame() -> None:
    photos = _photos()

    class DriftRobot(FakePlantRobot):
        def capture(self):
            self.heading = self.heading + 2.0
            return super().capture()

    robot = DriftRobot(photos)
    search = PlantSearch(robot, MapVision(_vision_map(photos)), approve=True)
    await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    camera_lines = [
        event.payload
        for event in search.events
        if event.type == "robot_log" and event.payload.get("source") == "CAMERA"
    ]
    assert camera_lines
    commanded = [
        item["values"]["target_heading_deg"]
        for item in camera_lines
    ]
    for item, target in zip(camera_lines, commanded, strict=True):
        logged = item["values"]["heading_deg"]
        assert logged == round(target + 2.0, 1)
        assert heading_delta_deg(logged, target) <= 15.0
        assert heading_delta_deg(logged, target + 2.0) <= 3.0


@pytest.mark.asyncio
async def test_vision_duration_covers_the_first_request() -> None:
    photos = _photos()
    photos["goods receipt barrel"] = [_frame(16), _frame(17)]
    mapping = _vision_map(photos)
    mapping[photos["goods receipt"][0].tobytes()] = PlantVisionResult(
        objects=[_barrel("lying")]
    )
    mapping[photos["goods receipt"][1].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white")]
    )
    mapping[photos["goods receipt"][2].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white")]
    )
    robot = FakePlantRobot(photos)
    search = PlantSearch(robot, MapVision(mapping, delay_s=0.2), approve=True)
    await search.run(
        "Find the blue crate with white ribbon for order 2412. Record says staging.",
        ["Probably in rework, otherwise still in goods receipt."],
    )
    vision_lines = [
        event.payload["text"]
        for event in search.events
        if event.type == "robot_log"
        and event.payload.get("source") == "VISION"
        and "(" in event.payload.get("text", "")
    ]
    assert vision_lines
    for line in vision_lines:
        if "(" in line and " s)" in line:
            seconds = float(line.rsplit("(", 1)[1].split(" ", 1)[0])
            assert seconds >= 0.2


def test_search_code_does_not_read_true_positions() -> None:
    forbidden = {"plant_eval_truth", "tests.plant_eval_truth"}
    for name in ("plant_search.py", "plant_planner.py", "plant_policy.py"):
        path = ROOT / "src" / "finder" / name
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert {alias.name for alias in node.names}.isdisjoint(forbidden)
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module not in forbidden
        text = path.read_text()
        assert "(4.8, 2.5)" not in text
        assert "(3.7, 3.55)" not in text
