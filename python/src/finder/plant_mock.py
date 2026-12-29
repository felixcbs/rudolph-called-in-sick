"""Plant mock mission with fakes. No Cyberwave or VLM keys."""

from __future__ import annotations

import numpy as np

from finder.plant_mission import PlantMissionRuntime, plant_store
from finder.plant_planner import FakeHintModel
from finder.plant_search import FakePlantRobot
from finder.plant_vision import PlantObservedObject, PlantVisionResult
from finder.store import MissionStore


def _frame(tag: int) -> np.ndarray:
    image = np.zeros((24, 24, 3), dtype=np.uint8)
    image[:, :] = tag
    return image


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


def _barrel() -> PlantObservedObject:
    return PlantObservedObject(
        type="barrel",
        box_color="none",
        ribbon="none",
        barrel_state="lying",
        partly_hidden=False,
        confidence=0.9,
        evidence="fallen barrel",
    )


def plant_mock_runtime(
    store: MissionStore | None = None,
) -> tuple[MissionStore, PlantMissionRuntime]:
    photos = {
        "staging": [_frame(1), _frame(2), _frame(3)],
        "rework": [_frame(4), _frame(5), _frame(6)],
        "goods receipt": [_frame(7), _frame(8), _frame(9)],
        "goods receipt barrel": [_frame(16), _frame(17)],
        "blocked stock": [_frame(10), _frame(11), _frame(12)],
        "packing": [_frame(13), _frame(14), _frame(15)],
    }
    mapping: dict[bytes, PlantVisionResult] = {}
    for frames in photos.values():
        for frame in frames:
            mapping[frame.tobytes()] = PlantVisionResult(objects=[])
    for frame in photos["rework"]:
        mapping[frame.tobytes()] = PlantVisionResult(
            objects=[_crate("blue", "gold"), _crate("red", "gold")]
        )
    mapping[photos["goods receipt"][0].tobytes()] = PlantVisionResult(objects=[_barrel()])
    mapping[photos["goods receipt"][1].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white")]
    )
    mapping[photos["goods receipt"][2].tobytes()] = PlantVisionResult(
        objects=[_crate("blue", "white")]
    )

    class MapVision:
        async def describe_plant(self, image_bgr: np.ndarray) -> PlantVisionResult:
            return mapping[image_bgr.tobytes()]

        async def look(self, image_bgr, request, closeup=False):
            from finder.plant_vision import LookResult

            if closeup:
                return LookResult(
                    visible=True, confidence=0.95, why="closeup", confirmed=True
                )
            result = mapping[image_bgr.tobytes()]
            text = request.lower()
            visible = False
            obj = None
            for item in result.objects:
                color_ok = item.box_color in text or (
                    item.box_color == "blue" and "blau" in text
                )
                ribbon_ok = item.ribbon in text or (
                    item.ribbon == "white" and "weiss" in text
                )
                if color_ok and ribbon_ok:
                    visible = True
                    obj = item
                    break
                evidence = (item.evidence or "").lower()
                if "tree" in evidence and (
                    "tree" in text or "christmas" in text or "christman" in text
                ):
                    visible = True
                    obj = item
                    break
                if item.type == "barrel" and "barrel" in text:
                    visible = True
                    obj = item
                    break
            return LookResult(
                visible=visible,
                confidence=0.0 if obj is None else obj.confidence,
                image_x=0.5 if obj is None else obj.image_x,
                image_y=0.5 if obj is None else obj.image_y,
                why=request if visible else "not visible",
            )

    mission_store = store or plant_store()
    runtime = PlantMissionRuntime(
        mission_store,
        FakePlantRobot(photos, walk_s=0.2),
        MapVision(),
        FakeHintModel(),
        answer_wait_s=300.0,
    )
    runtime.ready = True
    return mission_store, runtime
