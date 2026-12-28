"""The plant search map must not know crate or barrel positions."""

from __future__ import annotations

import ast
from pathlib import Path

from finder.navigation import blocking_obstacle
from finder.plant_scene import OBSTACLES, SCENE_NAME, START_XY
from finder.profile import NORTH_POLE_PLANT, PRESENT_FINDER, current_profile
from plant_eval_truth import BARRELS, CRATES

ROOT = Path(__file__).resolve().parents[1]
SEARCH_ROOTS = [
    ROOT / "src" / "finder",
]
SEARCH_FILES = [
    ROOT / "src" / "finder" / "mission.py",
    ROOT / "src" / "finder" / "planner.py",
    ROOT / "src" / "finder" / "robot.py",
    ROOT / "src" / "finder" / "navigation.py",
    ROOT / "src" / "finder" / "plant_scene.py",
    ROOT / "src" / "finder" / "plant_coverage.py",
    ROOT / "src" / "finder" / "plant_search.py",
    ROOT / "src" / "finder" / "plant_live.py",
    ROOT / "src" / "finder" / "service.py",
]


def test_default_profile_is_present_finder(monkeypatch) -> None:
    monkeypatch.delenv("FINDER_PROFILE", raising=False)
    assert current_profile() == PRESENT_FINDER
    assert NORTH_POLE_PLANT == "north-pole-plant"
    assert SCENE_NAME == "north-pole-plant"


FORBIDDEN_NAMES = (
    "crate-right",
    "crate-wrong",
    "crate-red",
    "barrel-fallen",
)


def test_plant_map_omits_crates_and_fallen_barrel() -> None:
    names = {box.name for box in OBSTACLES}
    for forbidden in FORBIDDEN_NAMES:
        assert forbidden not in names
        assert not any(forbidden in name for name in names)
    assert "barrel-1" in names
    assert "barrel-2" in names
    source = (ROOT / "src" / "finder" / "plant_scene.py").read_text()
    for forbidden in FORBIDDEN_NAMES:
        assert forbidden not in source
    for crate in CRATES:
        assert crate not in source
    assert "barrel-fallen" not in source
    fallen = BARRELS["barrel-fallen"]["xy"]
    assert str(fallen) not in source


def test_search_code_never_imports_eval_truth() -> None:
    forbidden_modules = {"plant_eval_truth", "tests.plant_eval_truth"}
    for folder in SEARCH_ROOTS:
        for path in folder.rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported = {alias.name for alias in node.names}
                    assert imported.isdisjoint(forbidden_modules), path
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module not in forbidden_modules, path
                    assert not node.module.endswith("plant_eval_truth"), path
    for path in SEARCH_FILES:
        text = path.read_text()
        assert "plant_eval_truth" not in text
        for crate in CRATES.values():
            assert str(crate["xy"]) not in text
        assert str(BARRELS["barrel-fallen"]["xy"]) not in text
        if path.name != "plant_scene.py":
            assert str(BARRELS["barrel-1"]["xy"]) not in text
            assert str(BARRELS["barrel-2"]["xy"]) not in text


def test_floor_test_corridor_is_free() -> None:
    blocked = blocking_obstacle(START_XY, (0.0, -1.0), obstacles=OBSTACLES, margin=0.35)
    assert blocked is None
