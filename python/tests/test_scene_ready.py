"""Fresh demo environments and scene checks. No simulation."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from finder.hall_build import hall_primitives
from finder.hall_io import load_hall
from finder.scene_ready import (
    demo_environment_name,
    editor_link,
    robot_start_errors,
    scene_errors,
    series_environment_name,
)

ROOT = Path(__file__).resolve().parents[1]
HALL = load_hall(ROOT / "halls" / "nested.json")
PLACES = json.loads((ROOT / "halls" / "demo_nested_places.json").read_text())["objects"]


class FakeTwin:
    def __init__(self, x: float, y: float, heading_deg: float = 180.0) -> None:
        import math

        yaw = math.radians(heading_deg)
        self.position_x = x
        self.position_y = y
        self.rotation_w = math.cos(yaw / 2.0)
        self.rotation_z = math.sin(yaw / 2.0)


def test_demo_environment_name_includes_date_and_time() -> None:
    name = demo_environment_name(datetime(2026, 12, 28, 10, 15, 30))
    assert name == "DEMO nested 2026-12-28 10:15:30"


def test_series_environment_name_is_fresh_and_dated() -> None:
    name = series_environment_name("r01", datetime(2026, 12, 28, 10, 15, 30))
    assert name == "SERIES r01 2026-12-28 10:15:30"


def test_nested_scene_matches_demo_places_and_robot_start() -> None:
    primitives = hall_primitives(HALL, PLACES)
    twin = FakeTwin(5.2, 0.9, 180.0)
    assert scene_errors(HALL, PLACES, primitives, twin) == []


def test_scene_check_fails_when_santa_or_crate_is_missing() -> None:
    primitives = [
        item for item in hall_primitives(HALL, PLACES) if item.get("name") != "santa-body"
    ]
    errors = scene_errors(HALL, PLACES, primitives, FakeTwin(5.2, 0.9))
    assert any("santa" in error for error in errors)
    primitives = [
        item for item in hall_primitives(HALL, PLACES) if item.get("name") != "crate-right"
    ]
    errors = scene_errors(HALL, PLACES, primitives, FakeTwin(5.2, 0.9))
    assert any("crate-right" in error for error in errors)


def test_scene_check_fails_when_robot_start_is_wrong() -> None:
    errors = robot_start_errors(FakeTwin(0.0, 0.0, 0.0), HALL)
    assert "robot start differs from the hall start" in errors
    assert "robot heading differs from the hall start" in errors


def test_editor_link_uses_the_environment_slug() -> None:
    cw = SimpleNamespace(
        environments=SimpleNamespace(
            get=lambda _env_id: SimpleNamespace(slug="workspace/envs/demo-nested-now")
        )
    )
    assert editor_link(cw, "unused") == "https://cyberwave.com/workspace/envs/demo-nested-now"


def test_record_demo_builds_fresh_and_has_no_stamp() -> None:
    script = (ROOT / "scripts" / "record_demo.sh").read_text()
    driver = (ROOT / "scripts" / "record_demo.py").read_text()
    assert "demo_nested_build.stamp" not in script
    assert "demo_nested_build.stamp" not in driver
    assert "need_build" not in script
    assert "build_hall(" in driver
    assert "require_scene_match" in driver
    assert "No pose after 90s" in driver
    assert "editor_link" in driver
    assert "timeout: float = 20.0" in driver
    assert 'log_ready = "robot ready" in text' in driver
    assert driver.index("require_scene_match") < driver.index("start_service")


def test_local_page_does_not_show_the_editor_link() -> None:
    page = (ROOT / "src" / "finder" / "local_page.html").read_text()
    api = (ROOT / "src" / "finder" / "api.py").read_text()
    assert "cyberwave.com" not in page
    assert "editor" not in page.lower()
    assert "cyberwave.com" not in api


def test_series_uses_a_fresh_checked_environment() -> None:
    source = (ROOT / "scripts" / "run_test_series.py").read_text()
    assert "series_environment_name" in source
    assert "require_scene_match" in source
    assert "POSE_WAIT_S" in source
    assert "stop_and_confirm" in source
    assert "test-series-{spec['id']}" not in source
