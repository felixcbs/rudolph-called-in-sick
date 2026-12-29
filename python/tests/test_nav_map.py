"""Navigation map checks. No simulation."""

from __future__ import annotations

from typing import Any

import pytest

from finder.hall_build import write_fresh_primitives
from finder.nav_map import (
    MapNotReady,
    movable_names,
    navigation_section,
    require_map_without_movables,
    require_navigation_unchanged,
)

NAV = {
    "anchor_source": "generated",
    "anchor_status": "localized",
    "map_uuid": "map-1",
}


class _Env:
    def __init__(self, settings: dict[str, Any]) -> None:
        self.name = "hall"
        self.description = "hall"
        self.settings = settings


class _Environments:
    def __init__(self, settings: dict[str, Any]) -> None:
        self.settings = settings

    def get(self, _environment_id: str) -> _Env:
        return _Env(self.settings)


class _Api:
    def __init__(self, environments: _Environments) -> None:
        self.environments = environments

    def src_app_api_environments_update_environment(
        self, _environment_id: str, schema: Any
    ) -> None:
        self.environments.settings = dict(schema.settings or {})


class _Client:
    def __init__(self, settings: dict[str, Any]) -> None:
        self.environments = _Environments(settings)
        self.api = _Api(self.environments)


def test_movable_names_finds_crates_and_barrel() -> None:
    names = movable_names(
        [
            {"name": "wall0"},
            {"name": "crate-right"},
            {"name": "barrel-fallen"},
            {"name": "desk"},
        ]
    )
    assert names == ["crate-right", "barrel-fallen"]


def test_search_refuses_map_generated_with_objects() -> None:
    with pytest.raises(MapNotReady, match="crates or barrel"):
        require_map_without_movables(
            {
                "nav_map": {
                    "generated_without_movables": False,
                    "movable_names_at_generation": ["crate-right"],
                    "has_map": True,
                }
            }
        )


def test_search_refuses_missing_map() -> None:
    with pytest.raises(MapNotReady, match="not generated"):
        require_map_without_movables({})


def test_search_accepts_map_without_movables() -> None:
    meta = require_map_without_movables(
        {
            "nav_map": {
                "generated_without_movables": True,
                "movable_names_at_generation": [],
                "has_map": True,
            }
        }
    )
    assert meta["has_map"] is True


def test_place_objects_reads_settings_fresh_and_keeps_navigation() -> None:
    stale = {
        "procedural_primitives": [{"name": "wall0"}],
        "areas": [],
    }
    live = {
        "procedural_primitives": [{"name": "wall0"}],
        "areas": [],
        "navigation": dict(NAV),
    }
    cw = _Client(live)
    write_fresh_primitives(cw, "env", [{"name": "wall0"}, {"name": "crate-right"}], areas=[])
    assert cw.environments.settings["navigation"] == NAV
    assert [item["name"] for item in cw.environments.settings["procedural_primitives"]] == [
        "wall0",
        "crate-right",
    ]
    stale["procedural_primitives"] = [{"name": "wall0"}, {"name": "crate-right"}]
    assert "navigation" not in stale


def test_search_refuses_missing_navigation() -> None:
    with pytest.raises(MapNotReady, match="missing"):
        require_navigation_unchanged(NAV, None)
    with pytest.raises(MapNotReady, match="missing"):
        require_navigation_unchanged(None, NAV)


def test_search_refuses_changed_navigation() -> None:
    changed = dict(NAV)
    changed["anchor_status"] = "stale"
    with pytest.raises(MapNotReady, match="changed"):
        require_navigation_unchanged(NAV, changed)


def test_search_accepts_identical_navigation() -> None:
    assert require_navigation_unchanged(NAV, dict(NAV))["map_uuid"] == "map-1"
    assert navigation_section({"navigation": NAV}) == NAV
    assert navigation_section({}) is None
