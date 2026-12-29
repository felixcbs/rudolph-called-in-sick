"""Session order tests. No network."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from finder.cyberwave_session import PLAYGROUND_MODE, SIMULATION_MODE, open_twin_session

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    ROOT / "scripts" / "collect_m2_frames.py",
    ROOT / "scripts" / "dry_run_route.py",
    ROOT / "scripts" / "smoke_test.py",
    ROOT / "scripts" / "run_m3.py",
    ROOT / "scripts" / "run_plant_floor_test.py",
    ROOT / "scripts" / "run_plant_gate.py",
]
POSE_CALLS = {"get_pose", "listen", "on_update"}


class FakePolicy:
    def __init__(self, calls: list[str]) -> None:
        self._calls = calls

    def ensure_attached(self) -> None:
        self._calls.append("ensure_attached")


class FakeTwin:
    def __init__(self, calls: list[str]) -> None:
        self._calls = calls
        self.policy = FakePolicy(calls)

    def get_pose(self) -> None:
        self._calls.append("get_pose")

    def listen(self, *args: Any, **kwargs: Any) -> None:
        self._calls.append("listen")


class FakeClient:
    def __init__(self, calls: list[str], twin: FakeTwin) -> None:
        self._calls = calls
        self._twin = twin

    def twin(self, **kwargs: Any) -> FakeTwin:
        self._calls.append("twin")
        return self._twin

    def affect(self, mode: str, **kwargs: Any) -> FakeClient:
        self._calls.append(f"affect:{mode}")
        return self


def test_open_twin_session_affects_before_controller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    twin = FakeTwin(calls)

    def fake_cyberwave(**kwargs: Any) -> FakeClient:
        calls.append("client")
        return FakeClient(calls, twin)

    monkeypatch.setattr("finder.cyberwave_session.Cyberwave", fake_cyberwave)
    cw, dog = open_twin_session(
        "env",
        "twin",
        mode=SIMULATION_MODE,
        duration=900,
    )
    assert cw is not None
    assert dog is twin
    assert calls == ["client", "twin", "affect:simulation", "ensure_attached"]
    assert "get_pose" not in calls
    assert "listen" not in calls


def test_playground_session_uses_the_same_order(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    twin = FakeTwin(calls)

    def fake_cyberwave(**kwargs: Any) -> FakeClient:
        calls.append("client")
        return FakeClient(calls, twin)

    monkeypatch.setattr("finder.cyberwave_session.Cyberwave", fake_cyberwave)
    open_twin_session("env", "twin", mode=PLAYGROUND_MODE)
    assert calls == ["client", "twin", "affect:playground", "ensure_attached"]


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def test_scripts_read_pose_only_after_affect() -> None:
    for path in SCRIPTS:
        tree = ast.parse(path.read_text())
        main = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        seen_session = False
        for node in ast.walk(main):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node.func)
            if name == "open_twin_session":
                seen_session = True
            if name in POSE_CALLS:
                assert seen_session, f"{path.name} calls {name} before open_twin_session"
            if name == "affect":
                raise AssertionError(f"{path.name} calls affect() directly in main")
            if name == "pose" and not seen_session:
                raise AssertionError(f"{path.name} uses pose before the session helper")
        assert seen_session, f"{path.name} does not open a twin session"
        source = path.read_text()
        assert "listen(" not in source
        assert ".pose.get(" not in source
        assert ".pose.on_update(" not in source
