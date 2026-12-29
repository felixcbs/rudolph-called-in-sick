"""Shared fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _photos_stay_out_of_runs(monkeypatch, tmp_path_factory) -> None:
    """Test missions save photos. They must not fill runs/ in the repo."""
    root = tmp_path_factory.mktemp("repo")
    monkeypatch.setattr("finder.mission.ROOT", root)
    monkeypatch.setattr("finder.mock_mission.ROOT", root)
