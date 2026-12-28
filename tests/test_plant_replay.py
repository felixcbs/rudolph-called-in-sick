"""Replay helpers. No simulation and no network."""

from __future__ import annotations

import math

import pytest

from finder.plant_path import path_crosses_wall_or_rack
from finder.plant_replay import DEFAULT_POSE_LOG, compress_idle
from finder.plant_scene import TRANSIT
from finder.plant_views import area_photos


def test_compress_idle_collapses_a_jittery_wait() -> None:
    rows = [{"time_s": 0.0, "x": 0.0, "y": 0.0, "yaw_rad": 0.0}]
    for index in range(1, 51):
        jitter = 0.04 if index % 2 == 0 else -0.03
        rows.append(
            {
                "time_s": float(index),
                "x": jitter,
                "y": 0.02,
                "yaw_rad": 0.0,
            }
        )
    rows.append({"time_s": 51.0, "x": 1.0, "y": 0.0, "yaw_rad": 0.0})
    compressed = compress_idle(rows)
    assert compressed[-1]["time_s"] <= 3.0
    assert compressed[-1]["x"] == 1.0


@pytest.mark.skipif(not DEFAULT_POSE_LOG.exists(), reason="recorded pose log missing")
def test_compressed_failed_run_keeps_viewpoints_and_short_transit_waits() -> None:
    from finder.plant_replay import _load_rows

    compressed = compress_idle(_load_rows(DEFAULT_POSE_LOG))
    path = [(row["x"], row["y"]) for row in compressed]
    assert path_crosses_wall_or_rack(path) is None
    for name in ("staging", "rework", "goods receipt"):
        x, y, _heading = area_photos(name, 90.0)[0]
        assert any(math.hypot(px - x, py - y) <= 0.40 for px, py in path), name
    for transit in TRANSIT.values():
        waits: list[float] = []
        start: float | None = None
        last_t: float | None = None
        for row in compressed:
            near = math.hypot(row["x"] - transit[0], row["y"] - transit[1]) <= 0.40
            if near:
                if start is None:
                    start = row["time_s"]
                last_t = row["time_s"]
            elif start is not None and last_t is not None:
                waits.append(last_t - start)
                start = None
        if start is not None and last_t is not None:
            waits.append(last_t - start)
        assert waits
        assert max(waits) <= 15.0
