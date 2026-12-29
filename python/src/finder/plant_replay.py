"""Replay recorded plant poses and saved photos. No simulation."""

from __future__ import annotations

import csv
import math
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from finder.plant_scene import START_XY
from finder.vision import encode_jpeg

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POSE_LOG = ROOT / "runs" / "plant" / "20261226T190320Z" / "control.csv"
DEFAULT_PHOTO_DIR = ROOT / "runs" / "plant" / "20261226T190320Z" / "photos"
EXTRA_PHOTO_DIR = ROOT / "reports" / "20261226-1927_search-sim" / "photos"
PHOTO_FILES = {
    "staging": ["staging_1.jpg", "staging_2.jpg", "staging_3.jpg"],
    "rework": ["rework_4.jpg", "rework_5.jpg", "rework_6.jpg"],
    "goods receipt": [
        "goods_receipt_7.jpg",
        "goods_receipt_8.jpg",
        "goods_receipt_9.jpg",
    ],
    "blocked stock": ["blocked_stock_9.jpg", "blocked_stock_10.jpg", "blocked_stock_9.jpg"],
    "packing": ["packing_11.jpg", "packing_12.jpg", "packing_11.jpg"],
}


def _load_rows(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with path.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    "time_s": float(raw["time_s"]),
                    "x": float(raw["x"]),
                    "y": float(raw["y"]),
                    "yaw_rad": float(raw["yaw_rad"]),
                }
            )
    if not rows:
        raise RuntimeError(f"no poses in {path}")
    return rows


def compress_idle(
    rows: list[dict[str, float]],
    *,
    max_idle_s: float = 1.0,
    radius_m: float = 0.18,
) -> list[dict[str, float]]:
    """Drop long parked waits, including waits with small pose jitter."""
    compressed = [{**rows[0], "time_s": 0.0}]
    out_t = 0.0
    idle_started: float | None = None
    last = rows[0]
    anchor = rows[0]
    for row in rows[1:]:
        dt = max(0.0, row["time_s"] - last["time_s"])
        parked = math.hypot(row["x"] - anchor["x"], row["y"] - anchor["y"]) <= radius_m
        if parked:
            if idle_started is None:
                idle_started = last["time_s"]
        else:
            if idle_started is not None:
                out_t += min(max_idle_s, last["time_s"] - idle_started)
                idle_started = None
            else:
                out_t += dt
            compressed.append({**row, "time_s": out_t})
            anchor = row
        last = row
    return compressed


class ReplayPlantRobot:
    def __init__(
        self,
        *,
        pose_log: Path | None = None,
        photo_dir: Path | None = None,
        extra_photo_dir: Path | None = None,
        log: Any | None = None,
    ) -> None:
        self.pose_log = pose_log or DEFAULT_POSE_LOG
        self.source_photo_dir = photo_dir or DEFAULT_PHOTO_DIR
        self.photo_dir = self.source_photo_dir
        self.extra_photo_dir = extra_photo_dir or EXTRA_PHOTO_DIR
        self.output_photo_dir: Path | None = None
        self.log = log
        self.ready = False
        self.current: str | None = None
        self.left = False
        self.interrupt = False
        self.visits: list[str] = []
        self.captures = 0
        self.last_jpeg: bytes | None = None
        self.last_photo_name: str | None = None
        self.last_photo_area: str | None = None
        self.last_photo_time: str | None = None
        self.last_photo_yaw_deg: float | None = None
        self.last_standing_s: float | None = None
        self.rows: list[dict[str, float]] = []
        self._index = 0
        self._lock = threading.Lock()
        self._paused = True
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._photo_used: dict[str, int] = {}
        self.x = START_XY[0]
        self.y = START_XY[1]
        self.yaw_deg = 90.0

    def prepare(self) -> None:
        self._stop_playback()
        self.x = START_XY[0]
        self.y = START_XY[1]
        self.yaw_deg = 90.0
        self.current = None
        self.left = False
        self.interrupt = False
        self.visits = []
        self.captures = 0
        self.last_jpeg = None
        self._index = 0
        self._photo_used = {}
        self._stop.clear()
        self._paused = True
        self.ready = True

    def drive_to_area(self, area: str) -> None:
        from finder.plant_path import approach_waypoints

        pose = self.pose()
        for x, y in approach_waypoints(area, (pose["x"], pose["y"])):
            if self.interrupt:
                return
            self.go_to(x, y)
        self.current = area
        self.left = False
        self.visits.append(area)
        self._photo_used[area] = 0

    def go_to(self, x: float, y: float) -> None:
        from finder.plant_walkways import walkway_path

        pose = self.pose()
        for px, py in walkway_path((pose["x"], pose["y"]), (x, y)):
            self._walk_segment(px, py)

    def drive_to_transit(self, area: str) -> None:
        from finder.plant_path import path_to_transit

        pose = self.pose()
        for x, y in path_to_transit(area, (pose["x"], pose["y"]))[1:]:
            if self.interrupt:
                return
            self.go_to(x, y)
        if not self.interrupt:
            self.left = True

    def turn_to(self, heading_deg: float) -> None:
        self.yaw_deg = heading_deg
        time.sleep(0.2)

    def capture(self) -> np.ndarray:
        if self.current is None:
            raise RuntimeError("robot is not at an area")
        names = PHOTO_FILES[self.current]
        index = self._photo_used.get(self.current, 0)
        name = names[min(index, len(names) - 1)]
        path = self.source_photo_dir / name
        if not path.exists():
            path = self.extra_photo_dir / name
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"missing replay photo {name}")
        if index >= len(names):
            image = image.copy()
            image[0, 0, 0] = (int(image[0, 0, 0]) + 1 + index) % 256
        self._photo_used[self.current] = index + 1
        self.captures += 1
        self.last_jpeg = encode_jpeg(image)
        self.last_photo_name = name
        self.last_photo_area = self.current
        from datetime import UTC, datetime

        self.last_photo_time = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        self.last_photo_yaw_deg = float(self.yaw_deg)
        self.last_standing_s = 0.0
        if self.output_photo_dir is not None:
            area = (self.current or "unknown").replace(" ", "_")
            cv2.imwrite(str(self.output_photo_dir / f"{area}_{self.captures}.jpg"), image)
        if self.log is not None:
            self.log.write(
                {
                    "time_s": time.monotonic(),
                    "x": self.x,
                    "y": self.y,
                    "z": 0.318,
                    "yaw_rad": math.radians(self.yaw_deg),
                    "pose_age_s": 0.0,
                    "message_time_s": 0.0,
                    "receive_time_s": 0.0,
                    "target_x": self.x,
                    "target_y": self.y,
                    "distance_m": 0.0,
                    "heading_error_rad": 0.0,
                    "command": "replay_capture",
                }
            )
        return image

    def stop(self) -> None:
        self.interrupt = True
        self._paused = True

    def set_interrupt(self, active: bool) -> None:
        self.interrupt = active
        if active:
            self.stop()

    def simulation_running(self) -> bool:
        return self.ready and not self._stop.is_set()

    def remaining_simulation_s(self) -> float | None:
        return None

    def pose(self) -> dict[str, float]:
        with self._lock:
            return {"x": self.x, "y": self.y, "yaw_deg": self.yaw_deg}

    def close(self) -> None:
        self._stop_playback()
        self.ready = False
        print("simulation stopped: True", flush=True)

    def _stop_playback(self) -> None:
        self._stop.set()
        self._paused = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _walk_segment(self, x: float, y: float) -> None:
        self.interrupt = False
        speed = 0.6
        while not self.interrupt:
            pose = self.pose()
            dx = x - pose["x"]
            dy = y - pose["y"]
            dist = math.hypot(dx, dy)
            if dist <= 0.08:
                with self._lock:
                    self.x = x
                    self.y = y
                return
            step = min(dist, speed * 0.05)
            with self._lock:
                self.x = pose["x"] + dx / dist * step
                self.y = pose["y"] + dy / dist * step
                self.yaw_deg = math.degrees(math.atan2(dy, dx))
            time.sleep(0.05)
        return
