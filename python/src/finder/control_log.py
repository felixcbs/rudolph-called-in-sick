"""Control-step logging and a top-view path plot for M3."""

from __future__ import annotations

import csv
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from finder.navigation import OBSTACLES, PRESENTS

CSV_FIELDS = [
    "time_s",
    "x",
    "y",
    "z",
    "yaw_rad",
    "pose_age_s",
    "message_time_s",
    "receive_time_s",
    "target_x",
    "target_y",
    "distance_m",
    "heading_error_rad",
    "command",
]


class ControlLog:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "control.csv"
        self.rows: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        with self.path.open("w", newline="") as handle:
            csv.DictWriter(handle, fieldnames=CSV_FIELDS).writeheader()

    def write(self, row: dict[str, Any]) -> None:
        with self._lock:
            self.rows.append(row)
            with self.path.open("a", newline="") as handle:
                csv.DictWriter(handle, fieldnames=CSV_FIELDS).writerow(row)

    def plot(
        self,
        waypoints: list[tuple[float, float]],
        *,
        rows: list[dict[str, Any]] | None = None,
        path: Path | None = None,
    ) -> Path:
        width, height = 1000, 560
        image = np.full((height, width, 3), 245, dtype=np.uint8)
        min_x, max_x = -3.3, 7.3
        min_y, max_y = -2.8, 2.8

        def to_px(x: float, y: float) -> tuple[int, int]:
            px = int((x - min_x) / (max_x - min_x) * (width - 1))
            py = int((max_y - y) / (max_y - min_y) * (height - 1))
            return px, py

        for box in OBSTACLES:
            p1 = to_px(box.min_x, box.max_y)
            p2 = to_px(box.max_x, box.min_y)
            color = (40, 40, 40) if box.name.startswith(("wall-", "divider-")) else (160, 160, 160)
            cv2.rectangle(image, p1, p2, color, -1)
        for present in PRESENTS:
            cx = (present.min_x + present.max_x) / 2
            cy = (present.min_y + present.max_y) / 2
            cv2.circle(image, to_px(cx, cy), 7, (0, 0, 220), -1)
        for x, y in waypoints:
            cv2.drawMarker(image, to_px(x, y), (0, 140, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
        source = self.rows if rows is None else rows
        points = [
            to_px(float(row["x"]), float(row["y"]))
            for row in source
            if row.get("x") not in {"", None}
        ]
        for start, end in zip(points, points[1:], strict=False):
            cv2.line(image, start, end, (200, 80, 0), 2)
        if points:
            cv2.circle(image, points[0], 6, (0, 180, 0), -1)
            cv2.circle(image, points[-1], 6, (180, 0, 0), -1)
        out = self.run_dir / "path.png" if path is None else path
        cv2.imwrite(str(out), image)
        return out
