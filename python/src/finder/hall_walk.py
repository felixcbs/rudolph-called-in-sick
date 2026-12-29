"""Walk one hall round with the existing motion code. No search and no vision."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any

from finder.navigation import Box


def hall_obstacles(hall: dict[str, Any]) -> list[Box]:
    boxes: list[Box] = []
    for wall in hall.get("walls") or []:
        boxes.append(
            Box(
                str(wall.get("name") or "wall"),
                float(wall["min_x"]),
                float(wall["min_y"]),
                float(wall["max_x"]),
                float(wall["max_y"]),
            )
        )
    for item in hall.get("furniture") or []:
        boxes.append(
            Box(
                str(item.get("name") or "furniture"),
                float(item["min_x"]),
                float(item["min_y"]),
                float(item["max_x"]),
                float(item["max_y"]),
            )
        )
    return boxes


def _key(x: float, y: float) -> tuple[float, float]:
    return (round(x, 3), round(y, 3))


def walk_graph(hall: dict[str, Any]) -> dict[tuple[float, float], list[tuple[float, float]]]:
    graph: dict[tuple[float, float], list[tuple[float, float]]] = {}
    for walk in hall.get("walkways") or []:
        a = _key(float(walk["x1"]), float(walk["y1"]))
        b = _key(float(walk["x2"]), float(walk["y2"]))
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    return graph


def nearest_node(
    graph: dict[tuple[float, float], list[tuple[float, float]]], x: float, y: float
) -> tuple[float, float]:
    return min(graph, key=lambda node: math.hypot(node[0] - x, node[1] - y))


class PoseRecorder:
    def __init__(self, dog: Any, dest: Path) -> None:
        self.dog = dog
        self.dest = dest
        self.rows: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        self.dest.parent.mkdir(parents=True, exist_ok=True)
        handle = getattr(self.dog, "pose", None)
        on_update = getattr(handle, "on_update", None)
        if callable(on_update):
            on_update(self._on_pose)
        self._thread = threading.Thread(target=self._poll, name="pose-log", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.dest.write_text("\n".join(json.dumps(row) for row in self.rows) + ("\n" if self.rows else ""))

    def _store(self, pose: dict[str, Any]) -> None:
        position = pose.get("position") or {}
        rotation = pose.get("rotation") or {}
        row = {
            "t": time.time(),
            "x": float(position.get("x", 0.0)),
            "y": float(position.get("y", 0.0)),
            "z": float(position.get("z", 0.0)),
            "orientation": {
                "x": float(rotation.get("x", 0.0)),
                "y": float(rotation.get("y", 0.0)),
                "z": float(rotation.get("z", 0.0)),
                "w": float(rotation.get("w", 1.0)),
            },
        }
        with self._lock:
            if self.rows:
                last = self.rows[-1]
                if (
                    abs(last["x"] - row["x"]) < 1e-5
                    and abs(last["y"] - row["y"]) < 1e-5
                    and abs(last["t"] - row["t"]) < 0.01
                ):
                    return
            self.rows.append(row)
            if len(self.rows) % 25 == 0:
                self.dest.write_text(
                    "\n".join(json.dumps(item) for item in self.rows) + "\n"
                )

    def _on_pose(self, pose: Any) -> None:
        if hasattr(pose, "to_legacy_pose"):
            pose = pose.to_legacy_pose()
        if isinstance(pose, dict) and "position" in pose:
            self._store(pose)

    def _poll(self) -> None:
        while not self._stop.is_set():
            getter = getattr(self.dog, "get_pose", None)
            pose = getter() if callable(getter) else None
            if isinstance(pose, dict) and "position" in pose:
                self._store(pose)
            time.sleep(0.02)


def clearance_m(hall: dict[str, Any], x: float, y: float) -> float:
    best = 1e9
    for box in hall_obstacles(hall):
        dx = 0.0 if box.min_x <= x <= box.max_x else min(abs(x - box.min_x), abs(x - box.max_x))
        dy = 0.0 if box.min_y <= y <= box.max_y else min(abs(y - box.min_y), abs(y - box.max_y))
        if box.min_x <= x <= box.max_x and box.min_y <= y <= box.max_y:
            dist = 0.0
        elif box.min_x <= x <= box.max_x:
            dist = dy
        elif box.min_y <= y <= box.max_y:
            dist = dx
        else:
            dist = math.hypot(dx, dy)
        best = min(best, dist)
    return best
