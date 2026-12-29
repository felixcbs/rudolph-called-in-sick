"""Save overhead and front camera frames in a separate process."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
from cyberwave import Cyberwave
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
MAX_FPS = 15.0


def _decode(payload: bytes):
    import numpy as np

    array = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("failed to decode camera JPEG")
    return frame


def grab(cw: Cyberwave, twin_id: str, sensor_id: str):
    payload = cw.twins.get_latest_frame(
        twin_id,
        sensor_id=sensor_id,
        source_type="sim",
        _request_timeout=2.0,
    )
    if isinstance(payload, tuple):
        payload = payload[0]
    return _decode(payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stop-file", required=True)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    ids = json.loads(Path(args.ids).read_text())
    out = Path(args.out)
    overhead_dir = out / "overhead"
    front_dir = out / "front"
    overhead_dir.mkdir(parents=True, exist_ok=True)
    front_dir.mkdir(parents=True, exist_ok=True)
    cw = Cyberwave()
    period = 1.0 / MAX_FPS
    started = time.monotonic()
    counts = {"overhead": 0, "front": 0, "errors": 0}
    stop_file = Path(args.stop_file)
    indexes = {
        "overhead": (overhead_dir / "index.jsonl").open("w"),
        "front": (front_dir / "index.jsonl").open("w"),
    }
    try:
        while not stop_file.exists():
            loop_started = time.monotonic()
            stamp = datetime.now(UTC).isoformat().replace("+00:00", "Z")
            t = loop_started - started
            for key, twin_key, sensor, folder in (
                ("overhead", "camera_twin_id", "color_camera", overhead_dir),
                ("front", "robot_twin_id", "front_camera", front_dir),
            ):
                try:
                    frame = grab(cw, ids[twin_key], sensor)
                except Exception:
                    counts["errors"] += 1
                    continue
                name = f"{counts[key]:05d}.jpg"
                cv2.imwrite(str(folder / name), frame)
                row = {"t": round(t, 4), "utc": stamp, "file": name}
                indexes[key].write(json.dumps(row) + "\n")
                indexes[key].flush()
                counts[key] += 1
            spent = time.monotonic() - loop_started
            if spent < period:
                time.sleep(period - spent)
    finally:
        for handle in indexes.values():
            handle.close()
        (out / "capture_counts.json").write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
