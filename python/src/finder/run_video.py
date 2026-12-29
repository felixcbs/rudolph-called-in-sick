"""Build real-time run videos from re-rendered overhead frames."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from finder.hall_io import load_hall
from finder.overhead_camera import overhead_crop_box
from finder.rerender import (
    FPS,
    LABEL,
    check_render_against_poses,
    check_still_cloud_frame,
    find_joint_file,
    find_mujoco_xml,
    find_pose_file,
    load_joints,
    load_poses,
    prepare_placement,
    render_overhead,
)

TARGET_FPS = FPS
COMBINED_SIZE = (1920, 1080)
LABEL_H = 42
GAP = 16
ROOT = Path(__file__).resolve().parents[2]


def _read_index(folder: Path) -> list[dict[str, Any]]:
    index_path = folder / "index.jsonl"
    rows: list[dict[str, Any]] = []
    if not index_path.exists():
        return rows
    for line in index_path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    rows.sort(key=lambda row: float(row["t"]))
    return rows


def _write_realtime(
    frames: list[tuple[float, np.ndarray]], dest: Path, fps: float = TARGET_FPS
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise RuntimeError(f"no frames for {dest.name}")
    height, width = frames[0][1].shape[:2]
    writer = cv2.VideoWriter(
        str(dest),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer for {dest}")
    start = frames[0][0]
    end = frames[-1][0]
    duration = max(1.0 / fps, end - start)
    count = max(1, int(round(duration * fps)))
    cursor = 0
    gaps = 0
    max_gap = 0.0
    for i in range(count):
        t = start + i / fps
        while cursor + 1 < len(frames) and frames[cursor + 1][0] <= t:
            cursor += 1
        if cursor + 1 < len(frames):
            gap = frames[cursor + 1][0] - frames[cursor][0]
            max_gap = max(max_gap, gap)
            if gap > 2.0 / fps:
                gaps += 1
        writer.write(frames[cursor][1])
    writer.release()
    return {
        "path": str(dest),
        "frames_in": len(frames),
        "frames_out": count,
        "fps": fps,
        "duration_s": round(duration, 3),
        "size_bytes": dest.stat().st_size,
        "max_gap_s": round(max_gap, 3),
        "gap_events": gaps,
        "width": width,
        "height": height,
    }


def _row_time(row: dict[str, Any]) -> float:
    if row.get("unix") is not None:
        return float(row["unix"])
    utc = row.get("utc")
    if utc:
        from datetime import datetime

        return datetime.fromisoformat(str(utc).replace("Z", "+00:00")).timestamp()
    return float(row["t"])


def frames_from_folder(folder: Path) -> list[tuple[float, np.ndarray]]:
    loaded: list[tuple[float, np.ndarray]] = []
    for row in _read_index(folder):
        image = cv2.imread(str(folder / row["file"]))
        if image is None:
            continue
        loaded.append((_row_time(row), image))
    return loaded


def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _letterbox(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = (28, 28, 28)
    ih, iw = image.shape[:2]
    scale = min(width / float(iw), height / float(ih))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    fitted = _fit(image, nw, nh)
    x0 = (width - nw) // 2
    y0 = (height - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = fitted
    return canvas


def crop_overhead(
    image: np.ndarray,
    hall: dict[str, Any],
    placement: dict[str, Any],
) -> np.ndarray:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = overhead_crop_box(hall, placement, width, height)
    return image[y0:y1, x0:x1]


def _label_text(hall_name: str, result: str) -> str:
    _ = hall_name, result
    return LABEL


def combine_views(
    overhead: np.ndarray,
    robot: np.ndarray,
    *,
    hall_name: str = "hall",
    result: str = "run",
) -> np.ndarray:
    """Place the robot camera beside the hall. The hall stays fully visible."""
    canvas = np.zeros((COMBINED_SIZE[1], COMBINED_SIZE[0], 3), dtype=np.uint8)
    canvas[:, :] = (22, 22, 22)
    label = _label_text(hall_name, result)
    cv2.putText(
        canvas,
        label,
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )
    body_h = COMBINED_SIZE[1] - LABEL_H
    robot_w = 560
    robot_h = int(round(robot_w * 9 / 16))
    hall_w = COMBINED_SIZE[0] - robot_w - 3 * GAP
    hall_panel = _letterbox(overhead, hall_w, body_h - GAP)
    canvas[LABEL_H : LABEL_H + hall_panel.shape[0], GAP : GAP + hall_w] = hall_panel
    robot_panel = _letterbox(robot, robot_w, robot_h)
    rx = COMBINED_SIZE[0] - robot_w - GAP
    ry = LABEL_H + (body_h - robot_h) // 2
    canvas[ry : ry + robot_h, rx : rx + robot_w] = robot_panel
    cv2.rectangle(
        canvas,
        (rx - 2, ry - 2),
        (rx + robot_w + 1, ry + robot_h + 1),
        (210, 210, 210),
        2,
    )
    return canvas


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data if isinstance(data, dict) else None


def _resolve_hall_and_placement(
    run_dir: Path,
    hall_file: str | Path | None,
    placement: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    hall = None
    place = placement
    if hall_file is not None:
        hall = load_hall(hall_file)
    elif (run_dir / "hall.json").exists():
        hall = load_hall(run_dir / "hall.json")
    elif (ROOT / "halls" / "original.json").exists():
        hall = load_hall(ROOT / "halls" / "original.json")
    if place is None:
        place = _load_json(run_dir / "placement.json")
    if place is None:
        place = _load_json(ROOT / "runs" / "generated_halls" / "part_a_placement.json")
    return hall, place


def _run_label(run_dir: Path, hall_name: str, result: str | None) -> tuple[str, str]:
    mission = _load_json(run_dir / "mission.json") or {}
    nested = mission.get("mission") if isinstance(mission.get("mission"), dict) else mission
    found = result
    if not found:
        location = nested.get("location") or nested.get("found") or mission.get("location")
        status = nested.get("status") or mission.get("status") or "run"
        found = f"found {location}" if location and location != "found" else str(status)
        if mission.get("found") == "found" and mission.get("location"):
            found = f"found {mission['location']}"
    name = hall_name or str((nested or {}).get("hall") or "original")
    return name, str(found)


def _rerender_overhead_frames(
    run_dir: Path,
    hall_file: str | Path,
    placement: dict[str, Any] | None,
) -> tuple[list[tuple[float, np.ndarray]], dict[str, Any], dict[str, Any]]:
    pose_file = find_pose_file(run_dir)
    joint_file = find_joint_file(run_dir)
    xml_path = find_mujoco_xml(run_dir)
    if pose_file is None or joint_file is None or xml_path is None:
        raise RuntimeError("re-render needs poses, joints, and a MuJoCo scene")
    poses = load_poses(pose_file)
    joints = load_joints(joint_file)
    # Always render at 1920 x 1080 from the hall file. Older saved placements
    # can still hold the live camera height and field of view.
    place = prepare_placement(hall_file)
    if placement and placement.get("width") == 1920 and placement.get("height") == 1080:
        place = placement
    rendered = render_overhead(
        xml_path=xml_path,
        poses=poses,
        joints=joints,
        placement=place,
        out_dir=run_dir,
        fps=TARGET_FPS,
    )
    frames_dir = Path(rendered["frames_dir"])
    frames = []
    for row in rendered["index"]:
        image = cv2.imread(str(frames_dir / row["file"]))
        if image is not None:
            frames.append((float(row["unix"]), image))
    pose_check = check_render_against_poses(frames_dir, rendered["index"], poses, place)
    cloud_check = check_still_cloud_frame(
        poses=poses,
        cloud_dir=run_dir / "overhead",
        render_dir=frames_dir,
        render_index=rendered["index"],
        placement=place,
    )
    checks = {
        "pose": pose_check,
        "cloud_still": cloud_check,
        "ok": bool(pose_check.get("ok") and cloud_check.get("ok")),
        "label": LABEL,
    }
    (run_dir / "rerender_check.json").write_text(json.dumps(checks, indent=2, default=str))
    return frames, place, checks


def export_run_video(
    run: str | Path,
    *,
    hall_file: str | Path | None = None,
    placement: dict[str, Any] | None = None,
    hall_name: str | None = None,
    result: str | None = None,
    fps: float = TARGET_FPS,
) -> dict[str, Any]:
    """Create overhead, robot, and combined 16:9 videos in real time."""
    run_dir = Path(run)
    hall, place = _resolve_hall_and_placement(run_dir, hall_file, placement)
    if hall_file is None and hall is not None:
        hall_file = hall.get("_path") or (ROOT / "halls" / "original.json")
    if hall_file is None:
        hall_file = ROOT / "halls" / "original.json"
    place = prepare_placement(hall_file)
    overhead_frames, place, checks = _rerender_overhead_frames(run_dir, hall_file, place)
    robot_frames = frames_from_folder(run_dir / "front")
    if not robot_frames:
        raise RuntimeError("robot camera frames are missing")
    start_u = overhead_frames[0][0]
    end_u = overhead_frames[-1][0]
    robot_frames = [(t, image) for t, image in robot_frames if start_u - 1.0 <= t <= end_u + 1.0]
    if not robot_frames:
        raise RuntimeError("robot camera frames do not overlap the pose log")
    crop_box = None
    hall_crops: list[tuple[float, np.ndarray]] = []
    if hall is not None and place is not None and overhead_frames:
        height, width = overhead_frames[0][1].shape[:2]
        crop_box = overhead_crop_box(hall, place, width, height)
        cropped = []
        for t, image in overhead_frames:
            crop = crop_overhead(image, hall, place)
            hall_crops.append((t, crop))
            canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
            canvas[:, :] = (22, 22, 22)
            fitted = _letterbox(crop, 1920, 1080)
            canvas[:, :] = fitted
            cv2.putText(
                canvas,
                LABEL,
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (245, 245, 245),
                2,
                cv2.LINE_AA,
            )
            cropped.append((t, canvas))
        overhead_frames = cropped
    if not hall_crops:
        hall_crops = list(overhead_frames)
    videos = run_dir / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    overhead_info = _write_realtime(overhead_frames, videos / "overhead.mp4", fps=fps)
    robot_info = _write_realtime(robot_frames, videos / "robot.mp4", fps=fps)
    start = max(overhead_frames[0][0], robot_frames[0][0])
    end = min(overhead_frames[-1][0], robot_frames[-1][0])
    duration = max(1.0 / fps, end - start)
    count = max(1, int(round(duration * fps)))
    name, outcome = _run_label(run_dir, hall_name or "", result)
    combined_frames: list[tuple[float, np.ndarray]] = []
    oi = ri = 0
    for i in range(count):
        t = start + i / fps
        while oi + 1 < len(hall_crops) and hall_crops[oi + 1][0] <= t:
            oi += 1
        while ri + 1 < len(robot_frames) and robot_frames[ri + 1][0] <= t:
            ri += 1
        combined_frames.append(
            (
                t,
                combine_views(
                    hall_crops[oi][1],
                    robot_frames[ri][1],
                    hall_name=name,
                    result=outcome,
                ),
            )
        )
    combined_info = _write_realtime(combined_frames, videos / "combined.mp4", fps=fps)
    summary = {
        "overhead": overhead_info,
        "robot": robot_info,
        "combined": combined_info,
        "real_time": True,
        "crop_box": None if crop_box is None else list(crop_box),
        "label": LABEL,
        "layout": "hall left, robot camera right, 16:9",
        "checks": checks,
        "source": "re-render",
    }
    (videos / "export.json").write_text(json.dumps(summary, indent=2, default=str))
    if combined_frames:
        cv2.imwrite(str(run_dir / "combined_first.jpg"), combined_frames[0][1])
        mid = combined_frames[len(combined_frames) // 2][1]
        cv2.imwrite(str(run_dir / "combined_mid.jpg"), mid)
        cv2.imwrite(str(videos / "overhead_crop_first.jpg"), overhead_frames[0][1])
    return summary
