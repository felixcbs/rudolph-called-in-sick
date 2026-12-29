"""Re-render an overhead run from recorded poses and joints."""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
import pyarrow.parquet as pq

from finder.navigation import yaw_from_quaternion
from finder.overhead_camera import _project, place_overhead_camera, scale_placement

FPS = 30.0
WIDTH = 1920
HEIGHT = 1080
LABEL = "re-rendered from recorded poses and joints"
MAX_POSE_ERROR_M = 0.05
JOINT_FROM_PARQUET = [
    "FL_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FR_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "RL_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RR_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
]
JOINT_ORDER = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
]


def _unix(utc: str) -> float:
    return datetime.fromisoformat(utc.replace("Z", "+00:00")).timestamp()


def interp(ts: np.ndarray, values: np.ndarray, t: float) -> np.ndarray:
    if t <= ts[0]:
        return values[0]
    if t >= ts[-1]:
        return values[-1]
    i = int(np.searchsorted(ts, t) - 1)
    i = max(0, min(i, len(ts) - 2))
    span = ts[i + 1] - ts[i]
    a = 0.0 if span <= 1e-9 else (t - ts[i]) / span
    return (1.0 - a) * values[i] + a * values[i + 1]


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def remap_joints(sample: np.ndarray) -> np.ndarray:
    by_name = {name: sample[i] for i, name in enumerate(JOINT_FROM_PARQUET)}
    return np.array([by_name[name] for name in JOINT_ORDER], dtype=float)


def load_poses(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        yaw = []
        for row in rows:
            if "yaw" in row:
                yaw.append(float(row["yaw"]))
            elif "orientation" in row:
                yaw.append(yaw_from_quaternion(row["orientation"]))
            else:
                yaw.append(float(row.get("yaw_rad") or 0.0))
        return {
            "t": np.array([float(row["t"]) for row in rows]),
            "x": np.array([float(row["x"]) for row in rows]),
            "y": np.array([float(row["y"]) for row in rows]),
            "z": np.array([float(row.get("z") or 0.32) for row in rows]),
            "yaw": np.array(yaw),
        }
    rows = list(csv.DictReader(path.open()))
    time_key = "message_time_s" if rows and "message_time_s" in rows[0] else "time_s"
    return {
        "t": np.array([float(r[time_key]) for r in rows]),
        "x": np.array([float(r["x"]) for r in rows]),
        "y": np.array([float(r["y"]) for r in rows]),
        "z": np.array([float(r["z"]) for r in rows]),
        "yaw": np.array([float(r["yaw_rad"]) for r in rows]),
    }


def load_joints(path: Path) -> dict[str, np.ndarray]:
    table = pq.read_table(path)
    obs = np.array(table.column("observation_state").to_pylist(), dtype=float)
    return {"t": np.array(table.column("timestamp").to_pylist(), dtype=float), "q": obs}


def find_pose_file(run_dir: Path) -> Path | None:
    for name in ("poses.jsonl", "control.csv"):
        path = run_dir / name
        if path.exists():
            return path
    return None


def find_joint_file(run_dir: Path) -> Path | None:
    direct = run_dir / "joints.parquet"
    if direct.exists():
        return direct
    matches = sorted(run_dir.glob("**/*.parquet"))
    return matches[0] if matches else None


def find_mujoco_xml(run_dir: Path) -> Path | None:
    for path in (
        run_dir / "mujoco_scene.xml",
        run_dir / "mujoco" / "mujoco_scene.xml",
        run_dir / "scene" / "mujoco_scene.xml",
    ):
        if path.exists():
            return path
    matches = sorted(run_dir.glob("**/mujoco_scene.xml"))
    return matches[0] if matches else None


def apply_camera_buffer(xml_path: Path) -> None:
    text = xml_path.read_text()
    if "<visual>" not in text:
        text = text.replace(
            "<compiler",
            '<visual>\n    <global offwidth="1920" offheight="1080"/>\n  </visual>\n  <compiler',
            1,
        )
        xml_path.write_text(text)


def robot_world_from_pixel(
    u: float, v: float, placement: dict, width: int, height: int, z: float = 0.32
) -> tuple[float, float]:
    cam = scale_placement(placement, width, height)
    cam_x = (u - cam["cx"]) / cam["fx"] * (cam["z"] - z)
    cam_y = (cam["cy"] - v) / cam["fy"] * (cam["z"] - z)
    if placement["long_axis"] == "x":
        return cam["x"] + cam_x, cam["y"] + cam_y
    return cam["x"] - cam_y, cam["y"] + cam_x


def find_robot_pixel(
    image: np.ndarray, guess: tuple[float, float] | None
) -> tuple[float, float] | None:
    if guess is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = image.shape[1] / 640.0
    radius = max(12, int(round(18 * scale)))
    u, v = int(round(guess[0])), int(round(guess[1]))
    x0, x1 = max(0, u - radius), min(image.shape[1], u + radius + 1)
    y0, y1 = max(0, v - radius), min(image.shape[0], v + radius + 1)
    patch = gray[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    floor = float(np.median(patch))
    mask = (np.abs(patch.astype(np.float32) - floor) >= 12).astype(np.uint8)
    mask = cv2.medianBlur(mask, 3)
    num, _labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    min_area = max(4, int(4 * scale * scale))
    best = None
    best_score = 1e9
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        cx = float(cents[i][0] + x0)
        cy = float(cents[i][1] + y0)
        score = math.hypot(cx - guess[0], cy - guess[1])
        if score < best_score:
            best_score = score
            best = (cx, cy)
    if best is None or best_score > radius:
        return None
    return best


def standstill_windows(poses: dict[str, np.ndarray], min_s: float = 3.0) -> list[dict[str, float]]:
    windows: list[dict[str, float]] = []
    i = 0
    n = len(poses["t"])
    while i < n:
        j = i
        while j + 1 < n:
            dx = float(poses["x"][j + 1] - poses["x"][i])
            dy = float(poses["y"][j + 1] - poses["y"][i])
            if dx * dx + dy * dy > 0.02 * 0.02:
                break
            j += 1
        dur = float(poses["t"][j] - poses["t"][i])
        if dur >= min_s:
            windows.append(
                {
                    "start": float(poses["t"][i]),
                    "end": float(poses["t"][j]),
                    "duration_s": dur,
                    "x": float(poses["x"][i]),
                    "y": float(poses["y"][i]),
                }
            )
        i = j + 1 if j > i else i + 1
    return windows


def render_overhead(
    *,
    xml_path: Path,
    poses: dict[str, np.ndarray],
    joints: dict[str, np.ndarray],
    placement: dict[str, Any],
    out_dir: Path,
    fps: float = FPS,
) -> dict[str, Any]:
    apply_camera_buffer(xml_path)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    cam_name = next(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
        for i in range(model.ncam)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) or "").endswith("color_camera")
    )
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    body_id = model.cam_bodyid[cam_id]
    model.body_pos[body_id] = [placement["x"], placement["y"], placement["z"]]
    model.cam_fovy[cam_id] = placement["vfov_deg"]
    start = max(float(poses["t"][0]), float(joints["t"][0]))
    end = min(float(poses["t"][-1]), float(joints["t"][-1]))
    count = int(round((end - start) * fps)) + 1
    frames_dir = out_dir / "overhead_rerender"
    frames_dir.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    index_rows = []
    try:
        for i in range(count):
            t = start + i / fps
            x = float(interp(poses["t"], poses["x"], t))
            y = float(interp(poses["t"], poses["y"], t))
            z = float(interp(poses["t"], poses["z"], t))
            yaw = float(interp(poses["t"], poses["yaw"], t))
            qj = remap_joints(interp(joints["t"], joints["q"], t))
            qw, qx, qy, qz = yaw_quat(yaw)
            data.qpos[0:7] = [x, y, z, qw, qx, qy, qz]
            data.qpos[7:19] = qj
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam_id)
            rgb = renderer.render()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            name = f"{i:05d}.jpg"
            cv2.imwrite(str(frames_dir / name), bgr)
            index_rows.append({"t": round(i / fps, 4), "unix": t, "file": name})
    finally:
        renderer.close()
    (frames_dir / "index.jsonl").write_text(
        "\n".join(json.dumps(row) for row in index_rows) + "\n"
    )
    return {
        "frames_dir": str(frames_dir),
        "frames": count,
        "fps": fps,
        "start": start,
        "end": end,
        "duration_s": round(end - start, 3),
        "index": index_rows,
        "width": WIDTH,
        "height": HEIGHT,
    }


def check_render_against_poses(
    frames_dir: Path,
    index_rows: list[dict[str, Any]],
    poses: dict[str, np.ndarray],
    placement: dict[str, Any],
    *,
    samples: int = 12,
) -> dict[str, Any]:
    if not index_rows:
        return {"ok": False, "reason": "no rendered frames", "checks": []}
    step = max(1, len(index_rows) // samples)
    checks = []
    for row in index_rows[::step]:
        image = cv2.imread(str(frames_dir / row["file"]))
        pose = (
            float(interp(poses["t"], poses["x"], row["unix"])),
            float(interp(poses["t"], poses["y"], row["unix"])),
        )
        cam = scale_placement(placement, image.shape[1], image.shape[0])
        guess = _project(pose[0], pose[1], 0.32, cam)
        pix = find_robot_pixel(image, guess)
        if pix is None:
            checks.append({"unix": row["unix"], "error_m": None, "reason": "robot not found"})
            continue
        seen = robot_world_from_pixel(pix[0], pix[1], placement, image.shape[1], image.shape[0])
        err = math.hypot(seen[0] - pose[0], seen[1] - pose[1])
        checks.append({"unix": row["unix"], "pose": pose, "seen": seen, "error_m": round(err, 4)})
    errors = [c["error_m"] for c in checks if c.get("error_m") is not None]
    ok = bool(errors) and max(errors) <= MAX_POSE_ERROR_M and len(errors) == len(checks)
    return {
        "ok": ok,
        "max_error_m": None if not errors else max(errors),
        "limit_m": MAX_POSE_ERROR_M,
        "checks": checks,
    }


def check_still_cloud_frame(
    *,
    poses: dict[str, np.ndarray],
    cloud_dir: Path,
    render_dir: Path,
    render_index: list[dict[str, Any]],
    placement: dict[str, Any],
) -> dict[str, Any]:
    windows = standstill_windows(poses, 3.0)
    if not windows:
        return {"ok": False, "reason": "no standstill of at least 3 s"}
    index_path = cloud_dir / "index.jsonl"
    if not index_path.exists():
        return {"ok": False, "reason": "no cloud frames"}
    cloud_rows = [json.loads(line) for line in index_path.read_text().splitlines() if line.strip()]
    chosen = None
    window = None
    for candidate in sorted(windows, key=lambda row: -row["duration_s"]):
        mid = 0.5 * (candidate["start"] + candidate["end"])
        # Cloud frames arrive about 1 s late, so stay inside the standstill.
        inside = [
            row
            for row in cloud_rows
            if candidate["start"] + 1.2 <= _unix(row["utc"]) <= candidate["end"]
        ]
        if not inside:
            continue
        chosen = min(inside, key=lambda row: abs(_unix(row["utc"]) - mid))
        window = candidate
        break
    if chosen is None or window is None:
        return {"ok": False, "reason": "no cloud frame during a 3 s standstill"}
    cloud_unix = _unix(chosen["utc"])
    cloud = cv2.imread(str(cloud_dir / chosen["file"]))
    render_row = min(render_index, key=lambda row: abs(row["unix"] - cloud_unix))
    rendered = cv2.imread(str(render_dir / render_row["file"]))
    pose = (
        float(interp(poses["t"], poses["x"], cloud_unix)),
        float(interp(poses["t"], poses["y"], cloud_unix)),
    )
    cloud_cam = scale_placement(placement, cloud.shape[1], cloud.shape[0])
    render_cam = scale_placement(placement, rendered.shape[1], rendered.shape[0])
    cloud_guess = _project(pose[0], pose[1], 0.32, cloud_cam)
    render_guess = _project(pose[0], pose[1], 0.32, render_cam)
    cloud_pix = find_robot_pixel(cloud, cloud_guess)
    render_pix = find_robot_pixel(rendered, render_guess)
    cloud_err = None
    render_err = None
    if cloud_pix is not None:
        seen = robot_world_from_pixel(
            cloud_pix[0], cloud_pix[1], placement, cloud.shape[1], cloud.shape[0]
        )
        cloud_err = math.hypot(seen[0] - pose[0], seen[1] - pose[1])
    if render_pix is not None:
        seen = robot_world_from_pixel(
            render_pix[0], render_pix[1], placement, rendered.shape[1], rendered.shape[0]
        )
        render_err = math.hypot(seen[0] - pose[0], seen[1] - pose[1])
    resized = cv2.resize(rendered, (cloud.shape[1], cloud.shape[0]), interpolation=cv2.INTER_AREA)
    mean_abs = float(np.mean(np.abs(resized.astype(np.float32) - cloud.astype(np.float32))))
    ok = (
        cloud_err is not None
        and render_err is not None
        and render_err <= MAX_POSE_ERROR_M
        and cloud_err <= 0.20
    )
    return {
        "ok": ok,
        "standstill": window,
        "cloud_file": chosen["file"],
        "cloud_unix": cloud_unix,
        "pose": pose,
        "cloud_error_m": None if cloud_err is None else round(cloud_err, 4),
        "render_error_m": None if render_err is None else round(render_err, 4),
        "mean_abs_diff": round(mean_abs, 2),
    }


def prepare_placement(hall_file: str | Path) -> dict[str, Any]:
    return place_overhead_camera(hall_file, width=WIDTH, height=HEIGHT)
