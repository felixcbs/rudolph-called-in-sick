"""Re-render the last overhead run from recorded poses and joints."""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pyarrow.parquet as pq

from finder.overhead_camera import _project, place_overhead_camera, scale_placement

ROOT = Path(__file__).resolve().parents[1]
CTRL = ROOT / "runs" / "plant" / "20261227T111838Z" / "control.csv"
PARQUET = next(
    (ROOT / "runs" / "generated_halls" / "part_a_recordings" / "robot").glob("*.parquet")
)
XML = ROOT / "runs" / "generated_halls" / "part_a_mujoco" / "scene" / "mujoco_scene.xml"
CLOUD = ROOT / "runs" / "generated_halls" / "part_a_run" / "overhead"
OUT = ROOT / "runs" / "generated_halls" / "part_a_rerender"
FPS = 30.0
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


def _unix(utc: str) -> float:
    return datetime.fromisoformat(utc.replace("Z", "+00:00")).timestamp()


def load_control() -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(CTRL.open()))
    return {
        "t": np.array([float(r["message_time_s"]) for r in rows]),
        "x": np.array([float(r["x"]) for r in rows]),
        "y": np.array([float(r["y"]) for r in rows]),
        "z": np.array([float(r["z"]) for r in rows]),
        "yaw": np.array([float(r["yaw_rad"]) for r in rows]),
        "command": [r["command"] for r in rows],
        "time_s": np.array([float(r["time_s"]) for r in rows]),
    }


def load_joints() -> dict[str, np.ndarray]:
    table = pq.read_table(PARQUET)
    obs = np.array(table.column("observation_state").to_pylist(), dtype=float)
    return {"t": np.array(table.column("timestamp").to_pylist(), dtype=float), "q": obs}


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
    order = [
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
    return np.array([by_name[name] for name in order], dtype=float)


def apply_camera(xml_path: Path, placement: dict) -> None:
    text = xml_path.read_text()
    if "<visual>" not in text:
        text = text.replace(
            "<compiler",
            '<visual>\n    <global offwidth="1920" offheight="1080"/>\n  </visual>\n  <compiler',
            1,
        )
    xml_path.write_text(text)
    # Camera pose is applied after load by editing the compiled model body.
    _ = placement


def robot_world_from_pixel(
    u: float, v: float, placement: dict, width: int, height: int, z: float = 0.32
) -> tuple[float, float]:
    cam = scale_placement(placement, width, height)
    # Inverse of looking straight down.
    cam_x = (u - cam["cx"]) / cam["fx"] * (cam["z"] - z)
    cam_y = (cam["cy"] - v) / cam["fy"] * (cam["z"] - z)
    if placement["long_axis"] == "x":
        return cam["x"] + cam_x, cam["y"] + cam_y
    return cam["x"] - cam_y, cam["y"] + cam_x


def find_robot_pixel(
    image: np.ndarray, guess: tuple[float, float] | None
) -> tuple[float, float] | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Robot is a small light shape on the dark floor.
    mask = cv2.inRange(gray, 90, 210)
    mask = cv2.medianBlur(mask, 5)
    num, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    best = None
    best_score = 1e9
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 8 or area > 180:
            continue
        cx, cy = cents[i]
        if guess is None:
            score = -area
        else:
            score = math.hypot(cx - guess[0], cy - guess[1])
        if score < best_score:
            best_score = score
            best = (float(cx), float(cy))
    if best is None:
        return None
    if guess is not None and best_score > 40:
        return None
    return best


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames_dir = OUT / "overhead"
    frames_dir.mkdir(exist_ok=True)
    control = load_control()
    joints = load_joints()
    placement = place_overhead_camera("halls/original.json", width=1920, height=1080)
    recorded = json.loads((ROOT / "runs" / "generated_halls" / "part_a_placement.json").read_text())

    first_walk = None
    later_stop = None
    for i, command in enumerate(control["command"]):
        if first_walk is None and (
            abs(control["y"][i] + 3.0126) > 0.05 or abs(control["x"][i]) > 0.05
        ):
            first_walk = i
        if first_walk is not None and command == "arrive" and control["time_s"][i] > 35:
            later_stop = i
            break
    align = {
        "first_walk": {
            "unix": float(control["t"][first_walk]),
            "time_s": float(control["time_s"][first_walk]),
            "xy": [float(control["x"][first_walk]), float(control["y"][first_walk])],
            "joint_sample_dt_s": float(
                np.min(np.abs(joints["t"] - control["t"][first_walk]))
            ),
        },
        "later_stop": {
            "unix": float(control["t"][later_stop]),
            "time_s": float(control["time_s"][later_stop]),
            "xy": [float(control["x"][later_stop]), float(control["y"][later_stop])],
            "joint_sample_dt_s": float(
                np.min(np.abs(joints["t"] - control["t"][later_stop]))
            ),
        },
        "control_unix": [float(control["t"][0]), float(control["t"][-1])],
        "parquet_unix": [float(joints["t"][0]), float(joints["t"][-1])],
    }

    apply_camera(XML, placement)
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    cam_name = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
        for i in range(model.ncam)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) or "").endswith(
            "color_camera"
        )
    ][0]
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    # Put the overhead camera at the placement from place_overhead_camera().
    body_id = model.cam_bodyid[cam_id]
    model.body_pos[body_id] = [placement["x"], placement["y"], placement["z"]]
    model.cam_fovy[cam_id] = placement["vfov_deg"]

    start = max(float(control["t"][0]), float(joints["t"][0]))
    end = min(float(control["t"][-1]), float(joints["t"][-1]))
    count = int(round((end - start) * FPS)) + 1
    renderer = mujoco.Renderer(model, height=1080, width=1920)
    index_rows = []
    for i in range(count):
        t = start + i / FPS
        x = float(interp(control["t"], control["x"], t))
        y = float(interp(control["t"], control["y"], t))
        z = float(interp(control["t"], control["z"], t))
        yaw = float(interp(control["t"], control["yaw"], t))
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
        index_rows.append({"t": round(i / FPS, 4), "unix": t, "file": name})
    renderer.close()
    (frames_dir / "index.jsonl").write_text(
        "\n".join(json.dumps(row) for row in index_rows) + "\n"
    )

    cloud_rows = [
        json.loads(line)
        for line in (CLOUD / "index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    checks = []
    want_unix = [
        align["first_walk"]["unix"] + 2.0,
        align["later_stop"]["unix"],
        align["later_stop"]["unix"] + 12.0,
        float(control["t"][0]) + 55.0,
        float(control["t"][-1]) - 8.0,
    ]
    for unix in want_unix:
        cloud = min(cloud_rows, key=lambda row: abs(_unix(row["utc"]) - unix))
        cloud_unix = _unix(cloud["utc"])
        image = cv2.imread(str(CLOUD / cloud["file"]))
        pose = (
            float(interp(control["t"], control["x"], cloud_unix)),
            float(interp(control["t"], control["y"], cloud_unix)),
        )
        cam = scale_placement(recorded, image.shape[1], image.shape[0])
        guess = _project(pose[0], pose[1], 0.32, cam)
        pix = find_robot_pixel(image, guess)
        if pix is None:
            checks.append(
                {
                    "unix": cloud_unix,
                    "file": cloud["file"],
                    "error_m": None,
                    "reason": "robot not found in cloud frame",
                    "pose": pose,
                }
            )
            continue
        seen = robot_world_from_pixel(
            pix[0], pix[1], recorded, image.shape[1], image.shape[0]
        )
        err = math.hypot(seen[0] - pose[0], seen[1] - pose[1])
        checks.append(
            {
                "unix": cloud_unix,
                "file": cloud["file"],
                "pose": pose,
                "seen": seen,
                "pixel": pix,
                "error_m": round(err, 3),
            }
        )

    # Also compare rendered robot pixels at the same unix times.
    render_checks = []
    for unix in want_unix:
        row = min(index_rows, key=lambda item: abs(item["unix"] - unix))
        image = cv2.imread(str(frames_dir / row["file"]))
        pose = (
            float(interp(control["t"], control["x"], row["unix"])),
            float(interp(control["t"], control["y"], row["unix"])),
        )
        cam = scale_placement(placement, 1920, 1080)
        guess = _project(pose[0], pose[1], 0.32, cam)
        pix = find_robot_pixel(image, guess)
        if pix is None:
            render_checks.append({"unix": row["unix"], "error_m": None})
            continue
        seen = robot_world_from_pixel(pix[0], pix[1], placement, 1920, 1080)
        err = math.hypot(seen[0] - pose[0], seen[1] - pose[1])
        render_checks.append(
            {
                "unix": row["unix"],
                "pose": pose,
                "seen": seen,
                "error_m": round(err, 3),
            }
        )

    errors = [c["error_m"] for c in checks if c.get("error_m") is not None]
    passed = bool(errors) and max(errors) <= 0.15 and len(errors) == 5
    summary = {
        "align": align,
        "placement": {
            "z": placement["z"],
            "vfov_deg": placement["vfov_deg"],
            "check": placement["check"],
        },
        "frames": count,
        "fps": FPS,
        "duration_s": round(end - start, 3),
        "cloud_checks": checks,
        "render_checks": render_checks,
        "max_cloud_error_m": None if not errors else max(errors),
        "passed": passed,
        "label": "re-rendered from recorded poses and joints",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        json.dumps({k: summary[k] for k in ("passed", "max_cloud_error_m", "frames", "duration_s")})
    )
    print("align", json.dumps(align))
    print("cloud", json.dumps(checks))


if __name__ == "__main__":
    main()
