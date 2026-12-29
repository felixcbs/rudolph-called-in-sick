"""Nested demo: build a fresh environment, start the service, wait until it is ready."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from finder.hall_build import build_hall
from finder.hall_io import load_hall
from finder.scene_admin import client, load_ids
from finder.scene_ready import (
    POSE_WAIT_S,
    demo_environment_name,
    editor_link,
    require_scene_match,
    require_simulation_running,
    simulation_running,
    stop_and_confirm,
)

ROOT = Path(__file__).resolve().parents[1]
HALL = ROOT / "halls" / "nested.json"
PLACES = ROOT / "halls" / "demo_nested_places.json"
IDS_NAME = "demo_nested_ids.json"
IDS_FILE = ROOT / "runs" / "generated_halls" / IDS_NAME
PORT = int(os.environ.get("FINDER_PORT", "8000"))
DURATION_S = 900
TAKE_ROOT = ROOT / "runs" / "demo_takes"
READY_WAIT_S = 480.0


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def say(step: str) -> None:
    print(f"{now_text()} {step}", flush=True)


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def http_get(path: str, timeout: float = 20.0) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except Exception:
        return 0, b""


def log_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(errors="replace")


def first_pose_seen(text: str) -> bool:
    return "first pose after" in text


def camera_ready() -> bool:
    code, _body = http_get("/camera")
    return code == 200


def health_ready() -> bool:
    code, body = http_get("/health")
    return code == 200 and b'"ready"' in body


def stop_previous_demo() -> None:
    if not IDS_FILE.exists():
        return
    try:
        ids = load_ids(IDS_NAME)
    except Exception:
        return
    env_id = str(ids.get("environment_id") or "")
    if not env_id:
        return
    cw = client()
    if simulation_running(cw, env_id):
        stop_and_confirm(cw, env_id)


def build_fresh() -> dict:
    places = json.loads(PLACES.read_text())["objects"]
    name = demo_environment_name()
    say(f"build start {name}")
    started = time.monotonic()
    built = build_hall(
        HALL,
        name=name,
        seed=0,
        ids_name=IDS_NAME,
        places=places,
    )
    say(f"build done in {time.monotonic() - started:.1f} s")
    return built


def check_scene(built: dict) -> None:
    say("scene check start")
    started = time.monotonic()
    hall = load_hall(HALL)
    places = json.loads(PLACES.read_text())["objects"]
    result = require_scene_match(
        client(),
        str(built["environment_id"]),
        str(built["robot_twin_id"]),
        hall,
        places,
    )
    say(f"scene check passed in {time.monotonic() - started:.1f} s ({result['name']})")


def start_service(log_path: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["FINDER_PROFILE"] = "north-pole-plant"
    env["FINDER_PORT"] = str(PORT)
    env["FINDER_SIM_DURATION"] = str(DURATION_S)
    env["FINDER_IDLE_STOP_S"] = "1200"
    env["FINDER_HALL_FILE"] = str(HALL)
    env["FINDER_HALL_IDS"] = IDS_NAME
    env["FINDER_REPLAY"] = "0"
    env["FINDER_POSE_TIMEOUT_S"] = str(int(POSE_WAIT_S))
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("FINDER_APPROVAL_BY", None)
    handle = log_path.open("w")
    process = subprocess.Popen(
        [sys.executable, "-m", "finder.service"],
        cwd=str(ROOT),
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    process._log_handle = handle  # type: ignore[attr-defined]
    return process


def stop_service(process: subprocess.Popen | None) -> None:
    if process is None:
        return
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
    handle = getattr(process, "_log_handle", None)
    if handle is not None:
        handle.close()


def wait_for_simulation(process: subprocess.Popen, env_id: str, log_path: Path) -> None:
    deadline = time.monotonic() + 120.0
    cw = client()
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("service stopped before the simulation started")
        if simulation_running(cw, env_id):
            require_simulation_running(cw, env_id)
            say("simulation started")
            return
        time.sleep(1.0)
    text = log_text(log_path)
    if "No pose after" in text:
        raise TimeoutError("No pose after 90s")
    raise RuntimeError("Cyberwave did not report a running simulation in this environment")


def wait_for_pose(process: subprocess.Popen, log_path: Path) -> float:
    started = time.monotonic()
    while time.monotonic() - started < POSE_WAIT_S:
        if process.poll() is not None:
            text = log_text(log_path)
            if first_pose_seen(text):
                break
            raise TimeoutError("No pose after 90s")
        text = log_text(log_path)
        if first_pose_seen(text):
            for line in text.splitlines():
                if line.startswith("first pose after"):
                    say(line)
                    return time.monotonic() - started
        time.sleep(0.5)
    text = log_text(log_path)
    if first_pose_seen(text):
        for line in text.splitlines():
            if line.startswith("first pose after"):
                say(line)
                return time.monotonic() - started
    raise TimeoutError("No pose after 90s")


def wait_for_ready(process: subprocess.Popen, log_path: Path) -> None:
    deadline = time.monotonic() + READY_WAIT_S
    camera_said = False
    nav_said = False
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("service stopped before READY")
        text = log_text(log_path)
        if not camera_said and camera_ready():
            say("camera ready")
            camera_said = True
        if not nav_said and "navigation ready in" in text:
            for line in text.splitlines():
                if line.startswith("navigation ready in"):
                    say(line)
                    nav_said = True
                    break
        log_ready = "robot ready" in text
        if (log_ready or health_ready()) and (camera_said or camera_ready()):
            if not camera_said:
                say("camera ready")
            if not nav_said:
                say("navigation ready")
            return
        time.sleep(1.0)
    raise RuntimeError("Robot or camera was not ready")


def wait_after_ready(process: subprocess.Popen, log_path: Path) -> None:
    mission_seen = False
    finished_at = 0.0
    deadline = time.monotonic() + DURATION_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        text = log_text(log_path)
        if "mission_finished" in text or "Mission finished" in text or "Place changed" in text:
            mission_seen = True
        latest = sorted((ROOT / "runs" / "plant").glob("*/"), key=lambda path: path.stat().st_mtime)
        if latest:
            events = latest[-1] / "events.jsonl"
            if events.exists() and "mission_finished" in events.read_text(errors="replace"):
                if finished_at == 0.0:
                    finished_at = time.monotonic()
                elif time.monotonic() - finished_at >= 60.0:
                    break
        time.sleep(1.0)
    _ = mission_seen


def copy_run_files(take_dir: Path) -> None:
    latest = sorted((ROOT / "runs" / "plant").glob("*/"), key=lambda path: path.stat().st_mtime)
    if not latest:
        return
    run_dir = latest[-1]
    for name in ("poses.jsonl", "joints.parquet"):
        src = run_dir / name
        if src.exists():
            (take_dir / name).write_bytes(src.read_bytes())


def prepare_once(take_dir: Path) -> tuple[dict, subprocess.Popen, Path]:
    built = build_fresh()
    check_scene(built)
    log_path = take_dir / "service.log"
    process = start_service(log_path)
    try:
        wait_for_simulation(process, str(built["environment_id"]), log_path)
        wait_for_pose(process, log_path)
        wait_for_ready(process, log_path)
    except Exception:
        stop_service(process)
        env_id = str(built.get("environment_id") or "")
        if env_id:
            stop_and_confirm(client(), env_id)
        raise
    return built, process, log_path


def main() -> int:
    load_dotenv(ROOT / ".env")
    os.chdir(ROOT)
    TAKE_ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "generated_halls").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "plant").mkdir(parents=True, exist_ok=True)

    if port_in_use(PORT):
        say(f"port {PORT} is already in use")
        return 1

    stop_previous_demo()

    take_dir = TAKE_ROOT / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    take_dir.mkdir(parents=True, exist_ok=True)
    built: dict | None = None
    process: subprocess.Popen | None = None
    log_path = take_dir / "service.log"
    restarts = 0

    def cleanup(*_args: object) -> None:
        stop_service(process)
        env_id = ""
        if built is not None:
            env_id = str(built.get("environment_id") or "")
        elif IDS_FILE.exists():
            try:
                env_id = str(load_ids(IDS_NAME).get("environment_id") or "")
            except Exception:
                env_id = ""
        if env_id:
            try:
                stop_and_confirm(client(), env_id)
                say("simulation stopped")
            except Exception as exc:
                print(f"Simulation did not stop: {exc}", file=sys.stderr, flush=True)
        copy_run_files(take_dir)

    signal.signal(signal.SIGINT, lambda *_: sys.exit(130))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    try:
        try:
            built, process, log_path = prepare_once(take_dir)
        except TimeoutError as exc:
            if "No pose after 90" not in str(exc):
                raise
            say("no pose after 90 s; building a fresh environment once")
            restarts = 1
            log_path = take_dir / "service_restart.log"
            built, process, log_path = prepare_once(take_dir)
        env = client().environments.get(str(built["environment_id"]))
        link = editor_link(client(), str(built["environment_id"]))
        subprocess.run(["open", f"http://127.0.0.1:{PORT}/"], check=False)
        say("READY")
        say(f"environment {env.name}")
        say(f"editor {link}")
        if restarts:
            say("restarted once after a missing pose")
        wait_after_ready(process, log_path)
        return 0
    except Exception as exc:
        say(f"error: {exc}")
        return 1
    finally:
        cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
