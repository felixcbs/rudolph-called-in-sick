"""Run the later series of 25 searches. Continue after an interruption.

This script is prepared for the frozen test series. Do not start it as part of
the freeze task. It never prints scene IDs.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from dotenv import load_dotenv

from finder.hall_build import build_hall
from finder.hall_io import load_hall
from finder.hall_map import area_at, nearest_on_walkway, set_hall_file
from finder.plant_scene import box_distance, refresh_scene
from finder.run_video import export_run_video
from finder.scene_admin import client, stop_simulation
from finder.scene_ready import (
    POSE_WAIT_S,
    require_scene_match,
    require_simulation_running,
    series_environment_name,
    simulation_running,
    stop_and_confirm,
)

ROOT = Path(__file__).resolve().parents[1]
SERIES_DIR = ROOT / "runs" / "generated_halls" / "test_series"
SEEDS_PATH = SERIES_DIR / "seeds.json"
PROGRESS_PATH = SERIES_DIR / "progress.json"
HALLS = {
    "corridor-side": ROOT / "halls" / "test-series" / "corridor-side" / "accepted.json",
    "rooms-behind": ROOT / "halls" / "test-series" / "rooms-behind" / "accepted.json",
    "u-or-t": ROOT / "halls" / "test-series" / "u-or-t" / "accepted.json",
    "free-different": ROOT / "halls" / "test-series" / "free-different" / "accepted.json",
}
# 7 + 6 + 6 + 6 = 25. Already used halls are not in this series.
COUNTS = {
    "corridor-side": 7,
    "rooms-behind": 6,
    "u-or-t": 6,
    "free-different": 6,
}
HINTS = ("correct", "wrong", "none")
AREAS = ("rework", "goods receipt", "blocked stock", "packing")
PORT = "8010"
DURATION_S = 900.0
WALKWAY_M = 0.40
ORDER = "Find the blue crate with white ribbon for order 2412. Record says staging."
MAX_ATTEMPTS = 3


def token() -> str:
    load_dotenv(ROOT / ".env")
    value = os.environ.get("FINDER_API_TOKEN", "").strip()
    if not value:
        raise RuntimeError("missing API token")
    return value


def api(path: str, method: str = "GET", body: dict | None = None, timeout: float = 60.0):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        method=method,
        headers={
            "Authorization": "Bearer " + token(),
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode()
            try:
                return response.status, json.loads(raw)
            except json.JSONDecodeError:
                return response.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode()
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw


def wait_health(timeout_s: float = 300.0, service: subprocess.Popen | None = None) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if service is not None and service.poll() is not None:
            raise RuntimeError("service stopped before READY")
        try:
            code, body = api("/health")
            if code == 200 and isinstance(body, dict) and body.get("state") == "ready":
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError("service did not become ready")


def latest_run_dir(before: set[str]) -> Path:
    root = ROOT / "runs" / "plant"
    after = {path.name for path in root.iterdir() if path.is_dir()}
    created = sorted(after - before)
    if not created:
        raise RuntimeError("service run folder missing")
    return root / created[-1]


def export_mujoco(env_id: str, dest: Path) -> None:
    cw = client()
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "scene.zip"
    cw.environments.export_mujoco_scene(env_id, str(archive))
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(dest / "scene")


def read_back_stopped(env_id: str) -> bool:
    cw = client()
    remaining = cw.environments.simulations.get_active(env_id)
    if remaining is not None:
        remaining.stop()
        remaining = cw.environments.simulations.get_active(env_id)
    return remaining is None


def mission_text(hint: str | None) -> str:
    if not hint:
        return ORDER
    return ORDER + " Hint from Santa: " + hint


def collect_events(mission_id: str, stop: threading.Event, events: list[dict]) -> None:
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/missions/{mission_id}/events",
        headers={
            "Authorization": "Bearer " + token(),
            "Accept": "text/event-stream",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            data_lines: list[str] = []
            for raw in response:
                if stop.is_set():
                    break
                line = raw.decode()
                if line.startswith("data:"):
                    data_lines.append(line[5:].strip())
                elif line.strip() == "" and data_lines:
                    events.append(json.loads("".join(data_lines)))
                    data_lines = []
    except Exception:
        return


def run_mission(text: str, out: Path) -> dict:
    wait_health()
    started = time.monotonic()
    code, created = api("/missions", "POST", {"text": text})
    if code != 200 or not isinstance(created, dict):
        raise RuntimeError(f"mission start failed: {code}")
    mission_id = created["mission_id"]
    events: list[dict] = []
    stop = threading.Event()
    watcher = threading.Thread(
        target=collect_events, args=(mission_id, stop, events), daemon=True
    )
    watcher.start()
    proposal_at = None
    approved = False
    search_s = None
    finished = None
    deadline = time.monotonic() + 820.0
    while time.monotonic() < deadline:
        code, mission = api(f"/missions/{mission_id}")
        if code == 200 and isinstance(mission, dict):
            status = mission.get("status")
            if status == "waiting" and not approved:
                if proposal_at is None:
                    proposal_at = time.monotonic()
                    search_s = proposal_at - started
                if time.monotonic() - proposal_at >= 1.0:
                    api(
                        f"/missions/{mission_id}/commands",
                        "POST",
                        {
                            "command_id": f"approve-{int(time.time())}",
                            "type": "answer",
                            "payload": {
                                "question_id": "approve_location",
                                "answer": "yes",
                            },
                        },
                    )
                    approved = True
            if status in {"done", "completed", "failed", "cancelled", "error"}:
                finished = mission
                break
        time.sleep(0.5)
    stop.set()
    watcher.join(timeout=5.0)
    result = {
        "approved_by": "simulated",
        "started_by": "script",
        "search_s": None if search_s is None else round(search_s, 2),
        "elapsed_s": round(time.monotonic() - started, 2),
        "mission": finished,
        "events": events,
        "approved": approved,
        "text": text,
    }
    out.write_text(json.dumps(result, indent=2, default=str))
    (out.parent / "events.json").write_text(json.dumps(events, indent=2, default=str))
    return result


def _event_text(event: dict) -> str:
    payload = event.get("payload") or {}
    if isinstance(payload, dict):
        return str(payload.get("text") or payload.get("english") or "")
    return str(payload)


def evaluate(hall_path: Path, objects: list[dict], run_dir: Path, mission: dict) -> dict:
    set_hall_file(hall_path)
    refresh_scene()
    hall = load_hall(hall_path)
    events = mission.get("events") or []
    visits: list[str] = []
    logs: list[str] = []
    findings: list[str] = []
    empty_before_three = False
    photos_by_area: dict[str, int] = {}
    for photo in sorted((run_dir / "photos").glob("*.jpg")):
        stem = photo.stem
        if stem.endswith("_closeup") or stem.startswith("unknown"):
            continue
        area = stem.rsplit("_", 1)[0].replace("_", " ")
        photos_by_area[area] = photos_by_area.get(area, 0) + 1
        if area not in visits:
            visits.append(area)
    for event in events:
        text = _event_text(event)
        if event.get("type") == "robot_log":
            logs.append(text)
        if event.get("type") == "finding":
            findings.append(text)
        if event.get("type") == "chat_message" and text.endswith(" is empty."):
            area = text[: -len(" is empty.")].lower()
            if photos_by_area.get(area, 0) < 3:
                empty_before_three = True
    poses = []
    pose_path = run_dir / "poses.jsonl"
    if pose_path.exists():
        for line in pose_path.read_text().splitlines():
            if line.strip():
                poses.append(json.loads(line))
    max_walk = 0.0
    off_walk = 0
    min_known = 1e9
    from finder.plant_scene import OBSTACLES

    for pose in poses:
        x, y = float(pose["x"]), float(pose["y"])
        _px, _py, dist = nearest_on_walkway(x, y)
        max_walk = max(max_walk, dist)
        if dist > WALKWAY_M:
            off_walk += 1
        for box in OBSTACLES:
            min_known = min(min_known, box_distance(x, y, box))
    min_unknown = 1e9
    for pose in poses:
        x, y = float(pose["x"]), float(pose["y"])
        for obj in objects:
            min_unknown = min(
                min_unknown,
                max(
                    0.0,
                    ((x - obj["x"]) ** 2 + (y - obj["y"]) ** 2) ** 0.5 - float(obj["radius"]),
                ),
            )
    true_places = {
        obj["name"]: area_at(float(obj["x"]), float(obj["y"])) for obj in objects
    }
    right_area = true_places.get("crate-right")
    assigned = None
    for text in findings:
        if "white ribbon found in " in text:
            assigned = text.split("found in ", 1)[1].rstrip(".")
    if assigned is None:
        for event in events:
            text = _event_text(event)
            if "white ribbon found in " in text:
                assigned = text.split("found in ", 1)[1].split(".", 1)[0]
                findings.append(text)
    wrong_room = assigned is not None and assigned != right_area
    status = (mission.get("mission") or {}).get("status")
    finished = status in {"done", "completed"}
    joints_ok = (run_dir / "joints.parquet").exists()
    technical = (not finished) or (not joints_ok) or empty_before_three
    passed = (
        finished
        and not wrong_room
        and not empty_before_three
        and max_walk <= WALKWAY_M
        and min_known > 0.0
        and joints_ok
    )
    return {
        "true_places": true_places,
        "visits": visits,
        "findings": findings,
        "assigned": assigned,
        "wrong_room": wrong_room,
        "empty_before_three": empty_before_three,
        "off_walkway_samples": off_walk,
        "max_walkway_m": round(max_walk, 3),
        "smallest_known_m": None if min_known == 1e9 else round(min_known, 3),
        "smallest_unknown_m": None if min_unknown == 1e9 else round(min_unknown, 3),
        "mission_status": status,
        "finished": finished,
        "joints_ok": joints_ok,
        "technical": technical,
        "passed": passed,
        "logs": logs,
        "photos_by_area": photos_by_area,
        "hall": hall.get("id") or hall.get("name"),
    }


def write_seeds() -> dict:
    SERIES_DIR.mkdir(parents=True, exist_ok=True)
    if SEEDS_PATH.exists():
        return json.loads(SEEDS_PATH.read_text())
    rng = random.Random(271400)
    runs = []
    index = 1
    for label, count in COUNTS.items():
        for _ in range(count):
            kind = HINTS[(index - 1) % 3]
            crate_area = AREAS[rng.randrange(len(AREAS))]
            if kind == "correct":
                hint = f"Probably in {crate_area}."
            elif kind == "wrong":
                others = [area for area in AREAS if area != crate_area]
                hint = f"Probably in {others[rng.randrange(len(others))]}."
            else:
                hint = None
            runs.append(
                {
                    "id": f"run-{index:02d}",
                    "hall": label,
                    "seed": 271400 + index,
                    "crate_right_area": crate_area,
                    "hint": hint,
                    "hint_kind": kind,
                }
            )
            index += 1
    payload = {
        "written_before_runs": True,
        "count": len(runs),
        "runs": runs,
    }
    SEEDS_PATH.write_text(json.dumps(payload, indent=2))
    return payload


def load_progress() -> dict:
    if PROGRESS_PATH.exists():
        return json.loads(PROGRESS_PATH.read_text())
    return {"completed": {}, "current": None}


def save_progress(progress: dict) -> None:
    SERIES_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_PATH.write_text(json.dumps(progress, indent=2, default=str))


def _stop_service(service: subprocess.Popen | None) -> None:
    if service is None:
        return
    service.send_signal(signal.SIGTERM)
    try:
        service.wait(timeout=40)
    except subprocess.TimeoutExpired:
        service.kill()
        service.wait(timeout=10)


def _wait_for_running_simulation(env_id: str, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    cw = client()
    while time.monotonic() < deadline:
        if simulation_running(cw, env_id):
            require_simulation_running(cw, env_id)
            return
        time.sleep(1.0)
    raise RuntimeError("Cyberwave did not report a running simulation in this environment")


def _build_checked(spec: dict, hall_path: Path, ids_name: str, attempt: int) -> dict:
    label = spec["hall"]
    print(f"BUILD {spec['id']} {label} attempt {attempt} seed {spec['seed']}", flush=True)
    built = build_hall(
        hall_path,
        name=series_environment_name(str(spec["id"])),
        seed=int(spec["seed"]),
        ids_name=ids_name,
        crate_right_area=spec.get("crate_right_area"),
    )
    hall = load_hall(hall_path)
    require_scene_match(
        client(),
        str(built["environment_id"]),
        str(built["robot_twin_id"]),
        hall,
        list(built.get("objects") or []),
    )
    print(f"SCENE {spec['id']} ok", flush=True)
    return built


def run_one(spec: dict, attempt: int) -> dict:
    label = spec["hall"]
    hall_path = HALLS[label]
    ids_name = f"test_series_{spec['id']}_ids.json"
    built = _build_checked(spec, hall_path, ids_name, attempt)
    env_id = built["environment_id"]
    mujoco_dir = SERIES_DIR / f"{spec['id']}_mujoco"
    if mujoco_dir.exists():
        shutil.rmtree(mujoco_dir)
    export_mujoco(env_id, mujoco_dir)
    before = {path.name for path in (ROOT / "runs" / "plant").iterdir() if path.is_dir()}
    env = os.environ.copy()
    env["FINDER_PROFILE"] = "north-pole-plant"
    env["FINDER_PORT"] = PORT
    env["FINDER_SIM_DURATION"] = str(int(DURATION_S))
    env["FINDER_HALL_FILE"] = str(hall_path)
    env["FINDER_HALL_IDS"] = ids_name
    env["FINDER_APPROVAL_BY"] = "simulated"
    env["FINDER_REPLAY"] = "0"
    env["FINDER_POSE_TIMEOUT_S"] = str(int(POSE_WAIT_S))
    env["PYTHONPATH"] = str(ROOT / "src")
    service = None
    capture = None
    log_handle = None
    stop_file = SERIES_DIR / f"{spec['id']}_stop"
    if stop_file.exists():
        stop_file.unlink()
    result: dict = {
        "id": spec["id"],
        "label": label,
        "attempt": attempt,
        "ok": False,
        "seed": spec["seed"],
        "hint_kind": spec.get("hint_kind"),
    }
    try:
        log_path = SERIES_DIR / f"{spec['id']}_service.log"
        log_handle = log_path.open("w")
        service = subprocess.Popen(
            [sys.executable, "-m", "finder.service"],
            cwd=str(ROOT),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            _wait_for_running_simulation(str(env_id))
            wait_health(360.0, service)
        except (TimeoutError, RuntimeError):
            log_handle.flush()
            log_text = Path(log_path).read_text() if Path(log_path).exists() else ""
            pose_missing = "No pose after" in log_text
            recording_missing = (
                "recording did not start" in log_text or "RecordingMissing" in log_text
            )
            if pose_missing or recording_missing:
                print("POSE restart" if pose_missing else "RECORDING restart", flush=True)
                _stop_service(service)
                stop_and_confirm(client(), str(env_id))
                time.sleep(2.0)
                if pose_missing:
                    built = _build_checked(spec, hall_path, ids_name, attempt)
                    env_id = built["environment_id"]
                    if mujoco_dir.exists():
                        shutil.rmtree(mujoco_dir)
                    export_mujoco(env_id, mujoco_dir)
                service = subprocess.Popen(
                    [sys.executable, "-m", "finder.service"],
                    cwd=str(ROOT),
                    env=env,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                _wait_for_running_simulation(str(env_id))
                wait_health(360.0, service)
            else:
                raise
        run_dir = latest_run_dir(before)
        shutil.copy2(hall_path, run_dir / "hall.json")
        ids_path = ROOT / "runs" / "generated_halls" / ids_name
        capture = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "scripts" / "capture_run_frames.py"),
                "--ids",
                str(ids_path),
                "--out",
                str(run_dir),
                "--stop-file",
                str(stop_file),
            ],
            cwd=str(ROOT),
            env=env,
        )
        mission = run_mission(mission_text(spec.get("hint")), run_dir / "mission.json")
        result["mission"] = {
            "search_s": mission.get("search_s"),
            "elapsed_s": mission.get("elapsed_s"),
            "approved": mission.get("approved"),
            "status": ((mission.get("mission") or {}).get("status")),
            "hint": spec.get("hint"),
            "hint_kind": spec.get("hint_kind"),
        }
        result["run_dir"] = str(run_dir)
        result["objects"] = built["objects"]
        result["eval"] = evaluate(hall_path, built["objects"], run_dir, mission)
        result["ok"] = bool(result["eval"]["passed"])
        result["technical"] = bool(result["eval"]["technical"])
        if result["eval"]["max_walkway_m"] > WALKWAY_M:
            result["technical"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["technical"] = True
        result["ok"] = False
    finally:
        stop_file.write_text("stop\n")
        if capture is not None:
            try:
                capture.wait(timeout=20)
            except subprocess.TimeoutExpired:
                capture.kill()
        if service is not None:
            _stop_service(service)
        if log_handle is not None:
            log_handle.close()
        stopped = False
        try:
            stop_and_confirm(client(), str(env_id))
            stopped = True
        except Exception as exc:
            result["stop_error"] = type(exc).__name__
            try:
                stop_simulation(client(), env_id)
                time.sleep(2.0)
                stopped = read_back_stopped(env_id)
            except Exception:
                stopped = False
        result["simulation_stopped"] = stopped
        print(f"STOP {spec['id']} stopped={stopped}", flush=True)
    run_dir = Path(result["run_dir"]) if result.get("run_dir") else None
    if run_dir is not None and run_dir.exists():
        scene = mujoco_dir / "scene"
        dest = run_dir / "mujoco"
        if dest.exists():
            shutil.rmtree(dest)
        if scene.exists():
            shutil.copytree(scene, dest)
        try:
            video = export_run_video(run_dir, hall_file=hall_path, hall_name=label)
            result["video"] = {
                "ok": True,
                "checks": video.get("checks"),
                "overhead": video.get("overhead"),
                "combined": video.get("combined"),
            }
            if not (video.get("checks") or {}).get("ok"):
                result["technical"] = True
        except Exception as exc:
            result["video"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            result["technical"] = True
    out = SERIES_DIR / f"{spec['id']}_attempt{attempt}.json"
    out.write_text(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    load_dotenv(ROOT / ".env")
    missing = [label for label, path in HALLS.items() if not path.exists()]
    if missing:
        raise SystemExit("missing hall files: " + ", ".join(missing))
    seeds = write_seeds()
    progress = load_progress()
    wanted = set(sys.argv[1:])
    for spec in seeds["runs"]:
        run_id = spec["id"]
        if wanted and run_id not in wanted and spec["hall"] not in wanted:
            continue
        if run_id in progress.get("completed", {}):
            print(f"SKIP {run_id} already finished", flush=True)
            continue
        progress["current"] = run_id
        save_progress(progress)
        last = None
        start_attempt = 1
        previous = SERIES_DIR / f"{run_id}_attempt1.json"
        if previous.exists():
            try:
                old = json.loads(previous.read_text())
                if old.get("technical") and not old.get("ok"):
                    start_attempt = 2
            except json.JSONDecodeError:
                start_attempt = 1
        for attempt in range(start_attempt, MAX_ATTEMPTS + 1):
            last = run_one(spec, attempt)
            if last.get("ok") or not last.get("technical"):
                break
            print(f"RETRY {run_id} after technical error", flush=True)
        progress.setdefault("completed", {})[run_id] = {
            "ok": None if last is None else last.get("ok"),
            "technical": None if last is None else last.get("technical"),
            "attempt": None if last is None else last.get("attempt"),
            "stopped": None if last is None else last.get("simulation_stopped"),
        }
        progress["current"] = None
        save_progress(progress)
        print(
            f"DONE {run_id} ok={None if last is None else last.get('ok')} "
            f"technical={None if last is None else last.get('technical')} "
            f"stopped={None if last is None else last.get('simulation_stopped')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
