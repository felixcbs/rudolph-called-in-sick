"""Real present-finder service. Same HTTP contract as the mock."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from dotenv import load_dotenv

from finder.api import create_app, require_real_service_token
from finder.chat_session import ChatSession
from finder.config import load_expected_items, load_search_points
from finder.control_log import ControlLog
from finder.mission import MissionRuntime, attach_mission_fields
from finder.navigation import PASSAGE_A, PASSAGE_B
from finder.planner import LlmPlanner
from finder.plant_live import LivePlantRobot
from finder.plant_mission import PlantMissionRuntime, plant_store
from finder.plant_planner import LlmHintModel
from finder.plant_replay import ReplayPlantRobot
from finder.plant_vision import LookResult, PlantVlmVision, SceneResult
from finder.profile import NORTH_POLE_PLANT, current_profile
from finder.robot import SCENE, RealRobot
from finder.store import MissionRecord, MissionStore
from finder.vision import VlmVision

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORDER = ["tree", "sofa", "fireplace"]
IDLE_STOP_S = 600.0
SIM_DURATION_S = 1200.0
LOOP_CHECK_S = 0.1
PREVIEW_PAUSE_S = 0.5
LIVE_MAX_AGE_S = 5.0
LOOP_DELAY_LOG_S = 0.5


class ServiceRuntime:
    def __init__(self) -> None:
        load_dotenv(ROOT / ".env")
        require_real_service_token()
        self.profile = current_profile()
        run_name = "plant" if self.profile == NORTH_POLE_PLANT else "m4"
        self.run_dir = ROOT / "runs" / run_name / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.log = ControlLog(self.run_dir)
        duration_default = 900.0 if self.profile == NORTH_POLE_PLANT else SIM_DURATION_S
        if self.profile == NORTH_POLE_PLANT:
            if os.environ.get("FINDER_REPLAY", "").strip() == "1":
                self.robot = ReplayPlantRobot(log=self.log)
            else:
                self.robot = LivePlantRobot(
                    duration_s=_float_env("FINDER_SIM_DURATION", duration_default),
                    log=self.log,
                )
            photos = self.run_dir / "photos"
            photos.mkdir(parents=True, exist_ok=True)
            if hasattr(self.robot, "output_photo_dir"):
                self.robot.output_photo_dir = photos
            else:
                self.robot.photo_dir = photos
            self.robot.pose_log_path = self.run_dir / "poses.jsonl"
            self.vision_rows: list[dict[str, Any]] = []
            self.hint_model = LlmHintModel()
            self.store = plant_store()
            self._event_log_path = self.run_dir / "events.jsonl"
            self._event_log_path.write_text("")
            original_append = self.store.append_event

            async def _append_and_write(record, event_type, payload):
                event = await original_append(record, event_type, payload)
                row = event.model_dump() if hasattr(event, "model_dump") else event
                with self._event_log_path.open("a") as handle:
                    handle.write(json.dumps(row, default=str) + "\n")
                return event

            self.store.append_event = _append_and_write  # type: ignore[method-assign]
            vision = _LoggingPlantVision(PlantVlmVision(), self.vision_rows, self.robot)
            self.mission = PlantMissionRuntime(
                self.store,
                self.robot,
                vision,
                self.hint_model,
            )
            self.chat = ChatSession(
                self.store,
                self.robot,
                vision,
                log_path=self.run_dir / "agent_runs.jsonl",
                live_frame=self.live_frame,
            )
        else:
            self.chat = None
            self.robot = RealRobot(
                duration_s=_float_env("FINDER_SIM_DURATION", duration_default),
                log=self.log,
            )
            self.store = MissionStore(
                search_points=load_search_points(),
                expected_items=load_expected_items(),
                default_route=list(DEFAULT_ORDER),
            )
            self.mission = MissionRuntime(
                self.store,
                self.robot,
                VlmVision(),
                LlmPlanner(),
                photos_root=ROOT / "runs",
            )
        self.idle_stop_s = _float_env("FINDER_IDLE_STOP_S", IDLE_STOP_S)
        self.active_missions = 0
        self.last_mission_end = asyncio.get_event_loop().time() if _loop_running() else 0.0
        self._prepare_task: asyncio.Task[None] | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._delay_task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._preview_task: asyncio.Task[None] | None = None
        self._prepare_lock = asyncio.Lock()
        self._mission_lock = asyncio.Lock()
        self._closing = False
        self._preparing = False
        self._preview_stop = False
        self._preview_jpeg: bytes | None = None
        self._preview_frame: Any = None
        self._preview_at = 0.0

    def health_state(self) -> str:
        if self._closing:
            return "stopped"
        if self._busy():
            return "busy"
        prepare_running = self._prepare_task is not None and not self._prepare_task.done()
        if self._preparing or prepare_running:
            return "preparing"
        if self.robot.ready:
            return "ready"
        return "stopped"

    def simulation_state(self) -> dict[str, Any]:
        robot = self.robot
        running = False
        remaining = None
        checker = getattr(robot, "simulation_running", None)
        if callable(checker):
            running = bool(checker())
        leftover = getattr(robot, "remaining_simulation_s", None)
        if callable(leftover):
            remaining = leftover()
        return {"running": running, "remaining_s": remaining}

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self.last_mission_end = self._loop.time()
        self._delay_task = asyncio.create_task(self._watch_loop_delay())
        await self._prepare_robot()
        self._idle_task = asyncio.create_task(self._idle_watch())

    async def stop(self) -> None:
        self._closing = True
        self._stop_preview()
        if self._idle_task is not None:
            self._idle_task.cancel()
        if self._prepare_task is not None:
            self._prepare_task.cancel()
        if self._delay_task is not None:
            self._delay_task.cancel()
        if self.chat is not None:
            await self.chat.close()
            self._write_vision_log()
        await asyncio.to_thread(self._close_robot)

    def _busy(self) -> bool:
        return self.active_missions > 0 or (self.chat is not None and self.chat.busy())

    async def _watch_loop_delay(self) -> None:
        """Nothing may block the event loop. If something does, the log shows when."""
        loop = asyncio.get_running_loop()
        while True:
            before = loop.time()
            await asyncio.sleep(LOOP_CHECK_S)
            delay = loop.time() - before - LOOP_CHECK_S
            if delay > LOOP_DELAY_LOG_S:
                print(f"EVENT LOOP BLOCKED for {delay:.2f} s", flush=True)

    async def handle_chat(self, text: str) -> dict[str, Any]:
        if self.chat is None:
            return {"ok": False, "detail": "chat is not ready"}
        if not self.robot.ready and (self._prepare_task is None or self._prepare_task.done()):
            self._prepare_task = asyncio.create_task(self._prepare_for_chat())
        return await self.chat.handle(text)

    async def _prepare_for_chat(self) -> None:
        try:
            await self._prepare_robot()
        except Exception as exc:
            print(f"robot start failed: {type(exc).__name__}: {exc}", flush=True)
            if self.chat is not None:
                self.chat.post("failure", [f"the robot could not be started: {type(exc).__name__}"])

    def session_info(self) -> dict[str, Any]:
        mission_id = None if self.chat is None else self.chat.current_mission_id()
        return {"mission_id": mission_id}

    async def start_mission(self, record: MissionRecord) -> None:
        if self.profile != NORTH_POLE_PLANT:
            attach_mission_fields(record)
        if self.chat is not None:
            await self.chat.release_robot()
        self.active_missions += 1
        self._stop_preview()
        try:
            async with self._mission_lock:
                log_start = len(self.log.rows)
                if self.profile == NORTH_POLE_PLANT:
                    self.vision_rows.clear()
                if os.environ.get("FINDER_REPLAY", "").strip() == "1":
                    self.robot.ready = False
                    self.mission.ready = False
                if not self.robot.ready:
                    await self._prepare_robot()
                await self.mission.run(record)
                if (
                    self.profile != NORTH_POLE_PLANT
                    and self.robot.ready
                    and record.outcome != "failed"
                ):
                    await asyncio.to_thread(self.robot.return_to_start)
                if self.profile != NORTH_POLE_PLANT:
                    mission_plot = self.log.plot(
                        [
                            SCENE["tree"]["xy"],
                            SCENE["sofa"]["xy"],
                            PASSAGE_A,
                            PASSAGE_B,
                            SCENE["fireplace"]["xy"],
                        ],
                        rows=self.log.rows[log_start:],
                        path=self.run_dir / f"{record.mission_id}_path.png",
                    )
                    print(f"plot: {mission_plot}", flush=True)
                    print(
                        f"timings: {self.mission.timings.get(record.mission_id)}",
                        flush=True,
                    )
        finally:
            if self.profile == NORTH_POLE_PLANT:
                self._write_vision_log()
                self._write_hint_log()
            self.active_missions -= 1
            self.last_mission_end = asyncio.get_running_loop().time()
            if self.profile == NORTH_POLE_PLANT:
                await asyncio.to_thread(self._close_robot)
                self.mission.ready = False

    def _write_vision_log(self) -> None:
        path = self.run_dir / "vision.jsonl"
        with path.open("w") as handle:
            for row in self.vision_rows:
                handle.write(json.dumps(row) + "\n")

    def _write_hint_log(self) -> None:
        path = self.run_dir / "hint.jsonl"
        rows = list(getattr(self.hint_model, "call_log", []))
        with path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    def halt(self, record: MissionRecord) -> None:
        if record.chat_session and self.chat is not None and self._loop is not None:
            asyncio.run_coroutine_threadsafe(self.chat.stop(), self._loop)
            return
        if hasattr(self.robot, "set_interrupt"):
            self.robot.set_interrupt(True)
        self.robot.stop()

    def cancel(self, _record: MissionRecord) -> None:
        if hasattr(self.robot, "set_interrupt"):
            self.robot.set_interrupt(True)
        self.robot.stop()

    async def _prepare_robot(self) -> None:
        async with self._prepare_lock:
            if self.robot.ready:
                self.mission.ready = True
                return
            self._preparing = True
            self.mission.ready = False
            try:
                await asyncio.to_thread(self.robot.prepare)
                self.mission.ready = True
                ready_s = getattr(self.robot, "nav_ready_s", None)
                if ready_s is not None:
                    print(f"navigation ready in {ready_s:.2f} s", flush=True)
                print("robot ready", flush=True)
                self._start_preview()
                if self.chat is not None:
                    await self.chat.robot_ready()
            except Exception:
                await asyncio.to_thread(self._close_robot)
                raise
            finally:
                self._preparing = False

    async def _idle_watch(self) -> None:
        while not self._closing:
            await asyncio.sleep(1.0)
            if self._busy():
                self.last_mission_end = asyncio.get_running_loop().time()
                continue
            idle_for = asyncio.get_running_loop().time() - self.last_mission_end
            if self.robot.ready and idle_for >= self.idle_stop_s:
                print("idle timeout; stopping simulation", flush=True)
                self._stop_preview()
                await asyncio.to_thread(self._close_robot)
                self.mission.ready = False
                self._preview_jpeg = None
                self._preview_jpeg = None

    def camera_jpeg(self) -> bytes:
        data = self._preview_jpeg
        if not data or time.monotonic() - self._preview_at > LIVE_MAX_AGE_S:
            raise RuntimeError("camera is not ready")
        return data

    def live_frame(self) -> Any:
        """The newest picture of the preview, None when it is too old. Never waits."""
        if time.monotonic() - self._preview_at > LIVE_MAX_AGE_S:
            return None
        return self._preview_frame

    def _fetch_preview_jpeg(self) -> bytes | None:
        from finder.vision import encode_jpeg

        preview = getattr(self.robot, "preview", None)
        if self._preview_stop or self.active_missions or not self.robot.ready:
            return None
        if not callable(preview):
            return None
        frame = preview()
        self._preview_frame, self._preview_at = frame, time.monotonic()
        return encode_jpeg(frame)

    async def _preview_loop(self) -> None:
        """Runs all the time, also while the robot walks. Only the old mission route pauses it."""
        while not self._closing and not self._preview_stop:
            if self.robot.ready and not self.active_missions:
                try:
                    jpeg = await asyncio.to_thread(self._fetch_preview_jpeg)
                except Exception:
                    jpeg = None
                if jpeg:
                    self._preview_jpeg = jpeg
            await asyncio.sleep(PREVIEW_PAUSE_S)

    def _start_preview(self) -> None:
        if self._closing or self.active_missions:
            return
        self._preview_stop = False
        if self._preview_task is None or self._preview_task.done():
            self._preview_task = asyncio.create_task(self._preview_loop())

    def _stop_preview(self) -> None:
        self._preview_stop = True
        if self._preview_task is not None:
            self._preview_task.cancel()
            self._preview_task = None

    def _close_robot(self) -> None:
        try:
            self.robot.close()
        except Exception as exc:
            print(f"robot close failed: {type(exc).__name__}: {exc}", flush=True)


class _LoggingPlantVision:
    def __init__(
        self,
        vision: PlantVlmVision,
        rows: list[dict[str, Any]],
        robot: LivePlantRobot,
    ) -> None:
        self.vision = vision
        self.rows = rows
        self.robot = robot

    real_gateway = True

    async def describe_plant(self, image_bgr: np.ndarray):
        area = (self.robot.current or "unknown").replace(" ", "_")
        photo = f"{area}_{self.robot.captures}.jpg"
        before = len(self.vision.call_log)
        try:
            parsed, latency, raw = await self.vision.describe_plant_with_latency(image_bgr)
        except Exception as exc:
            calls = self.vision.call_log[before:]
            last = calls[-1] if calls else {}
            self.rows.append(
                {
                    "photo": photo,
                    "prompt_version": "plant-v3",
                    "model": self.vision.model,
                    "raw": getattr(exc, "raw", None),
                    "evaluation": None,
                    "latency_s": last.get("latency_s"),
                    "start": last.get("start"),
                    "end": last.get("end"),
                    "http_status": last.get("http_status"),
                    "exception": f"{type(exc).__name__}: {str(exc)[:200]}",
                    "timeout": bool(last.get("timeout")),
                    "retry": bool(last.get("retry")),
                    "ok": False,
                    "calls": calls,
                }
            )
            raise
        calls = self.vision.call_log[before:]
        last = calls[-1] if calls else {}
        self.rows.append(
            {
                "photo": photo,
                "prompt_version": "plant-v3",
                "model": self.vision.model,
                "raw": raw,
                "evaluation": [obj.model_dump() for obj in parsed.objects],
                "latency_s": latency,
                "start": last.get("start"),
                "end": last.get("end"),
                "http_status": last.get("http_status", 200),
                "exception": None,
                "timeout": False,
                "retry": bool(last.get("retry")),
                "ok": True,
                "calls": calls,
            }
        )
        return parsed

    async def describe_scene(self, image_bgr: np.ndarray, target: str = "") -> SceneResult:
        area = (self.robot.current or "unknown").replace(" ", "_")
        before = len(self.vision.call_log)
        row: dict[str, Any] = {
            "photo": f"{area}_{self.robot.captures}_scene.jpg",
            "prompt_version": "plant-scene",
            "model": self.vision.model,
            "request": target,
            "ok": False,
        }
        try:
            parsed, row["latency_s"], row["raw"] = await self.vision.describe_scene_with_latency(
                image_bgr, target
            )
            row["evaluation"] = parsed.model_dump()
            row["ok"] = True
            return parsed
        except Exception as exc:
            row["raw"] = getattr(exc, "raw", None)
            row["exception"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            raise
        finally:
            row["calls"] = self.vision.call_log[before:]
            self.rows.append(row)

    async def look(
        self,
        image_bgr: np.ndarray,
        request: str,
        *,
        closeup: bool = False,
    ) -> LookResult:
        area = (self.robot.current or "unknown").replace(" ", "_")
        suffix = "closeup" if closeup else "look"
        photo = f"{area}_{self.robot.captures}_{suffix}.jpg"
        before = len(self.vision.call_log)
        try:
            parsed, latency, raw = await self.vision.look_with_latency(
                image_bgr, request, closeup=closeup
            )
        except Exception as exc:
            calls = self.vision.call_log[before:]
            last = calls[-1] if calls else {}
            self.rows.append(
                {
                    "photo": photo,
                    "prompt_version": "plant-look",
                    "model": self.vision.model,
                    "raw": getattr(exc, "raw", None),
                    "evaluation": None,
                    "latency_s": last.get("latency_s"),
                    "start": last.get("start"),
                    "end": last.get("end"),
                    "http_status": last.get("http_status"),
                    "exception": f"{type(exc).__name__}: {str(exc)[:200]}",
                    "timeout": bool(last.get("timeout")),
                    "retry": bool(last.get("retry")),
                    "ok": False,
                    "calls": calls,
                    "request": request,
                }
            )
            raise
        calls = self.vision.call_log[before:]
        last = calls[-1] if calls else {}
        self.rows.append(
            {
                "photo": photo,
                "prompt_version": "plant-look",
                "model": self.vision.model,
                "raw": raw,
                "evaluation": parsed.model_dump(),
                "latency_s": latency,
                "start": last.get("start"),
                "end": last.get("end"),
                "http_status": last.get("http_status", 200),
                "exception": None,
                "timeout": False,
                "retry": bool(last.get("retry")),
                "ok": True,
                "calls": calls,
                "request": request,
            }
        )
        return parsed

    async def describe_closeup(self, image_bgr: np.ndarray):
        area = (self.robot.current or "unknown").replace(" ", "_")
        photo = f"{area}_{self.robot.captures}_closeup.jpg"
        before = len(self.vision.call_log)
        try:
            parsed, latency, raw = await self.vision.describe_closeup_with_latency(image_bgr)
        except Exception as exc:
            calls = self.vision.call_log[before:]
            last = calls[-1] if calls else {}
            self.rows.append(
                {
                    "photo": photo,
                    "prompt_version": "plant-v3-closeup",
                    "model": self.vision.model,
                    "raw": getattr(exc, "raw", None),
                    "evaluation": None,
                    "latency_s": last.get("latency_s"),
                    "start": last.get("start"),
                    "end": last.get("end"),
                    "http_status": last.get("http_status"),
                    "exception": f"{type(exc).__name__}: {str(exc)[:200]}",
                    "timeout": bool(last.get("timeout")),
                    "retry": bool(last.get("retry")),
                    "ok": False,
                    "calls": calls,
                }
            )
            raise
        calls = self.vision.call_log[before:]
        last = calls[-1] if calls else {}
        self.rows.append(
            {
                "photo": photo,
                "prompt_version": "plant-v3-closeup",
                "model": self.vision.model,
                "raw": raw,
                "evaluation": [obj.model_dump() for obj in parsed.objects],
                "latency_s": latency,
                "start": last.get("start"),
                "end": last.get("end"),
                "http_status": last.get("http_status", 200),
                "exception": None,
                "timeout": False,
                "retry": bool(last.get("retry")),
                "ok": True,
                "calls": calls,
            }
        )
        return parsed


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _loop_running() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


runtime = ServiceRuntime()


@asynccontextmanager
async def lifespan(_app: Any) -> AsyncIterator[None]:
    await runtime.start()
    try:
        yield
    finally:
        await runtime.stop()


app = create_app(
    store=runtime.store,
    start_mission=runtime.start_mission,
    title="Present finder",
    on_halt=runtime.halt,
    on_cancel=runtime.cancel,
    lifespan=lifespan,
    health_state=runtime.health_state,
    simulation_state=runtime.simulation_state,
    camera_frame=runtime.camera_jpeg,
    on_chat=runtime.handle_chat,
    session_info=runtime.session_info,
)


async def check_vlm() -> None:
    from finder.gateway_dns import warm_from_url

    warm_from_url(os.environ.get("VLM_BASE_URL", ""))
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :] = (40, 80, 120)
    if current_profile() == NORTH_POLE_PLANT:
        await PlantVlmVision().describe_plant(image)
    else:
        await VlmVision().describe(image)
    print("vlm check passed", flush=True)


def main() -> None:
    load_dotenv(ROOT / ".env")
    require_real_service_token()
    from finder.gateway_dns import install

    install()
    asyncio.run(check_vlm())
    host = os.environ.get("FINDER_HOST", "127.0.0.1")
    port = int(os.environ.get("FINDER_PORT", "8000"))
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        reload=False,
        log_config={
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "format": "%(asctime)s %(levelname)s %(message)s",
                    "datefmt": "%Y-%m-%d %H:%M:%S",
                },
                "access": {
                    "format": "%(asctime)s %(levelname)s %(message)s",
                    "datefmt": "%Y-%m-%d %H:%M:%S",
                },
            },
            "handlers": {
                "default": {
                    "class": "logging.StreamHandler",
                    "formatter": "default",
                    "stream": "ext://sys.stderr",
                },
                "access": {
                    "class": "logging.StreamHandler",
                    "formatter": "access",
                    "stream": "ext://sys.stdout",
                },
            },
            "loggers": {
                "uvicorn": {"handlers": ["default"], "level": "INFO"},
                "uvicorn.error": {"handlers": ["default"], "level": "INFO"},
                "uvicorn.access": {"handlers": ["access"], "level": "INFO", "propagate": False},
            },
        },
    )
    server = uvicorn.Server(config)

    def _stop(_signum: int, _frame: Any) -> None:
        server.should_exit = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    try:
        server.run()
    finally:
        runtime._close_robot()


if __name__ == "__main__":
    main()
