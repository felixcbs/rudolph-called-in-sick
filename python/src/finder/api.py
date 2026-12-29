"""FastAPI service for the BTP app: REST, commands, photos, and SSE."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from finder.events import (
    ChatMessagePayload,
    CommandRequest,
    CommandResponse,
    CreateMissionRequest,
    CreateMissionResponse,
    MissionStartedPayload,
    MissionState,
)
from finder.store import MissionRecord, MissionStore

PAGE_PATH = Path(__file__).with_name("local_page.html")
FAVICON_PATH = Path(__file__).resolve().parents[2] / "docs" / "images" / "icon.svg"

bearer = HTTPBearer(auto_error=False)
MissionStarter = Callable[[MissionRecord], Any]
HealthState = Callable[[], str]


DEV_TOKEN = "local-dev-token"


def api_token() -> str:
    return os.environ.get("FINDER_API_TOKEN", "").strip() or DEV_TOKEN


def require_real_service_token() -> str:
    token = os.environ.get("FINDER_API_TOKEN", "").strip()
    if not token or token == DEV_TOKEN:
        raise RuntimeError(
            "FINDER_API_TOKEN must be set to a non-development token for the real service"
        )
    return token


def allowed_origins() -> list[str]:
    raw = os.environ.get("FINDER_ALLOWED_ORIGINS", "").strip()
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    if any(item == "*" for item in origins):
        raise RuntimeError("FINDER_ALLOWED_ORIGINS must not contain a wildcard")
    return origins


def heartbeat_s() -> float:
    raw = os.environ.get("FINDER_HEARTBEAT_S", "").strip()
    return float(raw) if raw else 15.0


def require_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> None:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Missing bearer token")
    if credentials.credentials != api_token():
        raise HTTPException(status_code=401, detail="Invalid bearer token")


def create_app(
    *,
    store: MissionStore | None = None,
    start_mission: MissionStarter | None = None,
    title: str = "Present finder",
    on_halt: Callable[[MissionRecord], Any] | None = None,
    on_cancel: Callable[[MissionRecord], Any] | None = None,
    lifespan: Any = None,
    health_state: HealthState | None = None,
    simulation_state: Callable[[], dict[str, Any]] | None = None,
    camera_frame: Callable[[], bytes] | None = None,
    on_chat: Callable[[str], Any] | None = None,
    session_info: Callable[[], dict[str, Any]] | None = None,
) -> FastAPI:
    mission_store = store or MissionStore()
    app = FastAPI(title=title, version="0.1.0", lifespan=lifespan)
    app.state.store = mission_store
    app.state.tasks = set()
    app.state.on_halt = on_halt
    app.state.on_cancel = on_cancel
    origins = allowed_origins()
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "Last-Event-ID"],
        )

    async def default_start(record: MissionRecord) -> None:
        record.status = "preparing"
        await mission_store.append_event(
            record,
            "mission_started",
            MissionStartedPayload(
                expected_items=record.expected_items,
                search_points=record.search_points,
            ),
        )
        await mission_store.append_event(
            record,
            "chat_message",
            ChatMessagePayload(
                text="Stub mission: Cyberwave, vision, and navigation are not connected."
            ),
        )
        record.status = "completed"
        record.outcome = "completed"
        await mission_store.append_event(
            record,
            "mission_finished",
            {
                "summary": "Stub mission finished without robot or vision.",
                "outcome": "completed",
            },
        )

    starter = start_mission or default_start

    def get_record(mission_id: str) -> MissionRecord:
        record = mission_store.get(mission_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Unknown mission")
        return record

    @app.get("/", response_class=HTMLResponse)
    async def local_page() -> HTMLResponse:
        html = await asyncio.to_thread(PAGE_PATH.read_text)
        return HTMLResponse(html)

    @app.get("/favicon.svg")
    @app.get("/favicon.ico")
    async def favicon() -> FileResponse:
        return FileResponse(FAVICON_PATH, media_type="image/svg+xml")

    @app.get("/map")
    async def default_map() -> Response:
        def render() -> bytes:
            from finder.hall_map import start_heading_deg, start_xy
            from finder.plant_map import render_search_map

            start = start_xy()
            return render_search_map(
                planned=[],
                path_points=[],
                driven=[],
                findings=[],
                pose={"x": start[0], "y": start[1], "yaw_deg": start_heading_deg()},
                visits=[],
                current=None,
                next_area=None,
                empty=[],
                similar=[],
                found=[],
                not_checked=[],
                not_needed=[],
                finding_areas=[],
                show_states=False,
            )

        image = await asyncio.to_thread(render)
        return Response(content=image, media_type="image/jpeg")

    @app.get("/local-session")
    async def local_session(request: Request) -> dict[str, str]:
        host = request.client.host if request.client else ""
        if host not in {"127.0.0.1", "::1", "localhost"}:
            raise HTTPException(status_code=403, detail="local page only")
        return {"token": api_token()}

    @app.get("/camera")
    async def camera() -> Response:
        if camera_frame is None:
            raise HTTPException(status_code=503, detail="camera is not ready")
        try:
            data = await asyncio.to_thread(camera_frame)
        except Exception as exc:
            raise HTTPException(status_code=503, detail="camera is not ready") from exc
        if not data:
            raise HTTPException(status_code=503, detail="camera is not ready")
        return Response(content=data, media_type="image/jpeg")

    @app.get("/health")
    async def health() -> dict[str, str]:
        state = health_state() if health_state is not None else "ready"
        if state not in {"preparing", "ready", "busy", "stopped"}:
            state = "stopped"
        return {"state": state}

    @app.get("/simulation")
    async def simulation() -> dict[str, Any]:
        if simulation_state is None:
            return {"running": False, "remaining_s": None}
        return await asyncio.to_thread(simulation_state)

    @app.get("/session")
    async def session() -> dict[str, Any]:
        if session_info is None:
            return {"mission_id": None}
        return session_info()

    @app.post("/chat")
    async def chat(
        body: CreateMissionRequest,
        _: Annotated[None, Depends(require_token)],
    ) -> dict[str, Any]:
        if on_chat is None:
            raise HTTPException(status_code=503, detail="chat is not ready")
        try:
            result = on_chat(body.text)
            if asyncio.iscoroutine(result):
                result = await result
            return result
        except Exception as exc:
            return {
                "ok": True,
                "command": "error",
                "reply": f"The command failed: {type(exc).__name__}.",
            }

    @app.post("/missions", response_model=CreateMissionResponse)
    async def create_mission(
        body: CreateMissionRequest,
        _: Annotated[None, Depends(require_token)],
    ) -> CreateMissionResponse:
        if mission_store.active() is not None:
            raise HTTPException(
                status_code=409,
                detail="A mission is already running. Wait until it finishes.",
            )
        record = mission_store.create(body.text)
        task = asyncio.create_task(starter(record))
        app.state.tasks.add(task)
        task.add_done_callback(app.state.tasks.discard)
        return CreateMissionResponse(mission_id=record.mission_id)

    @app.get("/missions/{mission_id}", response_model=MissionState)
    async def get_mission(
        mission_id: str,
        _: Annotated[None, Depends(require_token)],
    ) -> MissionState:
        return get_record(mission_id).snapshot()

    @app.get("/missions/{mission_id}/events")
    async def stream_events(
        mission_id: str,
        request: Request,
        _: Annotated[None, Depends(require_token)],
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    ) -> StreamingResponse:
        record = get_record(mission_id)
        start_seq = 0
        if last_event_id:
            try:
                start_seq = int(last_event_id)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400, detail="Last-Event-ID must be an integer seq"
                ) from exc

        async def generate() -> AsyncIterator[str]:
            next_seq = start_seq
            heartbeat = heartbeat_s()
            idle_s = 0.0
            live_seen = 0
            while True:
                if await request.is_disconnected():
                    break
                if record.live is not None and record.live_version != live_seen:
                    live_seen = record.live_version
                    live = json.dumps(
                        {"seq": None, "type": "search_update", "payload": record.live},
                        separators=(",", ":"),
                    )
                    yield f"event: search_update\ndata: {live}\n\n"
                pending = [event for event in record.events if event.seq > next_seq]
                finished = record.outcome is not None
                if pending:
                    idle_s = 0.0
                    for event in pending:
                        next_seq = event.seq
                        payload = json.dumps(event.model_dump(), separators=(",", ":"))
                        yield f"id: {event.seq}\nevent: {event.type}\ndata: {payload}\n\n"
                    continue
                if finished:
                    break
                await asyncio.sleep(0.2)
                idle_s += 0.2
                if idle_s >= heartbeat:
                    idle_s = 0.0
                    yield ": heartbeat\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    @app.post("/missions/{mission_id}/commands", response_model=CommandResponse)
    async def post_command(
        mission_id: str,
        body: CommandRequest,
        _: Annotated[None, Depends(require_token)],
    ) -> CommandResponse:
        record = get_record(mission_id)
        if body.command_id in record.seen_commands:
            return CommandResponse(
                command_id=body.command_id,
                accepted=True,
                duplicate=True,
            )
        if body.type == "answer":
            question_id = str(body.payload.get("question_id") or "")
            if not question_id:
                raise HTTPException(status_code=400, detail="question_id is required")
            if question_id in record.answers:
                raise HTTPException(status_code=409, detail="Question already answered")
            pending = record.pending_question
            if pending is None or pending.question_id != question_id:
                raise HTTPException(status_code=409, detail="Unknown question")
        record.seen_commands[body.command_id] = body.model_dump()
        if body.type == "hint":
            text = str(body.payload.get("text") or "")
            record.hints.append(text)
        elif body.type == "answer":
            question_id = str(body.payload.get("question_id") or "")
            answer = str(body.payload.get("answer") or body.payload.get("text") or "")
            record.answers[question_id] = answer.strip().lower()
        elif body.type == "halt":
            record.halt_requested = True
            record.status = "halted"
            if on_halt is not None:
                await asyncio.to_thread(on_halt, record)
            await mission_store.append_event(
                record,
                "chat_message",
                ChatMessagePayload(text="Halt received. The robot stops immediately."),
            )
        elif body.type == "cancel":
            record.cancel_requested = True
            if on_cancel is not None:
                await asyncio.to_thread(on_cancel, record)
        async with record.condition:
            record.condition.notify_all()
        return CommandResponse(command_id=body.command_id, accepted=True, duplicate=False)

    @app.get("/missions/{mission_id}/photos/{photo_id}")
    async def get_photo(
        mission_id: str,
        photo_id: str,
        _: Annotated[None, Depends(require_token)],
    ) -> Response:
        record = get_record(mission_id)
        data = record.photos.get(photo_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Unknown photo")
        return Response(content=data, media_type="image/jpeg")

    return app


app = create_app()
