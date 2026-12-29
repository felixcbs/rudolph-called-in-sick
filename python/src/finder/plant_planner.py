"""Plant search planner. Hint text becomes weights; code chooses the order."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from finder.hall_map import area_names, start_xy
from finder.plant_views import area_entry
from finder.plant_walkways import walkway_length_m

AREAS = area_names()


def refresh_areas() -> list[str]:
    AREAS[:] = area_names()
    return AREAS
MIN_PRIORITY = 0.15
SPEED_MPS = 0.6
PHOTO_S = 3.9
VISION_S = 2.5
PHOTOS_PER_VISIT = 3
TURN_S = 4.0


@dataclass
class HintWeights:
    weights: dict[str, float]
    language: str = "en"
    valid: bool = True
    source: str = "code"


@dataclass
class PlanDecision:
    order: list[str]
    priorities: dict[str, float]
    expected_time_s: float
    reason: str
    changed: str


class HintPort(Protocol):
    async def weights(self, text: str, hints: list[str]) -> HintWeights: ...


def validate_weights(raw: dict[str, Any]) -> dict[str, float]:
    cleaned: dict[str, float] = {}
    for area in AREAS:
        value = raw.get(area, 0.0)
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = 0.0
        cleaned[area] = min(1.0, max(0.0, number))
    return cleaned


def area_xy(area: str) -> tuple[float, float]:
    return area_entry(area)


def travel_time_s(start: tuple[float, float], goal: tuple[float, float]) -> float:
    distance = walkway_length_m(start, goal)
    return distance / SPEED_MPS + TURN_S


def visit_cost_s() -> float:
    return PHOTOS_PER_VISIT * (PHOTO_S + VISION_S)


def expected_time_s(order: list[str], start: tuple[float, float]) -> float:
    total = 0.0
    current = start
    for area in order:
        goal = area_xy(area)
        total += travel_time_s(current, goal) + visit_cost_s()
        current = goal
    return total


@dataclass
class PlantPlanner:
    recorded_place: str = ""
    priorities: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.priorities:
            self.priorities = {area: MIN_PRIORITY for area in AREAS}
            if self.recorded_place in self.priorities:
                self.priorities[self.recorded_place] = 1.0

    def apply_hint(self, weights: dict[str, float]) -> None:
        for area, weight in weights.items():
            if area not in self.priorities:
                continue
            boosted = max(self.priorities[area], MIN_PRIORITY + 0.7 * weight)
            self.priorities[area] = min(1.0, boosted)

    def mark_empty(self, area: str) -> None:
        current = self.priorities.get(area, MIN_PRIORITY)
        self.priorities[area] = max(MIN_PRIORITY, current * 0.4)

    def plan(
        self,
        inspected: list[str],
        start: tuple[float, float] | None = None,
        *,
        force_recorded_first: bool = False,
    ) -> PlanDecision:
        remaining = [area for area in refresh_areas() if area not in inspected]
        origin = start or start_xy()
        if not remaining:
            return PlanDecision([], dict(self.priorities), 0.0, "No area left.", "none")
        if force_recorded_first and self.recorded_place in remaining:
            remaining = [
                self.recorded_place,
                *[area for area in remaining if area != self.recorded_place],
            ]
            order = remaining
            reason = "Recorded place is checked first."
        else:
            ranked = sorted(
                remaining,
                key=lambda area: (
                    -self.priorities[area],
                    walkway_length_m(origin, area_xy(area)),
                    area,
                ),
            )
            # Score every unchecked area. Equal scores keep the shorter walk first.
            order = ranked
            reason = readable_reason(order, self.priorities, origin, inspected)
        return PlanDecision(
            order=order,
            priorities=dict(self.priorities),
            expected_time_s=expected_time_s(order, origin),
            reason=reason,
            changed="order",
        )


def readable_reason(
    order: list[str],
    priorities: dict[str, float],
    start: tuple[float, float],
    inspected: list[str],
    language: str = "en",
    similar: list[str] | None = None,
    empty: list[str] | None = None,
) -> str:
    if not order:
        return "Kein Bereich mehr." if language == "de" else "No area left."
    nxt = order[0]
    parts: list[str] = []
    similar = similar or []
    empty = empty or []
    if inspected:
        last = inspected[-1]
        if last in similar or last not in empty:
            if language == "de":
                parts.append(f"Die Kiste fuer Auftrag 2412 ist nicht in {last}.")
            else:
                parts.append(f"The crate for order 2412 is not in {last}.")
        elif language == "de":
            parts.append(f"{last[0].upper() + last[1:]} ist leer.")
        else:
            parts.append(f"{last[0].upper() + last[1:]} is empty.")
    others = [area for area in order[1:] if area in priorities]
    close = ""
    if others:
        dist_next = math.hypot(area_xy(nxt)[0] - start[0], area_xy(nxt)[1] - start[1])
        dist_other = math.hypot(
            area_xy(others[0])[0] - start[0],
            area_xy(others[0])[1] - start[1],
        )
        if abs(dist_next - dist_other) < 1.0:
            if language == "de":
                close = f" und ist so nah wie {others[0]}"
            else:
                close = f" and is as close as {others[0]}"
    if language == "de":
        parts.append(f"{nxt[0].upper() + nxt[1:]} hat die hoechste Prioritaet{close}.")
    else:
        parts.append(f"{nxt[0].upper() + nxt[1:]} has the highest priority{close}.")
    return " ".join(parts)


class FakeHintModel:
    async def weights(self, text: str, hints: list[str]) -> HintWeights:
        combined = " ".join([text, *hints]).lower()
        weights = {area: 0.0 for area in AREAS}
        if "rework" in combined:
            weights["rework"] = 0.9
        if "goods receipt" in combined or "goods-receipt" in combined:
            weights["goods receipt"] = 0.7
        if "blocked stock" in combined or "blocked" in combined:
            weights["blocked stock"] = 0.95
        if "packing" in combined:
            weights["packing"] = 0.8
        if "staging" in combined:
            weights["staging"] = 0.6
        return HintWeights(weights=weights, language="en", valid=True, source="fake")


class LlmHintModel:
    def __init__(self) -> None:
        self.base_url = os.environ.get("VLM_BASE_URL", "").rstrip("/")
        self.api_key = os.environ.get("VLM_API_KEY", "")
        self.model = os.environ.get("VLM_MODEL", "") or "eu.anthropic.claude-sonnet-5"
        self.fallback = FakeHintModel()
        self.call_log: list[dict[str, Any]] = []

    async def weights(self, text: str, hints: list[str]) -> HintWeights:
        prompt = {
            "task": (
                "Turn the user text and hints into search weights for factory areas. "
                "A hint is not a sighting. Reply with JSON only."
            ),
            "text": text,
            "hints": hints,
            "areas": AREAS,
            "schema": {"weights": {area: 0.0 for area in AREAS}, "language": "en"},
        }
        try:
            raw = await self._complete(json.dumps(prompt))
            payload = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
            weights = validate_weights(payload.get("weights") or {})
            language = str(payload.get("language") or "en")
            return HintWeights(weights=weights, language=language, valid=True, source="llm")
        except (
            RuntimeError,
            json.JSONDecodeError,
            ValueError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
        ):
            fallback = await self.fallback.weights(text, hints)
            fallback.valid = False
            fallback.source = "fallback"
            return fallback

    async def _complete(self, text: str) -> str:
        import asyncio

        return await asyncio.to_thread(self._complete_sync, text)

    def _complete_sync(self, text: str) -> str:
        row: dict[str, Any] = {
            "start": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "end": None,
            "http_status": None,
            "exception": None,
            "timeout": False,
            "retry": False,
            "ok": False,
            "latency_s": None,
        }
        started = time.perf_counter()
        try:
            if not self.base_url or not self.api_key:
                raise RuntimeError("VLM_BASE_URL and VLM_API_KEY must be set")
            body = {
                "model": self.model,
                "max_tokens": 200,
                "temperature": 0,
                "messages": [{"role": "user", "content": text}],
            }
            from finder.gateway_dns import install

            install()
            request = urllib.request.Request(
                self.base_url + "/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    row["http_status"] = int(getattr(response, "status", 200) or 200)
                    payload = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                row["http_status"] = int(exc.code)
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"LLM HTTP {exc.code}: {detail}") from exc
            content = str(payload["choices"][0]["message"]["content"])
            row["ok"] = True
            return content
        except Exception as exc:
            message = str(exc)
            row["exception"] = f"{type(exc).__name__}: {message[:200]}"
            row["timeout"] = isinstance(exc, TimeoutError) or "timed out" in message.lower()
            raise
        finally:
            row["end"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
            row["latency_s"] = round(time.perf_counter() - started, 3)
            self.call_log.append(row)
