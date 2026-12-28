"""LLM planner: interpret text, choose search order, phrase short chat."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_ORDER = ["tree", "sofa", "fireplace"]


@dataclass
class Plan:
    order: list[str]
    language: str
    chat: str
    reason: str | None = None
    valid: bool = True


class PlannerPort(Protocol):
    async def plan(
        self,
        text: str,
        hints: list[str],
        known_points: list[str],
        inspected: list[str],
    ) -> Plan: ...

    async def chat(self, language: str, instruction: str) -> str: ...


def validate_order(order: list[str], known_points: list[str], inspected: list[str]) -> list[str]:
    remaining = [point for point in known_points if point not in inspected]
    cleaned: list[str] = []
    for point in order:
        if point in remaining and point not in cleaned:
            cleaned.append(point)
    for point in remaining:
        if point not in cleaned:
            cleaned.append(point)
    if not cleaned:
        return []
    if any(point not in known_points for point in order):
        fallback = [point for point in DEFAULT_ORDER if point in remaining]
        for point in remaining:
            if point not in fallback:
                fallback.append(point)
        return fallback
    return cleaned


def detect_language(text: str) -> str:
    lowered = text.lower()
    german = ("finde", "geschenk", "bitte", "sofa", "kamin", "baum")
    if any(word in lowered for word in ("finde", "geschenke", "bitte")):
        return "de"
    if any(word in lowered for word in german) and "find" not in lowered:
        return "de"
    return "en"


def hint_prefers_fireplace(text: str) -> bool:
    lowered = text.lower()
    return "fireplace" in lowered or "kamin" in lowered


class FakePlanner:
    async def plan(
        self,
        text: str,
        hints: list[str],
        known_points: list[str],
        inspected: list[str],
    ) -> Plan:
        language = detect_language(" ".join([text, *hints]))
        combined = " ".join([text, *hints])
        remaining = [point for point in known_points if point not in inspected]
        order = [point for point in DEFAULT_ORDER if point in remaining]
        reason = None
        if hint_prefers_fireplace(combined) and "fireplace" in remaining:
            order = ["fireplace", *[point for point in order if point != "fireplace"]]
            reason = "User hint: the blue present may be near the fireplace."
        chat = (
            "Ich suche zuerst am Kamin."
            if language == "de" and order[:1] == ["fireplace"]
            else "I will search the fireplace first."
            if order[:1] == ["fireplace"]
            else "I will search the tree, then the sofa, then the fireplace."
        )
        return Plan(order=order, language=language, chat=chat, reason=reason, valid=True)

    async def chat(self, language: str, instruction: str) -> str:
        return instruction


class LlmPlanner:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("VLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("VLM_API_KEY", "")
        self.model = model or os.environ.get("VLM_MODEL", "") or "eu.anthropic.claude-sonnet-5"
        self.timeout_s = timeout_s
        self.fallback = FakePlanner()

    async def plan(
        self,
        text: str,
        hints: list[str],
        known_points: list[str],
        inspected: list[str],
    ) -> Plan:
        prompt = {
            "task": (
                "Interpret the user request and hints. Choose the order of search "
                "points. Reply with JSON only. A hint is a user statement, not a "
                "confirmed sighting. Never say a present was seen, spotted, or found."
            ),
            "user_text": text,
            "hints": hints,
            "known_search_points": known_points,
            "already_inspected": inspected,
            "schema": {
                "order": ["tree", "sofa", "fireplace"],
                "language": "en",
                "reason": "why the order changed, or null",
            },
        }
        try:
            raw = await self._complete(json.dumps(prompt))
            payload = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
            order = [str(point) for point in payload.get("order", [])]
            language = str(payload.get("language") or detect_language(text))
            valid = bool(order) and all(point in known_points for point in order)
            if not valid:
                fallback = await self.fallback.plan(text, hints, known_points, inspected)
                fallback.valid = False
                return fallback
            cleaned = validate_order(order, known_points, inspected)
            hinted = hint_prefers_fireplace(" ".join([text, *hints]))
            fallback_plan = await self.fallback.plan(text, hints, known_points, inspected)
            return Plan(
                order=cleaned,
                language=language,
                chat=fallback_plan.chat,
                reason=fallback_plan.reason if hinted else None,
                valid=True,
            )
        except (RuntimeError, json.JSONDecodeError, ValueError, KeyError, urllib.error.URLError):
            fallback = await self.fallback.plan(text, hints, known_points, inspected)
            fallback.valid = False
            return fallback

    async def chat(self, language: str, instruction: str) -> str:
        return instruction

    async def _complete(self, text: str) -> str:
        import asyncio

        return await asyncio.to_thread(self._complete_sync, text)

    def _complete_sync(self, text: str) -> str:
        if not self.base_url or not self.api_key or not self.model:
            raise RuntimeError("VLM_BASE_URL, VLM_API_KEY and VLM_MODEL must be set")
        body: dict[str, Any] = {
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
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"LLM HTTP {exc.code}: {detail}") from exc
        return str(payload["choices"][0]["message"]["content"])
