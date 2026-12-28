"""Short robot-log lines from real mission events. No secrets or model thoughts."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

MAX_LINE = 80
MAX_LINES = 80
FORBIDDEN = (
    "http://",
    "https://",
    "gateway",
    "api_key",
    "token",
    "bearer",
)


def clip_line(text: str) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= MAX_LINE:
        return cleaned
    return cleaned[: MAX_LINE - 1] + "…"


def robot_log_payload(
    source: str,
    english: str,
    german: str,
    values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    text = clip_line(english)
    text_de = clip_line(german)
    lowered = f"{text} {text_de}".lower()
    if any(item in lowered for item in FORBIDDEN):
        raise ValueError("robot log must not contain internal addresses or secrets")
    return {
        "source": source,
        "text": text,
        "text_de": text_de,
        "values": dict(values or {}),
        "time": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
