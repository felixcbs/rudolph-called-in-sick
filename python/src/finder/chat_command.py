"""Stop words work without the model. Everything else goes to the agent."""

from __future__ import annotations

STOP_WORDS = {"stop", "halt", "stopp", "wait", "warte"}


def is_stop(text: str) -> bool:
    cleaned = " ".join(text.lower().replace(".", " ").replace("!", " ").split())
    return cleaned in STOP_WORDS
