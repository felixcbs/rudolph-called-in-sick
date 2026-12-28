"""One LangGraph agent: a model node and a tool node. The state lives in memory."""

from __future__ import annotations

import asyncio
import json
import operator
import os
import time
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from finder.agent_tools import MAX_TOOL_CALLS, NO_WHY, AgentTools

MODEL_TIMEOUT_S = 45.0
DEFAULT_MODEL = "eu.anthropic.claude-sonnet-5"

SYSTEM = (
    "You are Jarvis, a search robot in a plant. You keep a task list. Small moves are side steps "
    'and do not end the main task. "Continue" resumes the task that was paused last. Look at your '
    "own photos before you walk. Do not check an area again without a reason. If a thing belongs "
    "to an order, read the stock record, say what it says, and propose the correction after you "
    "found the thing. Say only what you know from the record, from the user or from your own "
    "photos. If you are unsure, show the photo and ask. Write only if the user asked something, "
    "you found something, your plan changes or you need the user. Otherwise work silently. Use "
    "one or two short sentences."
)


class AgentCallFailed(RuntimeError):
    """The model did not answer, also not at the second try."""


class AgentModel(Protocol):
    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]: ...


class GatewayAgentModel:
    """Chat model with tool calls behind the existing gateway. AGENT_MODEL picks the model."""

    def __init__(self) -> None:
        self.base_url = os.environ.get("VLM_BASE_URL", "").rstrip("/")
        self.api_key = os.environ.get("VLM_API_KEY", "")
        self.model = os.environ.get("AGENT_MODEL", "").strip() or DEFAULT_MODEL

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return await asyncio.wait_for(
            asyncio.to_thread(self._complete_sync, messages, tools), MODEL_TIMEOUT_S + 5.0
        )

    def _complete_sync(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        if not self.base_url or not self.api_key:
            raise RuntimeError("the model gateway is not configured")
        from finder.gateway_dns import install

        install()
        body = {
            "model": self.model,
            "max_tokens": 1000,
            "temperature": 0,
            "messages": messages,
            "tools": tools,
        }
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
            with urllib.request.urlopen(request, timeout=MODEL_TIMEOUT_S) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"model HTTP {exc.code}") from exc
        return payload["choices"][0]["message"]


# (kind, text) of one line for the technical log in the chat
OnStep = Callable[[str, str], Awaitable[None]]


async def _no_step(_kind: str, _text: str) -> None:
    return None


def call_text(name: str, args: dict[str, Any] | None, language: str = "en") -> str:
    """One tool call in plain words. The exact call stays in the log file."""
    args = args or {}
    german = language == "de"
    area = str(args.get("area") or "")
    thing = str(args.get("looking_for") or args.get("question") or "")
    order = str(args.get("order") or "")
    search = (f" und '{thing}' suchen" if german else f" and look for '{thing}'") if thing else ""
    if name == "go_to_area":
        photos = bool(args.get("take_photos"))
        if german:
            return f"nach {area} gehen" + (f", dort Fotos machen{search}" if photos else "")
        return f"go to {area}" + (f", take photos there{search}" if photos else "")
    if name == "move":
        back = args.get("direction") == "back"
        if german:
            return f"{args.get('meters')} m {'zurück' if back else 'vorwärts'} gehen"
        return f"walk {args.get('meters')} m {'back' if back else 'forward'}"
    if name == "turn":
        side = str(args.get("direction") or "")
        angle = args.get("degrees") if side != "around" else None
        if german:
            sides = {"left": "nach links drehen", "right": "nach rechts drehen"}
            return sides.get(side, "umdrehen") + (f", {angle} Grad" if angle else "")
        return f"turn {side}" + (f" by {angle} degrees" if angle else "")
    if name == "take_photos":
        return f"hier Fotos machen{search}" if german else f"take photos here{search}"
    if name == "look_now":
        return "auf das Livebild schauen" if german else "look at the live picture"
    if name == "check_saved_photos":
        if german:
            return f"'{thing}' auf den bisherigen Fotos suchen"
        return f"look for '{thing}' on the photos taken so far"
    if name == "read_stock_record":
        what = order or f"'{args.get('description') or ''}'"
        if german:
            return f"im Bestand nachsehen: {'Auftrag ' if order else ''}{what}"
        return f"read the stock record of {'order ' if order else ''}{what}"
    if name == "propose_record_change":
        if german:
            return f"vorschlagen, Auftrag {order} auf {area} zu ändern"
        return f"propose to change the place of order {order} to {area}"
    return name.replace("_", " ")


class RunState(TypedDict):
    messages: Annotated[list[dict[str, Any]], operator.add]


def _arguments(call: dict[str, Any]) -> dict[str, Any] | None:
    try:
        value = json.loads(call["function"].get("arguments") or "{}")
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


class JarvisAgent:
    def __init__(
        self, model: AgentModel, tools: AgentTools, on_step: OnStep = _no_step
    ) -> None:
        self.model = model
        self.tools = tools
        self.on_step = on_step
        self.steps: list[dict[str, Any]] = []
        graph = StateGraph(RunState)
        graph.add_node("agent", self._agent)
        graph.add_node("tools", self._tools)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", self._next, {"tools": "tools", END: END})
        graph.add_conditional_edges("tools", self._after_tools, {"agent": "agent", END: END})
        self.graph = graph.compile()

    async def run(self, snapshot: str) -> str:
        """One run for the collected events. Returns the closing text of the model."""
        self.steps = []
        result = await self.graph.ainvoke(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": snapshot},
                ]
            },
            {"recursion_limit": 2 * MAX_TOOL_CALLS + 20},
        )
        last = result["messages"][-1]
        return str(last.get("content") or "").strip() if last["role"] == "assistant" else ""

    async def _agent(self, state: RunState) -> dict[str, Any]:
        for attempt in (1, 2):
            started = time.perf_counter()
            step: dict[str, Any] = {"model_call": attempt, "ok": False}
            self.steps.append(step)
            try:
                answer = await self.model.complete(state["messages"], self.tools.schemas())
                step["ok"] = True
            except Exception as exc:
                step["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                if attempt == 2:
                    reason = "it took too long" if isinstance(exc, TimeoutError) else str(exc)
                    raise AgentCallFailed(reason or type(exc).__name__) from exc
                continue
            finally:
                step["latency_s"] = round(time.perf_counter() - started, 3)
            message: dict[str, Any] = {"role": "assistant", "content": answer.get("content") or ""}
            if answer.get("tool_calls"):
                message["tool_calls"] = answer["tool_calls"]
                reasons = any((_arguments(call) or {}).get("why") for call in answer["tool_calls"])
                if message["content"].strip() and not reasons:
                    await self.on_step("thinks", message["content"].strip())
            return {"messages": [message]}
        raise AssertionError("unreachable")

    async def _tools(self, state: RunState) -> dict[str, Any]:
        rows = []
        for call in state["messages"][-1]["tool_calls"]:
            name = str(call["function"].get("name") or "")
            args = _arguments(call)
            why = str((args or {}).get("why") or "").strip()
            shown = not self.tools.held and not self.tools.refused(name)
            if why and shown:
                await self.on_step("thinks", why)
            if name not in NO_WHY and shown:
                await self.on_step("does", call_text(name, args, self.tools.language))
            started = time.perf_counter()
            if self.tools.held:
                result = "error: skipped, the user has written again"
            elif args is None:
                result = "error: the arguments are not valid JSON"
            else:
                result = await self.tools.run(name, args)
            self.steps.append(
                {
                    "tool": name,
                    "args": args,
                    "result": result,
                    "latency_s": round(time.perf_counter() - started, 3),
                }
            )
            rows.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        return {"messages": rows}

    def _after_tools(self, _state: RunState) -> str:
        return END if self.tools.held else "agent"

    @staticmethod
    def _next(state: RunState) -> str:
        return "tools" if state["messages"][-1].get("tool_calls") else END
