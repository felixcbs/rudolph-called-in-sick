"""VLM vision: describe objects, validate JSON, never decide item states."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Literal, Protocol

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

ObjectType = Literal["present", "sofa", "tree", "fireplace", "other"]
SKIP_TYPES = {"wall", "floor", "walls", "ground"}
TARGET_WIDTH = 1024
MAX_OUTPUT_TOKENS = 800
MAX_EVIDENCE_WORDS = 12
DEFAULT_MODEL = "eu.anthropic.claude-sonnet-5"

VISION_PROMPT = """You describe objects in one robot camera image.

The scene is a simplified 3D rendering. Furniture is also made of plain boxes.
The camera is about 30 cm above the floor. A ribbon usually appears as a
vertical strip on a side of the box, in a clearly different color than the box.
The crossing on top is often not visible. One such strip is enough to report a
ribbon with its color. Shading of the same color is not a ribbon. A box seen at
an angle shows two sides and is still one object.

List every visible present, sofa, tree and fireplace. Assign exactly one type:
present, sofa, tree, fireplace, other.
If you are unsure of the type, use "other".
Skip walls and floor. Do not list them.

For each object return:
- type
- main_color
- ribbon: "none", or the ribbon color
- partly_hidden: true or false
- confidence: number from 0 to 1
- evidence: at most 12 words

Describe the colors you see.

Return compact JSON only, with no markdown and no pretty-print. Keep it short.
Schema: {"objects":[{"type":"present","main_color":"red","ribbon":"none",
"partly_hidden":false,"confidence":0.0,"evidence":"..."}]}
"""


class ObservedObject(BaseModel):
    type: ObjectType
    main_color: str
    ribbon: str
    partly_hidden: bool
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str

    @field_validator("main_color", "ribbon", "evidence")
    @classmethod
    def strip_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("evidence")
    @classmethod
    def evidence_word_limit(cls, value: str) -> str:
        words = [word for word in value.split() if word]
        if not words:
            raise ValueError("evidence must not be empty")
        if len(words) > MAX_EVIDENCE_WORDS:
            raise ValueError("evidence must be at most 12 words")
        return value

    @field_validator("ribbon")
    @classmethod
    def normalize_ribbon(cls, value: str) -> str:
        lowered = value.strip().lower()
        if lowered in {"", "none", "no", "no ribbon", "null"}:
            return "none"
        return lowered


class VisionResult(BaseModel):
    objects: list[ObservedObject]


class VisionPort(Protocol):
    async def describe(self, image_bgr: np.ndarray) -> VisionResult: ...


def scale_down_if_needed(image_bgr: np.ndarray, max_width: int = TARGET_WIDTH) -> np.ndarray:
    height, current_width = image_bgr.shape[:2]
    if current_width <= max_width:
        return image_bgr
    scale = max_width / current_width
    new_size = (max_width, max(1, int(round(height * scale))))
    return cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA)


def encode_jpeg(image_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    return encoded.tobytes()


def build_prompt() -> str:
    return VISION_PROMPT


def extract_json(text: str) -> Any:
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    if fenced:
        stripped = fenced.group(1).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(stripped[start : end + 1])


def parse_vision_result(text: str) -> VisionResult:
    payload = extract_json(text)
    if not isinstance(payload, dict) or "objects" not in payload:
        raise ValueError("VLM JSON must contain objects")
    kept: list[dict[str, Any]] = []
    for raw in payload["objects"]:
        if not isinstance(raw, dict):
            continue
        obj_type = str(raw.get("type", "")).strip().lower()
        if obj_type in SKIP_TYPES:
            continue
        if obj_type not in {"present", "sofa", "tree", "fireplace", "other"}:
            raw = {**raw, "type": "other"}
        kept.append(raw)
    return VisionResult.model_validate({"objects": kept})


class FakeVision:
    def __init__(self, results: list[VisionResult] | None = None) -> None:
        self.results = list(results or [])
        self.calls = 0

    async def describe(self, image_bgr: np.ndarray) -> VisionResult:
        self.calls += 1
        if not self.results:
            return VisionResult(objects=[])
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class VlmVision:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 120.0,
        max_tokens: int = MAX_OUTPUT_TOKENS,
        max_width: int = TARGET_WIDTH,
        prompt: str | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("VLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("VLM_API_KEY", "")
        self.model = model or os.environ.get("VLM_MODEL", "") or DEFAULT_MODEL
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.max_width = max_width
        self.prompt = prompt

    async def describe(self, image_bgr: np.ndarray) -> VisionResult:
        result, _latency, _raw = await self.describe_with_latency(image_bgr)
        return result

    async def describe_with_latency(
        self,
        image_bgr: np.ndarray,
    ) -> tuple[VisionResult, float, str]:
        started = time.perf_counter()
        text = await asyncio.to_thread(self._complete, image_bgr)
        try:
            parsed = parse_vision_result(text)
        except (json.JSONDecodeError, ValidationError, ValueError):
            text = await asyncio.to_thread(self._complete, image_bgr)
            try:
                parsed = parse_vision_result(text)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                raise ValueError(f"Invalid VLM JSON after retry: {text[:500]}") from exc
        return parsed, time.perf_counter() - started, text

    def _complete(self, image_bgr: np.ndarray, prompt: str | None = None) -> str:
        if not self.base_url or not self.api_key or not self.model:
            raise RuntimeError("VLM_BASE_URL, VLM_API_KEY and VLM_MODEL must be set")
        scaled = scale_down_if_needed(image_bgr, self.max_width)
        jpeg = encode_jpeg(scaled)
        data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        body = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt or self.prompt or build_prompt()},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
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
            raise RuntimeError(f"VLM HTTP {exc.code}: {detail}") from exc
        return str(payload["choices"][0]["message"]["content"])
