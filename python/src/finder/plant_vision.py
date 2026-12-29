"""Vision prompt and parser for north-pole-plant. Present-finder keeps its own prompt."""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import UTC, datetime
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

from finder.vision import MAX_EVIDENCE_WORDS, VlmVision, extract_json

PlantObjectType = Literal["crate", "barrel", "figure", "furniture", "other"]
BarrelState = Literal["standing", "lying", "unclear", "none"]
CLOSEUP_SCALE = 4
CLOSEUP_MARGIN = 0.18


PLANT_VISION_PROMPT = """You describe objects in one robot camera image.

The scene is a simplified 3D rendering. Furniture is also made of plain boxes.
The camera is about 30 cm above the floor. A ribbon usually appears from the
side as one vertical strip in another color. The crossing on top is not visible.
One such strip is enough to report a ribbon with its color. Shading of the same
color is not a ribbon. A box seen at an angle shows two sides and is still one
object. The strip must lie on the surface of the box itself and run from its
top to its bottom edge. A colored shape behind or above the box is not a ribbon.

Describe every visible object once. Assign exactly one type:
crate, barrel, figure, furniture, other.
A person or figure uses type "figure".
If you are unsure of the type, use "other".
Skip walls and floor. Do not list them.

For each object return:
- type
- box_color: main color of a crate or box, otherwise "none"
- ribbon: "none", or the ribbon color
- barrel_state: "standing", "lying", "unclear", or "none" if it is not a barrel
- partly_hidden: true or false
- cut_off: true if the object is cut by the image edge
- image_x: horizontal centre of the object, 0 at the left edge and 1 at the right
- image_y: vertical centre of the object, 0 at the top edge and 1 at the bottom
- confidence: number from 0 to 1
- evidence: at most 12 words

Describe the colors you see.
If a crate is cut off or partly hidden, report box_color and ribbon only when
both are clearly visible. Otherwise use "unclear" for box_color and ribbon.

Return compact JSON only, with no markdown and no pretty-print. Keep it short.
Schema: {"objects":[{"type":"crate","box_color":"blue","ribbon":"white",
"barrel_state":"none","partly_hidden":false,"cut_off":false,"image_x":0.5,
"image_y":0.5,"confidence":0.0,"evidence":"..."}]}
"""

CLOSEUP_PROMPT = """You describe the object in this enlarged crop from a robot camera.

The scene is a simplified 3D rendering. Furniture is also made of plain boxes.
A ribbon usually appears from the side as one vertical strip in another color.
One such strip is enough to report a ribbon with its color. Shading of the same
color is not a ribbon. A box seen at an angle shows two sides and is still one
object. The strip must lie on the surface of the box itself and run from its
top to its bottom edge. A colored shape behind or above the box is not a ribbon.

Describe the main object once. Assign exactly one type:
crate, barrel, figure, furniture, other.
If you are unsure of the type, use "other".
Skip walls and floor.

Return:
- type
- box_color: main color of a crate or box, otherwise "none"
- ribbon: "none", or the ribbon color
- barrel_state: "standing", "lying", "unclear", or "none" if it is not a barrel
- partly_hidden: true or false
- cut_off: true if the object is cut by the image edge
- image_x: horizontal centre of the object, 0 at the left edge and 1 at the right
- image_y: vertical centre of the object, 0 at the top edge and 1 at the bottom
- confidence: number from 0 to 1
- evidence: at most 12 words

Describe the shape, the box color and the ribbon you see.

Return compact JSON only, with no markdown and no pretty-print. Keep it short.
Schema: {"objects":[{"type":"crate","box_color":"blue","ribbon":"white",
"barrel_state":"none","partly_hidden":false,"cut_off":false,"image_x":0.5,
"image_y":0.5,"confidence":0.0,"evidence":"..."}]}
"""


class PlantObservedObject(BaseModel):
    type: PlantObjectType
    box_color: str
    ribbon: str
    barrel_state: BarrelState
    partly_hidden: bool
    cut_off: bool = False
    image_x: float = Field(default=0.5, ge=0.0, le=1.0)
    image_y: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str

    @field_validator("box_color", "ribbon", "evidence")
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

    @field_validator("ribbon", "box_color")
    @classmethod
    def normalize_color(cls, value: str) -> str:
        lowered = value.strip().lower()
        if lowered in {"", "none", "no", "no ribbon", "null"}:
            return "none"
        return lowered

    @field_validator("type", mode="before")
    @classmethod
    def normalize_type(cls, value: Any) -> str:
        lowered = str(value).strip().lower()
        if lowered in {"person", "figure"}:
            return "figure"
        if lowered in {"crate", "barrel", "furniture", "other"}:
            return lowered
        return "other"

    @field_validator("barrel_state", mode="before")
    @classmethod
    def normalize_barrel(cls, value: Any) -> str:
        lowered = str(value or "none").strip().lower()
        if lowered in {"standing", "lying", "unclear", "none"}:
            return lowered
        return "unclear"


class PlantVisionResult(BaseModel):
    objects: list[PlantObservedObject]


LOOK_PROMPT = """You look at one robot camera image and answer a search request.

The scene is a simplified 3D rendering. The camera is about 30 cm above the floor.
A ribbon usually appears from the side as one vertical strip in another color.
One such strip is enough. Answer only from this image. Do not invent objects.

Return compact JSON only:
- visible: true if the requested thing or a recognisable part of it is in this image
- confidence: number from 0 to 1. Lower it when only a part is visible
- image_x: horizontal centre of that thing, 0 at the left edge and 1 at the right
- image_y: vertical centre of that thing, 0 at the top edge and 1 at the bottom
- cut_off: true if part of the thing is outside the image
- partly_visible: true if the thing is only partly visible
- why: short reason
- also: other things worth reporting, short phrases.
  Skip walls, floor, signs, racks and tables.

The request is given with the image. Decide yourself whether two color words
name the same color.
Schema: {"visible":false,"confidence":0.0,"image_x":0.5,"image_y":0.5,
"cut_off":false,"partly_visible":false,"why":"...","also":[]}
"""

CLOSEUP_LOOK_PROMPT = """You look at an enlarged crop and answer a search request.

A ribbon usually appears from the side as one vertical strip in another color.
One such strip is enough. Answer only from this crop. Do not invent objects.

Return compact JSON only:
- visible: true if the requested thing is in this crop
- confidence: number from 0 to 1
- image_x: horizontal centre of that thing, 0 at the left edge and 1 at the right
- image_y: vertical centre of that thing, 0 at the top edge and 1 at the bottom
- why: short reason
- also: list of other things worth reporting

The request is given with the image.
Schema: {"visible":false,"confidence":0.0,"image_x":0.5,"image_y":0.5,
"why":"...","also":[]}
"""


SCENE_PROMPT = """You look through the front camera of a small robot in a warehouse.

The picture is a simplified 3D rendering, so real things appear as plain shapes. The
camera is about 40 cm above the floor. A ribbon around a box appears from the side as a
strip in another color; a strip on a round thing is no ribbon. A thing may have fallen
over and show you its end or its underside: name it as what it would be standing up.
Answer only from this image and invent nothing.

First describe what is there, without thinking of any search:
- objects: every separate thing that stands or lies on the floor or on furniture, once.
  Leave out the building: walls, floor, ceiling, doorways, and signs, windows or lamps
  on or above a wall. Something that rises from behind a wall does belong in the list.
  For each thing:
  - name: the one thing it most likely is, in the plain word a warehouse worker would
    use. One name, never two joined by "or", and never a description of its geometry.
    A box and the ribbon or lid on it are one thing.
    Only if you are really in doubt, put "probably" in front
  - color: its main color and, if it helps to tell it apart, one more feature
  - state: "" in nearly all cases. A few words only if something is clearly wrong that a
    warehouse worker would want to know, for example that a thing which has to stand
    upright is lying on its side. With a box this cannot be seen, so its state is ""
  - where: "here" if it stands in the same room as the camera. "doorway" if you see it
    through an opening or past the end of a wall, in a room behind. "above wall" if you
    see no floor under it because it rises from behind a wall, over the wall's top edge
  - image_x: horizontal centre, 0 at the left edge and 1 at the right
  - bottom_y: its lowest visible point, 0 at the top edge and 1 at the bottom
  - cut_off: true if part of it is outside the image
"""

TARGET_PROMPT = """
Then, separately, answer the search. The descriptions above must not change because of it.
- target: is the thing named under Search in the picture?
  - visible: true if the thing or a recognisable part of it is in this image
  - confidence: number from 0 to 1. Lower it when only a part is visible
  - object: the position of that thing in your objects list, starting at 0, or null
  - image_x, image_y: its centre, bottom_y: its lowest visible point
  - cut_off: true if part of it is outside the image
  - partly_visible: true if it is only partly visible
  - why: short reason
Decide yourself whether two words name the same thing or the same color.

Search: """

SCENE_SCHEMA = """
Return compact JSON only:
{"objects":[{"name":"...","color":"...","state":"","where":"here","image_x":0.5,
"bottom_y":0.5,"cut_off":false}]"""
TARGET_SCHEMA = ""","target":{"visible":false,"confidence":0.0,"object":null,"image_x":0.5,
"image_y":0.5,"bottom_y":0.5,"cut_off":false,"partly_visible":false,"why":"..."}"""


class LookResult(BaseModel):
    visible: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    image_x: float = Field(default=0.5, ge=0.0, le=1.0)
    image_y: float = Field(default=0.5, ge=0.0, le=1.0)
    why: str = ""
    also: list[str] = Field(default_factory=list)
    cut_off: bool = False
    partly_visible: bool = False
    confirmed: bool = False

    @field_validator("why")
    @classmethod
    def strip_why(cls, value: str) -> str:
        return value.strip()

    @field_validator("also", mode="before")
    @classmethod
    def clean_also(cls, value: Any) -> list[str]:
        if not value:
            return []
        if isinstance(value, str):
            text = value.strip()
            return [text] if text else []
        rows = []
        for item in value:
            text = str(item).strip()
            if text:
                rows.append(text)
        return rows


class TargetResult(LookResult):
    """The answer to the search, next to the described objects."""

    object: int | None = None
    bottom_y: float | None = Field(default=None, ge=0.0, le=1.0)


class SceneObject(BaseModel):
    """One thing on a photo, described without knowing what is searched for."""

    name: str = Field(min_length=1)
    color: str = ""
    state: str = ""
    where: Literal["here", "doorway", "above wall"] = "here"
    image_x: float = Field(default=0.5, ge=0.0, le=1.0)
    bottom_y: float = Field(default=0.5, ge=0.0, le=1.0)
    cut_off: bool = False

    @field_validator("name", "color", "state", mode="before")
    @classmethod
    def strip_text(cls, value: Any) -> str:
        text = str(value or "").strip()
        return "" if text.lower() in {"none", "normal", "null", "empty"} else text

    @field_validator("where", mode="before")
    @classmethod
    def known_place(cls, value: Any) -> str:
        text = str(value or "here").strip().lower()
        return "above wall" if "above" in text else "doorway" if "door" in text else "here"


class SceneResult(BaseModel):
    objects: list[SceneObject] = Field(default_factory=list)
    target: TargetResult | None = None


def parse_scene_result(text: str) -> SceneResult:
    try:
        payload = extract_json(text)
    except (json.JSONDecodeError, ValueError):
        payload = extract_json(repair_plant_json(text))
    if not isinstance(payload, dict) or not isinstance(payload.get("objects"), list):
        raise ValueError("scene JSON must contain objects")
    return SceneResult.model_validate(payload)


def parse_look_result(text: str) -> LookResult:
    try:
        payload = extract_json(text)
    except (json.JSONDecodeError, ValueError):
        payload = extract_json(repair_plant_json(text))
    if not isinstance(payload, dict):
        raise ValueError("look JSON must be an object")
    return LookResult.model_validate(payload)


def look_as_object(look: LookResult) -> PlantObservedObject:
    why = look.why or ("visible" if look.visible else "not visible")
    words = [word for word in why.split() if word][:12]
    evidence = " ".join(words) or "look"
    return PlantObservedObject(
        type="other",
        box_color="none",
        ribbon="none",
        barrel_state="none",
        partly_hidden=False,
        image_x=look.image_x,
        image_y=look.image_y,
        confidence=look.confidence,
        evidence=evidence,
    )


class PlantVisionParseError(ValueError):
    """Parsing failed. The raw model answer is kept and no objects are invented."""

    def __init__(self, message: str, raw: str) -> None:
        super().__init__(message)
        self.raw = raw


def repair_plant_json(text: str) -> str:
    """Repair JSON syntax only. Do not add or change objects."""
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    if fenced:
        stripped = fenced.group(1).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        stripped = stripped[start : end + 1]
    stripped = re.sub(r",\s*([}\]])", r"\1", stripped)
    stripped = re.sub(r"}\s*{", "},{", stripped)
    stripped = re.sub(r"]\s*\"", "],\"", stripped)
    stripped = re.sub(r'"\s+"', '","', stripped)
    stripped = re.sub(r'(true|false|null|[0-9]+(?:\.[0-9]+)?)\s+"', r'\1,"', stripped)
    stripped = re.sub(r'"\s+(true|false|null|[0-9])', r'",\1', stripped)
    return stripped


def parse_plant_vision_result(text: str) -> PlantVisionResult:
    try:
        payload = extract_json(text)
    except (json.JSONDecodeError, ValueError):
        payload = extract_json(repair_plant_json(text))
    if not isinstance(payload, dict) or "objects" not in payload:
        raise ValueError("VLM JSON must contain objects")
    kept: list[dict[str, Any]] = []
    skip = {"wall", "floor", "walls", "ground"}
    for raw in payload["objects"]:
        if not isinstance(raw, dict):
            continue
        obj_type = str(raw.get("type", "")).strip().lower()
        if obj_type in skip:
            continue
        if "box_color" not in raw and "main_color" in raw:
            raw = {**raw, "box_color": raw["main_color"]}
        kept.append(raw)
    return PlantVisionResult.model_validate({"objects": kept})


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class PlantVlmVision(VlmVision):
    real_gateway = True

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("prompt", PLANT_VISION_PROMPT)
        kwargs.setdefault("timeout_s", 20.0)
        super().__init__(**kwargs)
        self.call_log: list[dict[str, Any]] = []

    async def describe_plant(self, image_bgr: np.ndarray) -> PlantVisionResult:
        parsed, _latency, _raw = await self.describe_plant_with_latency(image_bgr)
        return parsed

    async def describe_plant_with_latency(
        self,
        image_bgr: np.ndarray,
    ) -> tuple[PlantVisionResult, float, str]:
        started = time.perf_counter()
        text = await asyncio.to_thread(self._complete, image_bgr, False)
        try:
            parsed = parse_plant_vision_result(text)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            raise PlantVisionParseError(str(exc), text) from exc
        return parsed, time.perf_counter() - started, text

    async def describe_closeup(self, image_bgr: np.ndarray) -> PlantVisionResult:
        parsed, _latency, _raw = await self.describe_closeup_with_latency(image_bgr)
        return parsed

    async def describe_closeup_with_latency(
        self,
        image_bgr: np.ndarray,
    ) -> tuple[PlantVisionResult, float, str]:
        started = time.perf_counter()
        text = await asyncio.to_thread(self._complete_prompt, image_bgr, CLOSEUP_PROMPT, False)
        try:
            parsed = parse_plant_vision_result(text)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            raise PlantVisionParseError(str(exc), text) from exc
        return parsed, time.perf_counter() - started, text

    async def look(
        self,
        image_bgr: np.ndarray,
        request: str,
        *,
        closeup: bool = False,
    ) -> LookResult:
        parsed, _latency, _raw = await self.look_with_latency(
            image_bgr, request, closeup=closeup
        )
        return parsed

    async def look_with_latency(
        self,
        image_bgr: np.ndarray,
        request: str,
        *,
        closeup: bool = False,
    ) -> tuple[LookResult, float, str]:
        started = time.perf_counter()
        prompt = (CLOSEUP_LOOK_PROMPT if closeup else LOOK_PROMPT) + (
            "\nRequest: " + request.strip()
        )
        text = await asyncio.to_thread(self._complete_prompt, image_bgr, prompt, False)
        try:
            parsed = parse_look_result(text)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            raise PlantVisionParseError(str(exc), text) from exc
        return parsed, time.perf_counter() - started, text

    async def describe_scene(self, image_bgr: np.ndarray, target: str = "") -> SceneResult:
        parsed, _latency, _raw = await self.describe_scene_with_latency(image_bgr, target)
        return parsed

    async def describe_scene_with_latency(
        self, image_bgr: np.ndarray, target: str = ""
    ) -> tuple[SceneResult, float, str]:
        """One call: what is on the photo and, only with a target, whether it is there."""
        started = time.perf_counter()
        wanted = target.strip()
        search = TARGET_PROMPT + wanted + "\n" if wanted else ""
        prompt = SCENE_PROMPT + search + SCENE_SCHEMA + (TARGET_SCHEMA if wanted else "") + "}\n"
        text = await asyncio.to_thread(self._complete_prompt, image_bgr, prompt, False)
        try:
            parsed = parse_scene_result(text)
            if wanted and parsed.target is None:
                raise ValueError("the answer to the search is missing")
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            raise PlantVisionParseError(str(exc), text) from exc
        return parsed, time.perf_counter() - started, text

    def _complete_prompt(self, image_bgr: np.ndarray, prompt: str, retry: bool = False) -> str:
        # The prompt travels with the call. Photos are checked in parallel.
        return self._complete(image_bgr, retry, prompt)

    def _complete(
        self, image_bgr: np.ndarray, retry: bool = False, prompt: str | None = None
    ) -> str:
        row: dict[str, Any] = {
            "start": _utc_now(),
            "end": None,
            "http_status": None,
            "exception": None,
            "timeout": False,
            "retry": retry,
            "ok": False,
            "latency_s": None,
        }
        started = time.perf_counter()
        try:
            text = super()._complete(image_bgr, prompt)
            row["http_status"] = 200
            row["ok"] = True
            return text
        except Exception as exc:
            message = str(exc)
            row["exception"] = f"{type(exc).__name__}: {message[:200]}"
            row["timeout"] = isinstance(exc, TimeoutError) or "timed out" in message.lower()
            if "VLM HTTP " in message:
                try:
                    row["http_status"] = int(message.split("VLM HTTP ", 1)[1].split(":", 1)[0])
                except ValueError:
                    row["http_status"] = None
            raise
        finally:
            row["end"] = _utc_now()
            row["latency_s"] = round(time.perf_counter() - started, 3)
            self.call_log.append(row)


def enlarge_crop(
    image_bgr: np.ndarray,
    image_x: float,
    image_y: float,
    *,
    scale: int = CLOSEUP_SCALE,
    margin: float = CLOSEUP_MARGIN,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = image_bgr.shape[:2]
    half_w = max(16, int(round(width * margin)))
    half_h = max(16, int(round(height * margin * 1.4)))
    cx = int(round(float(image_x) * (width - 1)))
    cy = int(round(float(image_y) * (height - 1)))
    x0 = max(0, cx - half_w)
    y0 = max(0, cy - half_h)
    x1 = min(width, cx + half_w)
    y1 = min(height, cy + half_h)
    if x1 - x0 < 8:
        x0, x1 = 0, width
    if y1 - y0 < 8:
        y0, y1 = 0, height
    crop = image_bgr[y0:y1, x0:x1]
    enlarged = cv2.resize(
        crop,
        (max(1, crop.shape[1] * scale), max(1, crop.shape[0] * scale)),
        interpolation=cv2.INTER_CUBIC,
    )
    return enlarged, (x0, y0, x1, y1)
