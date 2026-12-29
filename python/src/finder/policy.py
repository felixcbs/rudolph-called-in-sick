"""Deterministic matching. Only objects of type present are considered."""

from __future__ import annotations

from dataclasses import dataclass, field

from finder.events import ExpectedItem, ItemStatus
from finder.vision import ObservedObject

UNKNOWN_MIN_FRAMES = 2
CONFIDENCE_MIN = 0.7

COLOR_SYNONYMS = {
    "gold": "yellow",
    "golden": "yellow",
    "yellow": "yellow",
    "silver": "grey",
    "gray": "grey",
    "grey": "grey",
    "navy": "blue",
    "blue": "blue",
    "crimson": "red",
    "red": "red",
    "green": "green",
    "purple": "purple",
    "violet": "purple",
    "white": "white",
    "black": "black",
    "brown": "brown",
    "orange": "orange",
}


def unknown_item_id(color: str, ribbon: str) -> str:
    if color == "yellow" and ribbon == "purple":
        return "yellow_purple"
    return f"unknown_{color}_{ribbon}"


def canonical_color(value: str) -> str:
    lowered = value.strip().lower()
    return COLOR_SYNONYMS.get(lowered, lowered)


def parse_expected_colors(item: ExpectedItem) -> tuple[str, str]:
    text = item.description.lower()
    color = "unknown"
    ribbon = "none"
    for token in COLOR_SYNONYMS:
        if token in text.split(",")[0]:
            color = canonical_color(token)
            break
    if "no ribbon" in text:
        ribbon = "none"
    else:
        for token in COLOR_SYNONYMS:
            if token in text and token != color and f"{token} ribbon" in text:
                ribbon = canonical_color(token)
                break
        if ribbon == "none":
            parts = [part.strip() for part in text.split(",")]
            if len(parts) > 1:
                for token in COLOR_SYNONYMS:
                    if token in parts[1]:
                        ribbon = canonical_color(token)
                        break
    return color, ribbon


def colors_match_item(obj: ObservedObject, item: ExpectedItem) -> bool:
    expected_color, expected_ribbon = parse_expected_colors(item)
    return (
        canonical_color(obj.main_color) == expected_color
        and canonical_color(obj.ribbon) == expected_ribbon
    )


def present_key(obj: ObservedObject) -> tuple[str, str]:
    return canonical_color(obj.main_color), canonical_color(obj.ribbon)


def merge_presents(objects: list[ObservedObject]) -> list[ObservedObject]:
    """Keep one present per box color and ribbon color.

    Identical presents at one search point cannot be told apart, so two
    detections with the same colors in one photo count as one item.
    """
    best: dict[tuple[str, str], ObservedObject] = {}
    for obj in objects:
        if obj.type != "present":
            continue
        key = present_key(obj)
        current = best.get(key)
        if current is None or obj.confidence > current.confidence:
            best[key] = obj
    return list(best.values())


@dataclass
class Sighting:
    color: str
    ribbon: str
    search_point: str
    frames: int = 0
    last_confidence: float = 0.0
    matched_item_id: str | None = None
    second_look_done: bool = False


@dataclass
class PolicyDecision:
    item_id: str
    status: ItemStatus
    actual_qty: int
    location: str | None
    confidence: float | None
    reason: str
    needs_second_look: bool = False


@dataclass
class Policy:
    expected_items: list[ExpectedItem]
    sightings: dict[tuple[str, str, str], Sighting] = field(default_factory=dict)
    found_ids: set[str] = field(default_factory=set)

    def observe(
        self,
        objects: list[ObservedObject],
        search_point: str,
        *,
        second_look: bool = False,
    ) -> list[PolicyDecision]:
        decisions: list[PolicyDecision] = []
        presents = merge_presents(objects)

        for obj in presents:
            key = (
                canonical_color(obj.main_color),
                canonical_color(obj.ribbon),
                search_point,
            )
            sighting = self.sightings.get(key)
            if sighting is None:
                sighting = Sighting(
                    color=key[0],
                    ribbon=key[1],
                    search_point=search_point,
                )
                self.sightings[key] = sighting
            sighting.frames += 1
            sighting.last_confidence = obj.confidence
            matched = self._match(obj)
            sighting.matched_item_id = matched

            if obj.confidence < CONFIDENCE_MIN:
                if not second_look and not sighting.second_look_done:
                    decisions.append(
                        PolicyDecision(
                            item_id=matched or f"possible_{key[0]}_{key[1]}",
                            status="uncertain",
                            actual_qty=0,
                            location=search_point,
                            confidence=obj.confidence,
                            reason="possible present below 0.7, second look required",
                            needs_second_look=True,
                        )
                    )
                    continue
                sighting.second_look_done = True
                decisions.append(
                    PolicyDecision(
                        item_id=matched or f"uncertain_{key[0]}_{key[1]}",
                        status="uncertain",
                        actual_qty=0,
                        location=search_point,
                        confidence=obj.confidence,
                        reason="still uncertain after second look",
                    )
                )
                continue

            if matched is not None:
                self.found_ids.add(matched)
                decisions.append(
                    PolicyDecision(
                        item_id=matched,
                        status="found",
                        actual_qty=1,
                        location=search_point,
                        confidence=obj.confidence,
                        reason="present matched expected color and ribbon",
                    )
                )
            elif sighting.frames >= UNKNOWN_MIN_FRAMES:
                unknown_id = unknown_item_id(sighting.color, sighting.ribbon)
                decisions.append(
                    PolicyDecision(
                        item_id=unknown_id,
                        status="unknown",
                        actual_qty=1,
                        location=search_point,
                        confidence=obj.confidence,
                        reason="unlisted present seen in at least two frames",
                    )
                )
        return decisions

    def observe_photos(
        self,
        photo_results: list[list[ObservedObject]],
        search_point: str,
        *,
        second_look: bool = False,
    ) -> list[PolicyDecision]:
        """Score one search point from several photos taken while standing still."""
        merged_photos = [merge_presents(objects) for objects in photo_results]
        keys: set[tuple[str, str]] = set()
        for presents in merged_photos:
            for obj in presents:
                keys.add(present_key(obj))

        decisions: list[PolicyDecision] = []
        photo_count = max(1, len(photo_results))
        for color, ribbon in sorted(keys):
            sightings = [
                obj
                for presents in merged_photos
                for obj in presents
                if present_key(obj) == (color, ribbon)
            ]
            frames = len(sightings)
            best = max(sightings, key=lambda obj: obj.confidence)
            key = (color, ribbon, search_point)
            stored = self.sightings.get(key) or Sighting(
                color=color, ribbon=ribbon, search_point=search_point
            )
            stored.frames = frames
            stored.last_confidence = best.confidence
            matched = self._match(best)
            stored.matched_item_id = matched
            self.sightings[key] = stored

            all_low = all(obj.confidence < CONFIDENCE_MIN for obj in sightings)
            if all_low:
                if not second_look and not stored.second_look_done:
                    decisions.append(
                        PolicyDecision(
                            item_id=matched or f"possible_{color}_{ribbon}",
                            status="uncertain",
                            actual_qty=0,
                            location=search_point,
                            confidence=best.confidence,
                            reason="confidence below 0.7 in all photos, second look required",
                            needs_second_look=True,
                        )
                    )
                    continue
                stored.second_look_done = True
                decisions.append(
                    PolicyDecision(
                        item_id=matched or f"uncertain_{color}_{ribbon}",
                        status="uncertain",
                        actual_qty=0,
                        location=search_point,
                        confidence=best.confidence,
                        reason="still uncertain after second look",
                    )
                )
                continue

            if matched is not None:
                self.found_ids.add(matched)
                decisions.append(
                    PolicyDecision(
                        item_id=matched,
                        status="found",
                        actual_qty=1,
                        location=search_point,
                        confidence=best.confidence,
                        reason="present matched expected color and ribbon",
                    )
                )
            elif frames >= UNKNOWN_MIN_FRAMES:
                decisions.append(
                    PolicyDecision(
                        item_id=unknown_item_id(color, ribbon),
                        status="unknown",
                        actual_qty=1,
                        location=search_point,
                        confidence=best.confidence,
                        reason=(
                            f"unlisted present seen in {frames} of {photo_count} photos"
                        ),
                    )
                )
        return decisions

    def _match(self, obj: ObservedObject) -> str | None:
        for item in self.expected_items:
            if colors_match_item(obj, item):
                return item.item_id
        return None
