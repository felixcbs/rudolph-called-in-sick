"""Deterministic stock rules for north-pole-plant. Vision does not decide stock."""

from __future__ import annotations

from dataclasses import dataclass, field

from finder.plant_vision import PlantObservedObject

KNOWN_LABELS = {
    ("blue", "white"),
    ("blue", "gold"),
    ("red", "gold"),
}


def label_color(value: str) -> str:
    lowered = value.strip().lower()
    if lowered in {"gold", "golden", "yellow"}:
        return "gold"
    if lowered in {"", "none", "no", "no ribbon", "null"}:
        return "none"
    return lowered


def crate_label(obj: PlantObservedObject) -> tuple[str, str] | None:
    if obj.type != "crate":
        return None
    return label_color(obj.box_color), label_color(obj.ribbon)


@dataclass
class StockDecision:
    kind: str
    box_color: str
    ribbon: str
    area: str
    confidence: float
    reason: str
    needs_second_look: bool = False


@dataclass
class PlantPolicy:
    """Locate and count share these label rules. Count itself comes later."""

    unclear_seen: set[tuple[str, str, str]] = field(default_factory=set)

    def classify(
        self,
        objects: list[PlantObservedObject],
        area: str,
        *,
        second_look: bool = False,
    ) -> list[StockDecision]:
        decisions: list[StockDecision] = []
        seen: set[tuple[str, str]] = set()
        for obj in objects:
            parsed = crate_label(obj)
            if parsed is None:
                continue
            color, ribbon = parsed
            if (color, ribbon) in seen:
                continue
            seen.add((color, ribbon))
            if ribbon == "none":
                decisions.append(
                    StockDecision(
                        kind="box_without_label",
                        box_color=color,
                        ribbon=ribbon,
                        area=area,
                        confidence=obj.confidence,
                        reason="box without ribbon is not stock",
                    )
                )
                continue
            if (color, ribbon) not in KNOWN_LABELS:
                key = (color, ribbon, area)
                if not second_look and key not in self.unclear_seen:
                    self.unclear_seen.add(key)
                    decisions.append(
                        StockDecision(
                            kind="unclear_label",
                            box_color=color,
                            ribbon=ribbon,
                            area=area,
                            confidence=obj.confidence,
                            reason="label is outside the material list, second look required",
                            needs_second_look=True,
                        )
                    )
                    continue
                decisions.append(
                    StockDecision(
                        kind="unclear_label",
                        box_color=color,
                        ribbon=ribbon,
                        area=area,
                        confidence=obj.confidence,
                        reason="label stayed unclear after a second look",
                    )
                )
                continue
            decisions.append(
                StockDecision(
                    kind="labelled_crate",
                    box_color=color,
                    ribbon=ribbon,
                    area=area,
                    confidence=obj.confidence,
                    reason="crate with a known label",
                )
            )
        return decisions
