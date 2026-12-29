"""Plant stock label rules. No network."""

from __future__ import annotations

from finder.plant_policy import PlantPolicy
from finder.plant_vision import PlantObservedObject


def _crate(color: str, ribbon: str, confidence: float = 0.9) -> PlantObservedObject:
    return PlantObservedObject(
        type="crate",
        box_color=color,
        ribbon=ribbon,
        barrel_state="none",
        partly_hidden=False,
        confidence=confidence,
        evidence=f"{color} box {ribbon} strip",
    )


def test_box_without_ribbon_is_not_stock() -> None:
    policy = PlantPolicy()
    decisions = policy.classify([_crate("brown", "none")], "goods receipt")
    assert [item.kind for item in decisions] == ["box_without_label"]


def test_known_labels_include_yellow_as_gold() -> None:
    policy = PlantPolicy()
    decisions = policy.classify([_crate("blue", "yellow")], "rework")
    assert decisions[0].kind == "labelled_crate"
    assert decisions[0].ribbon == "gold"


def test_unknown_label_needs_second_look_then_stays_unclear() -> None:
    policy = PlantPolicy()
    first = policy.classify([_crate("green", "white")], "staging")
    assert first[0].kind == "unclear_label"
    assert first[0].needs_second_look is True
    second = policy.classify([_crate("green", "white")], "staging", second_look=True)
    assert second[0].kind == "unclear_label"
    assert second[0].needs_second_look is False
    assert "stock" not in second[0].reason
