"""Policy tests: presents only, synonyms, second look, unknown after two frames."""

from __future__ import annotations

from finder.config import load_expected_items
from finder.policy import Policy, canonical_color
from finder.vision import ObservedObject

ITEMS = load_expected_items()


def _obj(**kwargs: object) -> ObservedObject:
    payload = {
        "type": "present",
        "main_color": "red",
        "ribbon": "gold",
        "partly_hidden": False,
        "confidence": 0.9,
        "evidence": "red box gold strips",
    }
    payload.update(kwargs)
    return ObservedObject.model_validate(payload)


def test_policy_ignores_sofa_even_if_grey() -> None:
    policy = Policy(ITEMS)
    sofa = _obj(
        type="sofa",
        main_color="grey",
        ribbon="none",
        evidence="plain grey sofa blocks",
    )
    assert policy.observe([sofa], "sofa") == []


def test_gold_and_yellow_are_synonyms() -> None:
    assert canonical_color("gold") == canonical_color("yellow")
    policy = Policy(ITEMS)
    red = _obj(ribbon="yellow")
    decisions = policy.observe([red], "tree")
    assert decisions[0].item_id == "red_gold"
    assert decisions[0].status == "found"


def test_unknown_requires_two_frames() -> None:
    policy = Policy(ITEMS)
    yellow = _obj(
        main_color="yellow",
        ribbon="purple",
        evidence="yellow box purple strips",
    )
    first = policy.observe([yellow], "sofa")
    second = policy.observe([yellow], "sofa")
    assert first == []
    assert len(second) == 1
    assert second[0].status == "unknown"
    assert second[0].item_id == "yellow_purple"


def test_low_confidence_present_requires_second_look() -> None:
    policy = Policy(ITEMS)
    weak = _obj(confidence=0.55)
    first = policy.observe([weak], "tree")
    assert first[0].needs_second_look is True
    assert first[0].status == "uncertain"
    second = policy.observe([weak], "tree", second_look=True)
    assert second[0].needs_second_look is False
    assert second[0].status == "uncertain"


def test_matching_present_is_found() -> None:
    policy = Policy(ITEMS)
    red = _obj()
    decisions = policy.observe([red], "tree")
    assert decisions[0].item_id == "red_gold"
    assert decisions[0].status == "found"


def test_duplicate_presents_in_one_photo_are_merged() -> None:
    policy = Policy(ITEMS)
    first = _obj(main_color="blue", ribbon="white", evidence="blue box white strip")
    second = _obj(
        main_color="blue",
        ribbon="white",
        partly_hidden=True,
        confidence=0.75,
        evidence="second blue box partly behind",
    )
    decisions = policy.observe([first, second], "fireplace")
    assert len(decisions) == 1
    assert decisions[0].item_id == "blue_white"
    assert decisions[0].status == "found"


def test_unknown_needs_two_of_three_photos() -> None:
    policy = Policy(ITEMS)
    yellow = _obj(
        main_color="yellow",
        ribbon="purple",
        evidence="yellow box purple strips",
    )
    one = policy.observe_photos([[yellow], [], []], "sofa")
    two = policy.observe_photos([[yellow], [yellow], []], "sofa")
    assert one == []
    assert two[0].item_id == "yellow_purple"
    assert two[0].status == "unknown"


def test_second_look_only_if_all_photos_are_below_confidence() -> None:
    policy = Policy(ITEMS)
    weak = _obj(confidence=0.55)
    strong = _obj(confidence=0.91)
    mixed = policy.observe_photos([[weak], [strong], [weak]], "tree")
    assert mixed[0].status == "found"
    assert mixed[0].needs_second_look is False
    policy = Policy(ITEMS)
    low = policy.observe_photos([[weak], [weak], [weak]], "tree")
    assert low[0].needs_second_look is True
