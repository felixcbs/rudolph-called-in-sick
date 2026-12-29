"""Stop words and stock lookup. No simulation."""

from __future__ import annotations

from finder.chat_command import is_stop
from finder.plant_planner import PlantPlanner
from finder.speak import thing_name
from finder.stock import find_record, recorded_place


def test_stop_words_need_no_model() -> None:
    for word in ("stop", "Stop!", "halt", "stopp", "wait", "warte."):
        assert is_stop(word)
    for text in ("do not stop", "continue", "stop at staging"):
        assert not is_stop(text)


def test_stock_records() -> None:
    blue = find_record(order="2412")
    gold = find_record(order="2413")
    assert recorded_place(blue) == "staging"
    assert recorded_place(gold) == "goods receipt"
    assert find_record(order="missing") is None


def test_thing_name_drops_the_search_words() -> None:
    assert thing_name("find Santa") == "Santa"
    assert thing_name("Find Santa") == "Santa"
    assert "Find Santa" not in thing_name("find Santa")


def test_planner_has_no_staging_default() -> None:
    planner = PlantPlanner()
    assert planner.recorded_place == ""
    assert planner.priorities.get("staging") == planner.priorities.get("rework")
