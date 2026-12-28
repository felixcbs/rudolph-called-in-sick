"""Planned plant path must follow the marked walkways and miss walls and racks."""

from __future__ import annotations

from finder.plant_map import area_state, render_search_map, shows_finding_icon, visit_label
from finder.plant_path import (
    path_crosses_wall_or_rack,
    path_leaves_walkway,
    path_to_area,
    path_to_transit,
    planned_walk,
)
from finder.plant_planner import AREAS
from finder.plant_scene import START_XY, TRANSIT
from finder.plant_views import area_entry
from finder.plant_walkways import on_walkway


def test_planned_path_never_crosses_a_wall_or_rack() -> None:
    orders = [
        ["staging", "rework", "goods receipt"],
        list(AREAS),
        ["goods receipt", "rework", "staging", "packing", "blocked stock"],
        ["blocked stock", "packing", "rework"],
    ]
    for order in orders:
        path = planned_walk(order, start=START_XY)
        hit = path_crosses_wall_or_rack(path)
        assert hit is None, f"{order} crosses {hit}"
        assert path[0] == START_XY
        assert path_leaves_walkway(path) is False
        if "rework" in order:
            assert TRANSIT["west"] in path


def test_driven_fake_path_never_crosses_a_wall_or_rack() -> None:
    import asyncio

    from finder.plant_search import FakePlantRobot, PlantSearch
    from test_plant_search import MapVision, _photos, _vision_map

    async def run() -> list[tuple[float, float]]:
        photos = _photos()
        robot = FakePlantRobot(photos)
        search = PlantSearch(robot, MapVision(_vision_map(photos)), approve=True)
        await search.run(
            "Find the blue crate with white ribbon for order 2412. Record says staging.",
            ["Probably in rework, otherwise still in goods receipt."],
        )
        return search.driven

    driven = asyncio.run(run())
    assert path_crosses_wall_or_rack(driven) is None
    assert path_leaves_walkway(driven) is False
    assert len(driven) > 6
    assert all(on_walkway(x, y, 0.20) for x, y in driven)


def test_map_before_start_has_names_only() -> None:
    image = render_search_map(
        path_points=[],
        driven=[],
        pose={"x": 0.0, "y": -3.0, "yaw_deg": 90.0},
        visits=[],
        current=None,
        next_area=None,
        show_states=False,
    )
    assert image[:2] == b"\xff\xd8"
    assert visit_label("staging", []) == "staging"
    assert (
        area_state(
            "staging",
            current=None,
            next_area=None,
            empty=[],
            similar=[],
            found=[],
            not_checked=[],
            not_needed=[],
            show_states=False,
        )
        is None
    )


def test_path_to_next_area_does_not_include_later_areas() -> None:
    path = path_to_area("staging", START_XY)
    rework = area_entry("rework")
    goods = area_entry("goods receipt")
    assert rework not in path
    assert goods not in path
    assert path[-1] == area_entry("staging")


def test_path_after_rework_follows_exit_then_goods_receipt() -> None:
    from finder.plant_path import published_path

    pose = (-3.45, 2.1)
    path = published_path(
        pose,
        path_kind="area",
        current_area="rework",
        next_area="goods receipt",
    )
    assert path[0] == pose
    assert TRANSIT["west"] in path
    assert TRANSIT["east"] in path
    assert any(abs(point[1] + 0.1) < 1e-6 and -3.45 <= point[0] <= 3.45 for point in path)
    assert path_crosses_wall_or_rack(path) is None
    assert path_leaves_walkway(path) is False
    samples = [
        (-3.45, 2.1),
        (-3.45, 1.4),
        (-3.45, -0.1),
        (-1.0, -0.1),
        (0.0, -0.1),
        (2.0, -0.1),
        (3.45, -0.1),
        (3.45, 1.2),
        (0.0, -0.1),
        (0.0, -3.0),
    ]
    for sample in samples:
        live = published_path(
            sample,
            path_kind="area",
            current_area="rework",
            next_area="goods receipt",
        )
        assert live[0] == sample
        hit = path_crosses_wall_or_rack(live)
        assert hit is None, f"{sample} crosses {hit}: {live}"
        assert path_leaves_walkway(live) is False


def test_remaining_path_does_not_go_back_to_centre() -> None:
    rework_path = path_to_area("rework", (-3.45, 0.91))
    goods_path = path_to_area("goods receipt", (3.45, 0.46))
    west_path = path_to_area("rework", (-2.0, -0.1))
    assert TRANSIT["centre"] not in rework_path
    assert rework_path[-1] == TRANSIT["west"]
    assert TRANSIT["centre"] not in goods_path
    assert goods_path[-1] == TRANSIT["east"]
    assert TRANSIT["centre"] not in west_path
    assert west_path[-1] == area_entry("rework")
    from_staging = path_to_area("rework", (0.0, -0.1))
    assert TRANSIT["centre"] in from_staging or from_staging[-1] == area_entry("rework")
    exit_path = path_to_transit("rework", (-3.45, 2.1))
    assert exit_path[-1] == TRANSIT["west"]
    assert path_leaves_walkway(exit_path) is False


def test_map_labels_use_visit_and_state_text() -> None:
    image = render_search_map(
        planned=["staging"],
        path_points=path_to_area("staging", START_XY),
        driven=[START_XY, (0.0, -0.1), (0.0, 1.0)],
        pose={"x": 0.0, "y": 1.0, "yaw_deg": 90.0},
        visits=["staging"],
        current="staging",
        next_area="staging",
        empty=[],
        similar=[],
        found=[],
        not_checked=[],
        finding_areas=["staging"],
        show_states=True,
        area_coverage={"staging": 0.88},
        area_labels={"staging": "empty, 3 of 3 photos"},
    )
    assert image[:2] == b"\xff\xd8"
    assert len(image) > 1000
    visits = ["staging", "rework", "goods receipt"]
    assert visit_label("staging", visits) == "staging 1"
    assert visit_label("rework", visits) == "rework 2"
    assert visit_label("goods receipt", visits) == "goods receipt 3"
    assert visit_label("packing", visits) == "packing"
    assert shows_finding_icon("staging", ["staging"], ["staging"]) is False
    assert shows_finding_icon("rework", ["rework"], []) is True
    assert (
        area_state(
            "rework",
            current="staging",
            next_area="rework",
            empty=["staging"],
            similar=[],
            found=[],
            not_checked=[],
            not_needed=[],
            show_states=True,
        )
        == "next"
    )
    assert (
        area_state(
            "packing",
            current=None,
            next_area=None,
            empty=["staging"],
            similar=["rework"],
            found=["goods receipt"],
            not_checked=["packing"],
            not_needed=["packing"],
            show_states=True,
        )
        == "not checked"
    )
