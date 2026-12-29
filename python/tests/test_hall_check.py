"""Hall checker proofs that do not need a simulation."""

from pathlib import Path

from finder.hall_check import check_hall

ROOT = Path(__file__).resolve().parents[1]


def test_original_hall_is_accepted_as_documented_exception() -> None:
    result = check_hall(ROOT / "halls" / "original.json")
    assert result["accepted"] is True, result["errors"]
    assert result["clearance_m"] is not None
    assert result["clearance_m"] < 0.8
    assert result["clearance_m"] >= 0.55


def test_nested_and_corridor_are_accepted() -> None:
    for name in ("nested", "corridor"):
        result = check_hall(ROOT / "halls" / f"{name}.json")
        assert result["accepted"] is True, (name, result["errors"])
        assert result["clearance_m"] >= 0.8
        assert result["tour"]["worst_s"] < 300


def test_checker_rejects_a_hall_without_photo_positions(tmp_path) -> None:
    import json

    hall = json.loads((ROOT / "halls" / "nested.json").read_text())
    for area in hall["areas"]:
        area["photos"] = []
    path = tmp_path / "no-photos.json"
    path.write_text(json.dumps(hall))
    result = check_hall(path)
    assert result["accepted"] is False
    assert any("no photo positions" in error for error in result["errors"])


def test_six_broken_halls_are_rejected_for_the_intended_reason() -> None:
    expected = {
        "furniture-on-walkway": "clearance",
        "missing-door": "no door",
        "unreachable-room": "not reachable",
        "overlapping-rooms": "overlap",
        "too-narrow-aisle": "clearance",
        "wrong-via": "via",
    }
    for name, needle in expected.items():
        result = check_hall(ROOT / "halls" / "broken" / f"{name}.json")
        assert result["accepted"] is False, name
        joined = " | ".join(result["errors"]).lower()
        assert needle in joined, (name, result["errors"])
        if name == "unreachable-room":
            assert "visibility" not in joined
