"""Load expected items and search points from YAML config files."""

from __future__ import annotations

from pathlib import Path

from finder.events import ExpectedItem, SearchPoint

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


def _parse_simple_yaml_list(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- "):
            if current:
                rows.append(current)
            current = {}
            line = line[2:]
        if current is None or ":" not in line:
            continue
        key, value = line.split(":", 1)
        current[key.strip()] = value.strip()
    if current:
        rows.append(current)
    return rows


def load_expected_items(path: Path | None = None) -> list[ExpectedItem]:
    rows = _parse_simple_yaml_list(path or CONFIG_DIR / "expected_items.yaml")
    return [
        ExpectedItem(
            item_id=row["item_id"],
            description=row["description"],
            expected_qty=int(row.get("expected_qty", "1")),
        )
        for row in rows
    ]


def load_search_points(path: Path | None = None) -> list[SearchPoint]:
    rows = _parse_simple_yaml_list(path or CONFIG_DIR / "search_points.yaml")
    return [SearchPoint(point_id=row["point_id"], name=row["name"]) for row in rows]
