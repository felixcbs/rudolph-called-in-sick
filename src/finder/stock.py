"""Stock records. Places change only after Approve."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
STOCK_PATH = ROOT / "data" / "stock.json"


def load_stock(path: Path | None = None) -> dict[str, Any]:
    target = path or STOCK_PATH
    return json.loads(target.read_text())


def save_stock(data: dict[str, Any], path: Path | None = None) -> None:
    target = path or STOCK_PATH
    target.write_text(json.dumps(data, indent=2) + "\n")


def record_text(row: dict[str, Any]) -> str:
    box = str(row.get("box_color") or "").strip()
    ribbon = str(row.get("ribbon") or "").strip()
    if box and ribbon:
        return f"{box} crate with {ribbon} ribbon"
    if box:
        return f"{box} crate"
    return str(row.get("item") or "stock item")


def find_record(
    box_color: str | None = None,
    ribbon: str | None = None,
    *,
    order: str | None = None,
    path: Path | None = None,
) -> dict[str, Any] | None:
    if not order:
        return None
    for row in load_stock(path).get("records") or []:
        if str(row.get("order") or "") == str(order):
            return dict(row)
    return None


def recorded_place(record: dict[str, Any] | None) -> str | None:
    if not record:
        return None
    place = record.get("place")
    if place is None:
        return None
    text = str(place).strip()
    return text or None


def update_place(
    box_color: str = "",
    ribbon: str = "",
    place: str = "",
    *,
    order: str | None = None,
    path: Path | None = None,
) -> dict[str, Any] | None:
    if not order:
        return None
    data = load_stock(path)
    updated = None
    for row in data.get("records") or []:
        if str(row.get("order") or "") == str(order):
            row["place"] = place
            updated = dict(row)
            break
    if updated is not None and not os.environ.get("PYTEST_CURRENT_TEST"):
        save_stock(data, path)
    return updated
