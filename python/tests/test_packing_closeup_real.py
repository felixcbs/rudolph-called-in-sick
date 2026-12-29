"""Real vision on the two packing photos that missed the crate. No simulation."""

from __future__ import annotations

import asyncio
from pathlib import Path

import cv2
import pytest
from dotenv import load_dotenv

from finder.plant_vision import PlantVlmVision, enlarge_crop

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = [
    ROOT / "runs" / "plant" / "20261227T141311Z" / "photos" / "packing_14.jpg",
]


REQUEST = "blue crate with white ribbon"


async def find_target(path: Path) -> bool:
    load_dotenv(ROOT / ".env")
    image = cv2.imread(str(path))
    assert image is not None, path.name
    vision = PlantVlmVision()
    look = await vision.look(image, REQUEST)
    if not look.visible:
        return False
    crop, _box = enlarge_crop(image, look.image_x, look.image_y)
    close = await vision.look(crop, REQUEST, closeup=True)
    return bool(close.visible)


@pytest.mark.parametrize("photo", PHOTOS, ids=[path.name for path in PHOTOS])
@pytest.mark.parametrize("repeat", [1, 2, 3])
def test_packing_photos_find_the_blue_white_crate(photo: Path, repeat: int) -> None:
    if not photo.exists():
        pytest.skip("needs a saved photo from runs/, which is not in Git")
    found = asyncio.run(find_target(photo))
    assert found, f"{photo.name} repeat {repeat} missed the blue crate with the white ribbon"
