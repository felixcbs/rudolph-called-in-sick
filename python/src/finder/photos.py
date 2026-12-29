"""Tiny synthetic JPEGs for the mock photo endpoint."""

from __future__ import annotations

import cv2
import numpy as np


def solid_jpeg(color_bgr: tuple[int, int, int], label: str) -> bytes:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[:, :] = color_bgr
    cv2.putText(
        image,
        label,
        (16, 128),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("Failed to encode mock JPEG")
    return encoded.tobytes()
