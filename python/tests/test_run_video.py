"""Combined video layout keeps the hall uncovered."""

import numpy as np

from finder.run_video import COMBINED_SIZE, LABEL, combine_views


def test_combined_layout_is_16_9_and_keeps_hall_visible() -> None:
    hall = np.full((200, 300, 3), 90, dtype=np.uint8)
    hall[20:40, 20:40] = (0, 255, 0)
    robot = np.full((90, 160, 3), 40, dtype=np.uint8)
    robot[:, :] = (0, 0, 255)
    canvas = combine_views(hall, robot, hall_name="original", result="found goods receipt")
    assert canvas.shape[1] == COMBINED_SIZE[0]
    assert canvas.shape[0] == COMBINED_SIZE[1]
    assert abs(canvas.shape[1] / canvas.shape[0] - 16 / 9) < 1e-6
    # Robot panel sits on the right; the left hall area must still contain hall pixels.
    left = canvas[80:500, 20:1100]
    assert int(left[:, :, 1].max()) >= 80
    right = canvas[300:800, 1400:1880]
    assert int(right[:, :, 2].max()) >= 200
    assert LABEL == "re-rendered from recorded poses and joints"
