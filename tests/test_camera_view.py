"""Automatic camera-view guess for uploaded videos (src/detection/camera_view.py)."""

import numpy as np

from src.detection.camera_view import decide, perspective_ratio, sky_fraction


def test_smooth_sky_counts_but_bright_textured_ground_does_not():
    rng = np.random.default_rng(0)
    sky = np.full((720, 1280, 3), (230, 200, 170), np.uint8)              # pale blue, smooth
    assert sky_fraction(sky) > 0.9
    concrete = rng.integers(150, 255, (720, 1280, 3), dtype=np.uint8)    # bright but full of edges
    assert sky_fraction(concrete) < 0.05


def test_perspective_ratio_from_box_sizes():
    oblique = np.array([[0, y, 40, y + h] for y, h in
                        [(100, 10), (120, 11), (140, 12), (160, 12), (500, 30), (540, 32), (580, 34), (620, 36)]])
    flat = np.array([[0, y, 40, y + 20] for y in range(100, 700, 75)])
    assert perspective_ratio(oblique) > 2.5
    assert abs(perspective_ratio(flat) - 1.0) < 0.05
    assert np.isnan(perspective_ratio(flat[:3]))


def test_decision():
    assert decide(0.6, 1.1, 50)[0] == "oblique"         # sky
    assert decide(0.0, 2.0, 50)[0] == "oblique"         # pole camera aimed down: perspective
    assert decide(0.0, 1.05, 50)[0] == "top_down"
    assert decide(0.04, float("nan"), 0)[0] == "top_down"  # COCO sees no car from above
