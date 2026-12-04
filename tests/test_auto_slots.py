"""Empty-bay inference between parked cars (tools/auto_slots_oblique.fill_row_gaps)."""

import numpy as np
import pytest

from tools.auto_slots_oblique import fill_row_gaps


def bay(cx, cy, w=20, h=30):
    return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                     [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], np.float32)


def row(xs, y=100):
    return [bay(x, y) for x in xs]


def centres(polys):
    return sorted((round(float(p.mean(0)[0])), round(float(p.mean(0)[1]))) for p in polys)


def test_fills_exactly_the_missing_bays_of_a_row():
    pitch = 25
    parked = [0, 1, 2, 4, 5, 8, 9, 10]          # bays 3, 6, 7 are empty
    new = fill_row_gaps(row([100 + pitch * i for i in parked]))
    assert centres(new) == [(175, 100), (250, 100), (275, 100)]


def test_full_rows_and_the_opposite_row_get_nothing():
    # Head-to-head double row: the facing car is further than the side neighbour, so no
    # "gap" is ever looked for across the aisle.
    xs = [100 + 25 * i for i in range(8)]
    assert fill_row_gaps(row(xs, 100) + row(xs, 145)) == []


def test_cross_aisle_between_two_rows_is_not_filled():
    # 2.5 bays between the two halves: not a whole number of bays, so it is a road.
    xs = [100 + 25 * i for i in range(5)] + [100 + 25 * 4 + 62.5 + 25 * i for i in range(5)]
    assert fill_row_gaps(row(xs)) == []


def test_slanted_perspective_row_and_skip_callback():
    # Row going into the distance: spacing and size shrink smoothly, direction is diagonal.
    t = [0, 1, 2, 3, 5, 6, 7]                      # bay 4 empty
    polys = [bay(100 + 30 * k, 300 - 20 * k, w=20 - k, h=28 - k) for k in t]
    new = fill_row_gaps(polys, snap=0.35)
    assert len(new) == 1
    assert new[0].mean(0) == pytest.approx([220, 220], abs=6)
    assert fill_row_gaps(polys, snap=0.35, skip=lambda c: True) == []


# ----------------------------------------------------------------- painted lines

def test_painted_ladder_gives_one_bay_per_pair_of_lines():
    import cv2
    from tools.painted_bays import painted_bays
    img = np.full((720, 1280, 3), 70, np.uint8)            # asphalt
    xs = [200 + 40 * i for i in range(10) if i != 6]       # line 6 hidden under a car
    for x in xs:
        cv2.line(img, (x, 300), (x + 10, 360), (235, 235, 235), 3)
    cv2.rectangle(img, (600, 100), (900, 200), (230, 230, 230), -1)  # a white roof: no bays
    bays = painted_bays(img, out_width=1280, min_len_frac=0.03, max_len_frac=0.1)
    assert len(bays) == 9                                   # 8 gaps, the double one split in 2
    centres = sorted(float(b.mean(0)[0]) for b in bays)
    assert centres[0] == pytest.approx(225, abs=6) and centres[-1] == pytest.approx(545, abs=6)


def test_ground_mask_needs_enough_vehicles():
    from src.motion_compensator import CameraMotionCompensator
    g = CameraMotionCompensator()
    boxes = [(100 + 60 * i, 400, 140 + 60 * i, 430) for i in range(10)]
    m = g._ground_mask((360, 640), boxes, 0.5)
    assert m is not None and m[207, 60] == 255 and m[20, 600] == 0
    assert g._ground_mask((360, 640), boxes[:3], 0.5) is None   # too few cars: whole image
