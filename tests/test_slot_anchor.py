"""Re-anchoring an auto slot map on its parked cars (src/slots/slot_anchor.py)."""

import cv2
import numpy as np
import pytest

from src.slots.slot_anchor import SlotAnchor, anchor_slots_of, ground_point, maybe_anchor


def slot_at(i, x, y):
    return {"id": i, "name": f"Slot_P{i}", "polygon": [[x - 10, y - 4], [x + 10, y - 4], [x + 10, y + 4], [x - 10, y + 4]]}


def car_on(pt, w=40, h=30):
    """A detection whose ground point (src.slots.slot_anchor.ground_point) is `pt`."""
    x, y = pt
    y2 = y + 0.15 * h
    return {"id": 0, "bbox": (x - w / 2, y2 - h, x + w / 2, y2)}


GRID = [(100 + 60 * c, 200 + 45 * r) for r in range(5) for c in range(8)]
SLOTS = [slot_at(i, x, y) for i, (x, y) in enumerate(GRID, 1)]


def test_ground_point_helper_roundtrip():
    assert ground_point(car_on((300, 400))["bbox"]) == pytest.approx([300, 400])


def test_recovers_drift_and_ignores_moving_cars():
    # GMC says identity, but the ground actually moved: shift (+9, -6) plus a slight shear.
    true = np.array([[1.0, 0.03, 9.0], [0.0, 1.0, -6.0], [0.0, 0.0, 1.0]])
    cars = [car_on(p) for p in cv2.perspectiveTransform(np.float64(GRID).reshape(-1, 1, 2), true).reshape(-1, 2)]
    cars = cars[:30]                                                          # 10 bays empty now
    cars += [car_on((150 + 37 * k, 230 + 11 * k)) for k in range(6)]          # cars driving through
    a = SlotAnchor(SLOTS)
    for _ in range(3):  # converges over a few frames (each step matches within half a car)
        H = a.update(np.eye(3), cars)
    got = cv2.perspectiveTransform(np.float64(GRID).reshape(-1, 1, 2), H).reshape(-1, 2)
    want = cv2.perspectiveTransform(np.float64(GRID).reshape(-1, 1, 2), true).reshape(-1, 2)
    assert np.abs(got - want).max() < 1.5


def test_too_few_matches_keeps_the_gmc_homography():
    a = SlotAnchor(SLOTS)
    H = np.array([[1, 0, 5], [0, 1, 2], [0, 0, 1]], np.float64)
    assert np.allclose(a.update(H, [car_on(GRID[0])]), H)


def test_only_maps_with_enough_parked_car_slots_are_anchored():
    painted = [{"id": 99, "name": "Slot_L1", "polygon": [[0, 0], [5, 0], [5, 5]]}]
    assert len(anchor_slots_of(SLOTS + painted)) == len(SLOTS)
    assert maybe_anchor(SLOTS, enabled=False) is None
    assert maybe_anchor(SLOTS[:5], enabled=True) is None
    assert maybe_anchor(SLOTS, enabled=True) is not None
