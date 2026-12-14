"""Keyframe GMC on synthetic frames with a known camera shift."""

import cv2
import numpy as np
import pytest

from src.detection.motion_compensator import CameraMotionCompensator

W, H = 1280, 720


def textured_scene(seed=0, size=(H + 200, W + 200)):
    """A larger 'ground' image full of corners for ORB; frames are crops of it."""
    rng = np.random.default_rng(seed)
    img = np.full((*size, 3), 90, np.uint8)
    for _ in range(600):
        x, y = int(rng.integers(0, size[1])), int(rng.integers(0, size[0]))
        w, h = int(rng.integers(8, 40)), int(rng.integers(8, 40))
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    return img


def view(scene, ox, oy):
    """Camera looking at the scene with its top-left at (100 + ox, 100 + oy)."""
    return scene[100 + oy:100 + oy + H, 100 + ox:100 + ox + W].copy()


def test_recovers_camera_pan():
    scene = textured_scene()
    gmc = CameraMotionCompensator()
    gmc.update(view(scene, 0, 0))
    # Camera moves right/down by (30, 12) px -> the ground moves left/up in the image.
    H_acc = gmc.update(view(scene, 30, 12))
    assert H_acc[0, 2] == pytest.approx(-30, abs=1.5)
    assert H_acc[1, 2] == pytest.approx(-12, abs=1.5)
    assert gmc.camera_dx == pytest.approx(-30, abs=1.5)


def test_slow_drift_accumulates_against_keyframe():
    # The failure mode that motivated the keyframe: many tiny steps must not be lost.
    scene = textured_scene(seed=1)
    gmc = CameraMotionCompensator()
    for i in range(0, 21):
        gmc.update(view(scene, i, 0))  # 1 px per frame
    assert gmc.total_dx == pytest.approx(-20, abs=1.5)


def test_featureless_frame_keeps_last_estimate():
    scene = textured_scene(seed=2)
    gmc = CameraMotionCompensator()
    gmc.update(view(scene, 0, 0))
    gmc.update(view(scene, 10, 0))
    before = gmc.accumulated_H.copy()
    gmc.update(np.zeros((H, W, 3), np.uint8))  # lens covered / black frame
    np.testing.assert_allclose(gmc.accumulated_H, before, atol=1e-4)


def test_transform_polygons_moves_slots_and_flags_out_of_view():
    gmc = CameraMotionCompensator()
    gmc.accumulated_H = np.array([[1, 0, -50], [0, 1, 20], [0, 0, 1]], np.float32)
    slots = [
        {"id": 1, "name": "in", "polygon": [[100, 100], [200, 100], [200, 200], [100, 200]]},
        {"id": 2, "name": "gone", "polygon": [[2000, 100], [2100, 100], [2100, 200], [2000, 200]]},
    ]
    out = {s["id"]: s for s in gmc.transform_polygons(slots, frame_width=W, frame_height=H)}
    assert out[1]["polygon"][0] == [50, 120]
    assert out[1]["centroid"] == (100, 170)
    assert out[1]["is_visible"] and not out[2]["is_visible"]
    assert gmc.transform_polygons([], W, H) == []
