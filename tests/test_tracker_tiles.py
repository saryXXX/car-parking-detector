"""Far-band tiling geometry and de-duplication (no model needed)."""

import numpy as np
import pytest

from src.detection.tracker import VehicleTracker


def tracker(band=(0.27, 0.52)):
    return VehicleTracker(far_band=band, tile_px=640)


def test_tiles_cover_band_full_width_with_overlap():
    t = tracker()
    corners = t.far_tiles((2160, 3840))
    ys = {y for _, y in corners}
    xs = sorted({x for x, _ in corners})
    # Band 583-1123 px fits in one 640 px row starting at the band top.
    assert ys == {int(0.27 * 2160)}
    assert xs[0] == 0 and xs[-1] == 3840 - 640
    assert all(b - a <= 512 for a, b in zip(xs, xs[1:]))  # >= 20 % overlap


def test_tall_band_gets_several_rows_inside_frame():
    corners = tracker((0.1, 0.9)).far_tiles((2160, 3840))
    ys = sorted({y for _, y in corners})
    assert len(ys) > 1 and ys[0] == 216 and ys[-1] + 640 <= 2160


def test_band_at_bottom_is_clamped_to_frame():
    corners = tracker((0.9, 1.0)).far_tiles((2160, 3840))
    assert {y for _, y in corners} == {2160 - 640}


def test_only_detections_missed_by_full_frame_are_added():
    full = np.array([[100, 100, 140, 120]], np.float32)
    tiles = np.array([
        [101, 101, 139, 119],   # same car (IoU ~0.9)
        [125, 105, 150, 118],   # centre inside the full-frame box: part of the same car
        [300, 100, 320, 112],   # new far car
    ], np.float32)
    assert VehicleTracker.new_far_detections(tiles, full).tolist() == [False, False, True]
    assert VehicleTracker.new_far_detections(tiles, np.zeros((0, 4), np.float32)).all()


def test_tiling_only_used_with_a_larger_original_frame():
    t = tracker()
    called = []
    t._track_tiled = lambda frame, full: called.append(full.shape) or []
    t.load_model = lambda: (_ for _ in ()).throw(RuntimeError("full-frame path"))
    small = np.zeros((720, 1280, 3), np.uint8)
    t.track(small, full_frame=np.zeros((2160, 3840, 3), np.uint8))
    assert called == [(2160, 3840, 3)]
    try:
        t.track(small, full_frame=small)  # 720p source: nothing to gain, normal path
    except RuntimeError as e:
        assert "full-frame path" in str(e)


def test_young_track_inside_established_car_is_dropped():
    t = VehicleTracker(fps=10)  # ghost window = 5 frames
    parked = {"id": 1, "bbox": (100, 100, 200, 150)}
    for _ in range(6):
        assert t._drop_ghosts([dict(parked)]) == [parked]
    ghost = {"id": 2, "bbox": (110, 105, 160, 145)}       # partial box on the same car
    other = {"id": 3, "bbox": (400, 100, 500, 150)}       # new car elsewhere
    out = t._drop_ghosts([dict(parked), ghost, other])
    assert [v["id"] for v in out] == [1, 3]
    # A real car that stays is shown once it is old enough.
    for _ in range(4):
        out = t._drop_ghosts([dict(parked), ghost])
    assert [v["id"] for v in out] == [1, 2]


def test_far_band_estimate_skips_sources_no_larger_than_the_pipeline():
    t = tracker()
    t._load_tiled = lambda: (_ for _ in ()).throw(RuntimeError("must not load a model"))
    small = np.zeros((720, 1280, 3), np.uint8)
    assert t.estimate_far_band(small, small) is None
    assert t.estimate_far_band(small, None) is None


def test_far_band_follows_the_camera():
    from src.analytics.pipeline import FramePipeline
    band = (0.3, 0.6)
    assert FramePipeline.band_in_view(band, np.eye(3), 720, 1280) == pytest.approx(band)
    down = np.array([[1, 0, 0], [0, 1, 72], [0, 0, 1]], np.float64)     # ground moved 10 % down
    assert FramePipeline.band_in_view(band, down, 720, 1280) == pytest.approx((0.4, 0.7))
    gone = np.array([[1, 0, 0], [0, 1, 800], [0, 0, 1]], np.float64)    # lot left the view
    assert FramePipeline.band_in_view(band, gone, 720, 1280) is None
