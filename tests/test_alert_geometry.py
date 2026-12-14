import numpy as np
import pytest

from src.collision.alert_geometry import assess, features

T = np.round(np.arange(-1.0, 0.501, 0.08), 3)
W = 60.0  # car width in px


def box(cx, cy):
    """Oblique view: the ground point is the bottom-centre."""
    return [cx - W / 2, cy - 40, cx + W / 2, cy]


def track(path_a, path_b):
    return {"A": [[t, *box(*path_a(t))] for t in T], "B": [[t, *box(*path_b(t))] for t in T]}


def parked(t):
    return 500.0, 400.0


def test_car_driving_past_a_parked_one_is_ruled_out():
    passing = track(parked, lambda t: (500 + 150 * t, 400 - 1.5 * W))  # one and a half widths away, sideways
    out = assess(passing)
    assert out["verdict"] == "false_alarm"
    assert out["features"]["miss"] == pytest.approx(1.5, abs=0.05)
    assert "passage" in out["reason"]


def test_car_heading_into_a_parked_one_is_kept():
    out = assess(track(parked, lambda t: (500 + 1.2 * W - 60 * t, 400 - 0.1 * W)))
    assert out["verdict"] == "keep"
    assert out["features"]["closing"] > 0 and out["features"]["miss"] < 0.2


def test_camera_pan_moves_both_cars_and_cancels_out():
    pan = 200.0  # px / s, same shift for both cars
    still = track(lambda t: (500 + pan * t, 400), lambda t: (500 + 1.3 * W + pan * t, 400))
    out = assess(still)
    assert out["verdict"] == "false_alarm"  # no relative motion
    assert out["features"]["rel_speed"] < 0.05


def test_distances_are_in_car_widths_not_pixels():
    near = features(track(parked, lambda t: (500 + 150 * t, 400 - 1.5 * W)))
    far = features({k: [[r[0], *(v / 3 for v in r[1:])] for r in rows]
                    for k, rows in track(parked, lambda t: (500 + 150 * t, 400 - 1.5 * W)).items()})
    assert far["miss"] == pytest.approx(near["miss"], abs=1e-6)


def test_top_down_uses_the_box_centre():
    # B passes level with A's centre but its box bottom is lower: only the centre gives miss = 0.
    tr = {"A": [[t, 470, 360, 530, 440] for t in T],
          "B": [[t, 400 + 50 * t, 330, 460 + 50 * t, 470] for t in T]}
    assert features(tr, "top_down")["miss"] == pytest.approx(0.0, abs=1e-6)
    assert features(tr, "oblique")["miss"] > 0.1


def test_too_few_shared_samples_is_unknown():
    assert assess({"A": [[0.0, *box(1, 1)]], "B": [[0.0, *box(2, 2)]]})["verdict"] == "unknown"
    assert assess({})["verdict"] == "unknown"
