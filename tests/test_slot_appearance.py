"""Training-free occupancy from appearance (src/slots/slot_appearance.py) and the engine's
"either" mode (detected car OR the bay does not look like empty asphalt)."""

import numpy as np

from src.slots.slot_appearance import AsphaltClassifier
from src.analytics.spatial_engine import SpatialEngine


def bays(n=10, w=40, h=80):
    return [{"id": i + 1, "name": f"S{i + 1}",
             "polygon": [[20 + 50 * i, 100], [20 + 50 * i + w, 100], [20 + 50 * i + w, 100 + h],
                         [20 + 50 * i, 100 + h]]} for i in range(n)]


def lot(parked):
    rng = np.random.default_rng(0)
    img = (rng.normal(90, 4, (300, 560, 3))).clip(0, 255).astype(np.uint8)  # asphalt, a bit noisy
    colours = [(240, 240, 240), (20, 20, 20), (30, 30, 200)]               # white, black, red car
    for k, i in enumerate(parked):
        x = 20 + 50 * i
        img[105:175, x + 3:x + 37] = colours[k % 3]
    return img


def test_cars_of_any_colour_read_occupied_and_asphalt_reads_empty():
    parked = [1, 4, 7]
    p = AsphaltClassifier().predict(lot(parked), bays())
    assert all(p[i + 1] > 0.9 for i in parked)
    assert all(p[i + 1] < 0.1 for i in range(10) if i not in parked)


def test_too_few_or_too_small_bays_give_no_opinion():
    assert AsphaltClassifier().predict(lot([1]), bays(n=4)) == {}
    tiny = bays(w=2, h=2)
    assert AsphaltClassifier().predict(lot([1]), tiny) == {}


def test_either_mode_counts_an_undetected_car():
    img = lot([1])
    eng = SpatialEngine(config_path=bays(), occupancy_mode="either", slot_classifier=AsphaltClassifier())
    for i in range(30):
        a = eng.update([], current_time=i / 30, frame=img)   # the detector sees nothing
    assert a["states"][2] is True and a["states"][1] is False
