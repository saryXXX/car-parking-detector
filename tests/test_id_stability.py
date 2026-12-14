import pytest

from tools.evaluation.eval_id_stability import always_parked, stability


def test_always_parked_needs_occupied_in_every_frame():
    labels = {0: {1: 1, 2: 1, 3: 0}, 30: {1: 1, 2: 0, 3: 0}, 60: {1: 1, 2: 1}}
    assert always_parked(labels) == [1]


def test_stability_counts_ids_and_switches():
    seq = {
        1: [5, 5, None, 5, 5, 5],      # one ID through a dropout: stable
        2: [7, 7, 9, 9, 7, 7],         # 2 IDs, 2 switches (7->9->7)
        3: [None] * 6,                 # never tracked
    }
    r = stability(seq, fps=6.0)        # 6 frames = 1 s
    assert r["parked_slots"] == 3 and r["never_tracked"] == 1
    assert r["single_id_share"] == pytest.approx(0.5)
    assert r["mean_ids_per_car"] == pytest.approx(1.5)
    assert r["switches_per_car_per_min"] == pytest.approx((0 + 2) / 2 / (1 / 60))
    assert r["per_slot"]["2"] == {"distinct_ids": 2, "switches": 2, "coverage": 1.0}
