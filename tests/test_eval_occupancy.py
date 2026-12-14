"""Scoring logic of tools/evaluation/eval_occupancy.py (no video or model needed)."""

import pytest

from tools.evaluation.eval_occupancy import load_labels, score


def test_score_against_labels():
    labels = {0: {1: 1, 2: 0, 3: 1}, 30: {1: 1, 2: 1, 3: 0}}
    preds = {0: {1: True, 2: False, 3: False}, 30: {1: True, 2: True, 3: True}}
    r = score(labels, preds)
    assert (r["tp"], r["tn"], r["fp"], r["fn"]) == (3, 1, 1, 1)
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["per_frame"] == [{"frame": 0, "gt_occupied": 2, "pred_occupied": 1},
                              {"frame": 30, "gt_occupied": 2, "pred_occupied": 3}]
    assert r["count_error"]["mae"] == pytest.approx(1.0)
    assert {w["slot_id"] for w in r["worst_slots"]} == {3}


def test_out_of_view_and_unreached_frames_are_skipped():
    labels = {0: {1: 1, 2: 0}, 99: {1: 1}}
    preds = {0: {1: True}}  # slot 2 out of view at frame 0; video ended before frame 99
    r = score(labels, preds)
    assert r["n"] == 1 and r["accuracy"] == 1.0
    assert r["skipped_not_visible"] == 2


def test_load_labels(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("frame,slot_id,occupied\n0,1,1\n0,2,0\n72,1,0\n")
    assert load_labels(p) == {0: {1: 1, 2: 0}, 72: {1: 0}}


def test_breakdown_by_series_and_size():
    from tools.evaluation.eval_occupancy import breakdown, slot_groups

    sq = lambda s: [[0, 0], [s, 0], [s, s], [0, s]]
    slots = [{"id": 1, "name": "Slot_A1", "polygon": sq(10)}, {"id": 2, "name": "Slot_M1", "polygon": sq(20)},
             {"id": 3, "name": "Slot_M2", "polygon": sq(30)}]
    groups = slot_groups(slots)
    assert groups["series"] == {1: "A", 2: "M", 3: "M"}
    assert groups["size"] == {1: "1 small / far", 2: "2 medium", 3: "3 large / near"}

    labels = {0: {1: 1, 2: 1, 3: 0}, 1: {1: 1, 2: 1, 3: 0}}
    preds = {0: {1: True, 2: False, 3: False}, 1: {1: True, 2: True, 3: False}}
    b = breakdown(score(labels, preds)["per_slot"], groups["series"])
    assert b["A"]["accuracy"] == 1.0 and b["A"]["slots"] == 1
    assert b["M"]["recall"] == 0.5 and b["M"]["accuracy"] == 0.75 and b["M"]["slots"] == 2
