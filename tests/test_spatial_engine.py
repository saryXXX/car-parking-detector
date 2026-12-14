"""SpatialEngine rules on hand-built scenes: occupancy hysteresis, dwell, straddling,
lane obstruction, collision / near-miss, and the geometry helpers they rely on."""

import pytest

from src.analytics.spatial_engine import SpatialEngine

FPS = 30.0
# Two side-by-side bays sharing the line x = 200.
SLOTS = [
    {"id": 1, "name": "S1", "polygon": [[100, 100], [200, 100], [200, 300], [100, 300]]},
    {"id": 2, "name": "S2", "polygon": [[200, 100], [300, 100], [300, 300], [200, 300]]},
]
IN_SLOT_1 = (110, 110, 190, 290)
IN_SLOT_2 = (210, 110, 290, 290)
ACROSS_LINE = (150, 110, 250, 290)


def engine(**kw):
    return SpatialEngine(config_path=[dict(s) for s in SLOTS], fps=FPS, **kw)


def car(cid, bbox):
    return {"id": cid, "bbox": bbox}


def run(eng, frames, t0=0.0):
    """frames: list of vehicle lists. Returns the analytics of every frame."""
    return [eng.update(vehs, current_time=t0 + i / FPS) for i, vehs in enumerate(frames)]


# ----------------------------------------------------------------- occupancy

def test_parked_car_occupies_its_slot_only():
    a = run(engine(), [[car(1, IN_SLOT_1)]])[-1]
    assert a["states"] == {1: True, 2: False}
    assert (a["occupied_count"], a["free_count"], a["total_slots"]) == (1, 1, 2)
    assert a["occupancy_rate"] == pytest.approx(50.0)
    assert a["line_straddle_alerts"] == []


def test_hysteresis_holds_state_until_free_threshold():
    eng = engine()  # window 30, free when <= 20 % of the window is occupied
    run(eng, [[car(1, IN_SLOT_1)]] * 30)
    run(eng, [[]] * 23, t0=1.0)  # 7/30 = 23 % occupied: still held
    assert eng.occupancy_state[1] is True
    run(eng, [[]], t0=2.0)       # 6/30 = 20 %: released
    assert eng.occupancy_state[1] is False


def test_brief_detection_dropout_does_not_flip_slot():
    eng = engine()
    frames = [[car(1, IN_SLOT_1)]] * 30 + [[]] * 3 + [[car(1, IN_SLOT_1)]] * 5
    states = [a["states"][1] for a in run(eng, frames)]
    assert all(states)


def test_dwell_time_follows_video_clock():
    eng = engine()
    run(eng, [[car(7, IN_SLOT_1)]] * 61)  # 2 s at 30 fps
    d = eng.dwell_data[1]
    assert d["car_id"] == 7
    assert d["elapsed_seconds"] == pytest.approx(2.0)
    assert eng.dwell_data[2]["occupied_since"] is None


def test_out_of_view_slots_are_not_counted():
    eng = engine()
    eng.set_dynamic_slots([{**SLOTS[0], "is_visible": True}, {**SLOTS[1], "is_visible": False}])
    a = eng.update([car(1, IN_SLOT_2)], current_time=0.0)
    assert a["total_slots"] == 1
    assert a["occupied_count"] == 0


# ----------------------------------------------------------------- straddling

def test_stopped_car_across_line_is_straddling_and_fills_both_slots():
    results = run(engine(), [[car(3, ACROSS_LINE)]] * 20)
    # Both bays count as occupied at once; the alert waits for 0.5 s (frame 15 at 30 fps).
    assert all(r["occupied_count"] == 2 for r in results)
    assert [bool(r["line_straddle_alerts"]) for r in results].index(True) == 15
    alert = results[-1]["line_straddle_alerts"][0]
    assert alert["car_id"] == 3 and sorted(alert["slot_ids"]) == [1, 2]
    assert alert["duration"] == pytest.approx(19 / FPS)


def test_brief_straddle_blip_raises_no_alert():
    eng = engine()
    frames = ([[car(3, ACROSS_LINE)]] * 10 + [[car(3, IN_SLOT_1)]]) * 3  # never 0.5 s in a row
    assert all(r["line_straddle_alerts"] == [] for r in run(eng, frames))


def test_car_driving_across_line_is_not_straddling():
    eng = engine()
    # Rolls down the aisle along the shared line at 10 px per frame (300 px/s), staying
    # across both bays the whole time. (Frames 0-1 have no speed yet and look parked, but
    # that is far shorter than the 0.5 s an alert needs.)
    frames = [[car(3, (150, 100 + 10 * i, 250, 200 + 10 * i))] for i in range(20)]
    assert all(r["line_straddle_alerts"] == [] for r in run(eng, frames))


def test_top_down_tight_parking_is_not_straddling():
    # Bays stacked front to back. Seen from above the bbox IS the footprint, so a car filling
    # its bay exactly has its bottom edge on the line with the bay behind it. The oblique
    # sampling (which includes that bottom edge) would put it in both bays.
    stacked = [{"id": 1, "name": "front", "polygon": [[100, 100], [200, 100], [200, 300], [100, 300]]},
               {"id": 2, "name": "back", "polygon": [[100, 300], [200, 300], [200, 500], [100, 500]]}]
    fills_front = [[car(1, (100, 100, 200, 300))]] * 20
    a = run(SpatialEngine(config_path=[dict(s) for s in stacked], top_down=True), fills_front)[-1]
    assert a["line_straddle_alerts"] == []
    assert a["states"] == {1: True, 2: False}
    # Same scene with the oblique-camera sampling: flagged, which is why top-down differs.
    a = run(SpatialEngine(config_path=[dict(s) for s in stacked]), fills_front)[-1]
    assert a["line_straddle_alerts"]


def test_mask_overlap_uses_the_pixel_mask():
    square = [[110, 110], [190, 110], [190, 290], [110, 290]]
    assert SpatialEngine.slot_mask_overlap(square, SLOTS[0]["polygon"]) == pytest.approx(1.0, abs=0.02)
    straddle = [[150, 110], [250, 110], [250, 290], [150, 290]]
    assert SpatialEngine.slot_mask_overlap(straddle, SLOTS[0]["polygon"]) == pytest.approx(0.5, abs=0.03)


# ----------------------------------------------------------------- lane, tripwire

def test_car_stopped_outside_slots_raises_obstruction_after_threshold():
    eng = engine(obstruction_threshold_sec=1.0)
    lane_car = [car(9, (400, 400, 480, 440))]
    results = run(eng, [lane_car] * 40)  # 1.3 s
    assert results[20]["obstruction_alerts"] == []
    assert results[-1]["obstruction_alerts"][0]["car_id"] == 9


def test_real_footage_without_lane_zones_raises_no_obstruction():
    # Simulations (no lane zones) flag any stopped car outside a slot; on real footage a
    # parked car in a bay missing from the map is not blocking anything.
    lane_car = [car(9, (400, 400, 480, 440))]
    results = run(engine(obstruction_threshold_sec=1.0, lanes_required=True), [lane_car] * 40)
    assert all(r["obstruction_alerts"] == [] for r in results)


def test_tripwire_counts_each_car_once():
    eng = engine()
    run(eng, [[car(1, (100, 400, 130, 420))],    # contact point x = 115, before the line
              [car(1, (150, 400, 180, 420))],    # crossed
              [car(1, (160, 400, 190, 420))],
              [car(2, (300, 400, 330, 420))]])
    assert eng.total_entries == 2


# ----------------------------------------------------------------- collisions

def approach(eng, gap0, step, n, y=500):
    """Two 60x40 cars in the aisle driving at each other, `step` px per frame each."""
    out = []
    for i in range(n):
        x1 = 400 + step * i
        x2 = 400 + 60 + gap0 - step * i
        out.append(eng.update([car(1, (x1, y, x1 + 60, y + 40)), car(2, (x2, y, x2 + 60, y + 40))],
                              current_time=i / FPS))
    return out


def test_fast_head_on_approach_raises_near_miss_then_collision():
    results = approach(engine(), gap0=240, step=5, n=28)
    kinds = [c["type"] for r in results for c in r["collision_alerts"]]
    assert "NEAR_MISS" in kinds
    assert "COLLISION" in kinds
    assert kinds.index("NEAR_MISS") < kinds.index("COLLISION")


def test_oblique_head_on_at_same_depth_still_alerts():
    kinds = [c["type"] for r in approach(engine(oblique=True), gap0=240, step=5, n=28)
             for c in r["collision_alerts"]]
    assert "NEAR_MISS" in kinds


def test_oblique_car_passing_behind_a_parked_one_is_no_near_miss():
    # Commercial-lot case: a 90x48 car parked outside any bay, and a car driving down the
    # aisle just behind it (bottom edge 12 px higher = further from the camera). On screen
    # their ground bands touch and the gap closes fast; on the ground they never meet.
    eng = engine(oblique=True)
    parked = (240, 336, 330, 384)
    results = [eng.update([car(12, parked), car(606, (20 + 4 * i, 330, 120 + 4 * i, 372))],
                          current_time=i / FPS) for i in range(40)]
    assert all(r["collision_alerts"] == [] for r in results)


def test_slow_creep_raises_nothing():
    # 45 px/s combined: over the 15-frame window the gap shrinks by 21 px (> the 20 px
    # distance gate), so only the 50 px/s closing-speed gate keeps this quiet. Cars end up
    # inside the contact distance, like a parking manoeuvre next to another car.
    results = approach(engine(), gap0=60, step=0.75, n=40)
    assert all(r["collision_alerts"] == [] for r in results)


def test_cars_parked_side_by_side_never_alert():
    results = run(engine(), [[car(1, IN_SLOT_1), car(2, IN_SLOT_2)]] * 60)
    assert all(r["collision_alerts"] == [] for r in results)


def test_time_to_overlap_swept_boxes():
    a, b = (0, 0, 10, 10), (30, 0, 40, 10)
    assert SpatialEngine.time_to_overlap(a, (10, 0), b, (0, 0), horizon=5, margin=0) == pytest.approx(2.0)
    assert SpatialEngine.time_to_overlap(a, (10, 0), b, (0, 0), horizon=1, margin=0) is None
    assert SpatialEngine.time_to_overlap(a, (-10, 0), b, (0, 0), horizon=5, margin=0) is None  # moving apart
    assert SpatialEngine.time_to_overlap(a, (10, 0), (30, 50, 40, 60), (0, 0), horizon=5, margin=0) is None
    assert SpatialEngine.time_to_overlap(a, (0, 0), (5, 5, 15, 15), (0, 0), horizon=5, margin=0) == 0.0
    # Margin lets them "touch" earlier: 20 px gap, 2 px margin each side -> 16 px at 10 px/s.
    assert SpatialEngine.time_to_overlap(a, (10, 0), b, (0, 0), horizon=5, margin=2) == pytest.approx(1.6)


def test_config_dict_shape_loads_scale_and_lanes(tmp_path):
    import json
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"px_per_metre": 42.0, "slots": SLOTS,
                                "lane_zones": [{"id": 1, "name": "L", "polygon": [[0, 0], [9, 0], [9, 9]]}]}))
    eng = SpatialEngine(config_path=str(path))
    assert eng.px_per_metre == 42.0 and len(eng.slots) == 2 and len(eng.lane_zones) == 1


def test_duplicate_detection_does_not_take_the_slot_from_the_parked_car():
    eng = engine()
    run(eng, [[car(1, IN_SLOT_1)]] * 10)
    # A partial duplicate box over the same car, listed AFTER it (used to win the slot).
    ghost = car(99, (120, 200, 180, 290))
    run(eng, [[car(1, IN_SLOT_1), ghost]] * 3, t0=1.0)
    assert eng.dwell_data[1]["car_id"] == 1


def test_slot_goes_to_the_car_covering_it_most():
    eng = engine()
    a = run(eng, [[car(5, (180, 110, 260, 290)), car(6, IN_SLOT_1)]])[-1]  # 5 mostly in slot 2
    assert eng.dwell_data[1]["car_id"] == 6 and a["states"][1]


# ------------------------------------------------- calibrated oblique camera (metres)

def calibrated_engine(tmp_path, m_per_px_x=0.05, m_per_px_y=0.125, **kw):
    """Oblique engine whose config maps the image to metres (x / 20, y / 8 by default:
    depth is compressed on screen, like a camera looking across a lot)."""
    import json
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"slots": SLOTS, "ground_homography": {
        "image_to_metres": [[m_per_px_x, 0, 0], [0, m_per_px_y, 0], [0, 0, 1]]}}))
    return SpatialEngine(config_path=str(path), fps=FPS, oblique=True, **kw)


def test_calibrated_head_on_approach_alerts_with_ground_distance(tmp_path):
    results = approach(calibrated_engine(tmp_path), gap0=240, step=5, n=28)
    kinds = [c["type"] for r in results for c in r["collision_alerts"]]
    assert "NEAR_MISS" in kinds and "COLLISION" in kinds
    assert kinds.index("NEAR_MISS") < kinds.index("COLLISION")
    assert all("dist_m" in c for r in results for c in r["collision_alerts"])


def test_calibrated_car_passing_behind_is_metres_away_even_without_the_pixel_gate(tmp_path):
    eng = calibrated_engine(tmp_path)
    eng.OBLIQUE_SAME_DEPTH = 10.0  # pixel depth gate off: only the metres can stop it
    parked = (240, 336, 330, 384)
    # 32 px higher on screen = 4 m further on the ground; on screen the ground bands overlap.
    results = [eng.update([car(12, parked), car(606, (20 + 4 * i, 312, 120 + 4 * i, 352))],
                          current_time=i / FPS) for i in range(60)]
    assert all(r["collision_alerts"] == [] for r in results)


def test_far_from_the_camera_metres_are_not_used(tmp_path):
    # 0.3 m per pixel: box jitter would look like motion, so the pixel rule applies instead.
    eng = calibrated_engine(tmp_path, m_per_px_x=0.3, m_per_px_y=0.3)
    jitter = [0, 3, -2, 2, -3, 1]
    results = [eng.update([car(1, (100 + jitter[i % 6], 100, 130 + jitter[i % 6], 120)),
                           car(2, (133 - jitter[i % 6], 100, 163 - jitter[i % 6], 120))],
                          current_time=i / FPS) for i in range(60)]
    assert all(r["collision_alerts"] == [] for r in results)
    v = {"id": 9, "bbox": (100, 100, 130, 120)}
    eng.update([v], current_time=3.0)
    assert v["ground_m_per_px"] == pytest.approx(0.3)


def test_same_vehicle_detects_a_duplicate_box_not_two_neighbours():
    whole, roof = (1110, 365, 1257, 426), (1108, 350, 1261, 409)  # commercial lot, one car
    assert SpatialEngine.same_vehicle(whole, roof)
    assert not SpatialEngine.same_vehicle(IN_SLOT_1, IN_SLOT_2)              # side by side
    assert not SpatialEngine.same_vehicle((100, 100, 160, 140), (100, 200, 160, 240))  # one behind the other
