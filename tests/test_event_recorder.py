"""Event recorder: frame records -> event-log rows, and keyframes of collision alerts."""

import cv2
import numpy as np
import pytest

from src.events.event_log import EventLog
from src.events.event_recorder import EventRecorder, RunViewer, badge, crop_box
from src.analytics.incident_log import IncidentLog

FPS = 10.0


def rec(occupied=(), dwell=None, entries=0, collisions=(), straddles=()):
    return {"occupied": list(occupied), "dwell": dwell or {}, "entries": entries,
            "collisions": list(collisions), "straddles": list(straddles), "obstructions": []}


@pytest.fixture
def setup(tmp_path):
    log = EventLog(tmp_path / "events.db", tmp_path / "events")
    run = log.start_run("clip.mp4", "video")
    incidents = IncidentLog()
    reviewed = []
    recorder = EventRecorder(log, run, incidents, slots=[{"id": 1, "max_dwell_minutes": 0.05}, {"id": 2}],
                             review=reviewed.append)
    return log, run, incidents, recorder, reviewed


def feed(incidents, recorder, records, t0=0.0, frames=None):
    for i, r in enumerate(records):
        t = t0 + i / FPS
        incidents.update(r, t)
        f = frames[i] if frames else (None, None)
        recorder.update(t, r, *f)


def types(log, run):
    return [(e["type"], e["track_ids"], e["slot_ids"]) for e in log.events(run)]


def test_entries_parked_left_and_overstay(setup):
    log, run, incidents, recorder, _ = setup
    feed(incidents, recorder, [
        rec(),
        rec(entries=1),
        rec(occupied=[1], dwell={"1": [7, 0.0]}, entries=1),
        rec(occupied=[1], dwell={"1": [7, 2.0]}, entries=1),
        rec(occupied=[1], dwell={"1": [7, 3.5]}, entries=1),   # > 0.05 min = 3 s
        rec(occupied=[1], dwell={"1": [7, 3.6]}, entries=1),   # flagged once per stay
        rec(entries=1),
    ])
    assert types(log, run) == [("ENTRY", [], []), ("PARKED", [7], [1]),
                               ("DWELL_EXCEEDED", [7], [1]), ("LEFT", [7], [1])]
    left = log.events(run, ["LEFT"])[0]
    assert left["details"]["parked_seconds"] == pytest.approx(0.4)


def test_slots_occupied_on_the_first_frame_are_marked_present_at_start(setup):
    log, run, incidents, recorder, _ = setup
    feed(incidents, recorder, [rec(occupied=[2], dwell={"2": [5, 0.0]}), rec(occupied=[2], dwell={"2": [5, 0.1]})])
    (ev,) = log.events(run)
    assert ev["type"] == "PARKED" and ev["details"] == {"present_at_start": True}


def test_one_event_per_incident_and_end_time_written_when_it_closes(setup):
    log, run, incidents, recorder, _ = setup
    s = {"car_id": 4, "slot_ids": [2, 1], "duration": 0.5}
    feed(incidents, recorder, [rec()] + [rec(straddles=[s])] * 10 + [rec()] * 15)
    (ev,) = log.events(run, ["STRADDLE"])
    assert ev["track_ids"] == [4] and ev["slot_ids"] == [1, 2]
    assert ev["t_start"] == 0.0  # 0.1 s minus the 0.5 s it was already held (clamped at 0)
    assert ev["t_end"] == pytest.approx(1.0)


def frames_with_two_cars(n, w=640, h=360):
    """Car 3 still at the left, car 12 moving towards it."""
    out = []
    for i in range(n):
        img = np.full((h, w, 3), 90, np.uint8)
        b3 = (100, 150, 160, 190)
        b12 = (400 - 10 * i, 150, 460 - 10 * i, 190)
        cv2.rectangle(img, b3[:2], b3[2:], (200, 200, 200), -1)
        out.append((img, [{"id": 3, "bbox": b3}, {"id": 12, "bbox": b12}]))
    return out


def test_near_miss_keyframes_are_saved_half_a_second_after_the_alert(setup):
    log, run, incidents, recorder, reviewed = setup
    near = {"type": "NEAR_MISS", "car1_id": 12, "car2_id": 3, "dist": 80.0, "closing_speed": 120.0}
    records = [rec()] * 15 + [rec(collisions=[near])] * 3 + [rec()] * 10
    frames = frames_with_two_cars(len(records))
    feed(incidents, recorder, records[:19], frames=frames[:19])     # alert at t=1.5, now t=1.8
    (ev,) = log.events(run, ["NEAR_MISS"])
    assert ev["track_ids"] == [3, 12] and ev["details"] == {"dist": 80.0, "closing_speed": 120.0}
    assert ev["keyframes"] == 0 and reviewed == []
    feed(incidents, recorder, records[19:], t0=1.9, frames=frames[19:])  # past t=2.0
    ev = log.event(ev["event_id"])
    assert ev["keyframes"] == 5 and reviewed == [ev["event_id"]]
    strip = cv2.imdecode(np.frombuffer(log.strip_path(ev["event_id"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert strip.shape[0] == 288 and strip.shape[1] > 5 * 288
    # The 5 frames span -1.0 s .. +0.5 s around the alert (t = 1.5 s).
    folder = log.strip_path(ev["event_id"]).parent
    assert sorted(p.name for p in folder.glob("key_*.jpg")) == [f"key_{i}.jpg" for i in range(5)]


def test_keyframes_reach_one_second_back_at_real_frame_rates(setup):
    log, run, incidents, recorder, _ = setup
    import src.events.event_recorder as er
    seen = []
    orig = er.render_keyframes
    er.render_keyframes = lambda frames, cars, t: (seen.extend(round(f[0] - t, 2) for f in frames), orig(frames, cars, t))[1]
    try:
        near = {"type": "NEAR_MISS", "car1_id": 12, "car2_id": 3}
        fps = 24.0
        n = int(4 * fps)
        frames = frames_with_two_cars(n)
        for i in range(n):
            t = i / fps
            r = rec(collisions=[near]) if 72 <= i < 75 else rec()   # alert at t = 3.0 s
            incidents.update(r, t)
            recorder.update(t, r, *frames[i])
    finally:
        er.render_keyframes = orig
    assert seen[0] == pytest.approx(-1.0, abs=0.05) and seen[-1] == pytest.approx(0.5, abs=0.05)
    assert len(seen) == 5


def test_finish_saves_keyframes_of_an_alert_at_the_very_end(setup):
    log, run, incidents, recorder, reviewed = setup
    near = {"type": "COLLISION", "car1_id": 12, "car2_id": 3}
    records = [rec()] * 12 + [rec(collisions=[near])] * 2
    feed(incidents, recorder, records, frames=frames_with_two_cars(len(records)))
    recorder.finish()
    (ev,) = log.events(run, ["COLLISION"])
    assert ev["keyframes"] >= 3 and reviewed == [ev["event_id"]]
    assert log.runs()[0]["complete"] == 1


def test_crop_box_covers_the_cars_and_stays_inside_the_frame():
    x1, y1, x2, y2 = crop_box([(1200, 650, 1270, 710), (1150, 600, 1220, 690)], 1280, 720)
    assert 0 <= x1 and x2 <= 1280 and 0 <= y1 and y2 <= 720
    assert x1 <= 1150 and y1 <= 600 and x2 >= 1270 and y2 >= 710
    assert (x2 - x1) * 3 == pytest.approx((y2 - y1) * 4, abs=4)


def test_badges():
    assert badge(None) == "—"
    assert badge({"llm_status": "pending"}) == "⏳ Vérification…"
    assert badge({"llm_status": "failed"}) == "⚠️ Non vérifié"
    assert badge({"llm_status": "done", "llm_verdict": "near_miss", "llm_confidence": 0.9}) == "✅ Risque confirmé (90%)"
    assert badge({"llm_status": "done", "llm_verdict": "false_alarm", "llm_cause": "perspective",
                  "llm_confidence": 0.75}) == "🟡 Fausse alerte probable · perspective (75%)"
    assert badge({"llm_status": None}, llm_on=False) == "—"
    geo = {"details": {"geometry": {"verdict": "false_alarm"}}}
    assert badge({**geo, "llm_status": None}, llm_on=False) == "📐 Passage probable"
    assert badge({"geo_verdict": "keep", "llm_status": "pending"}) == "⚠️ Trajectoire de contact · IA : ⏳ Vérification…"


def test_replay_viewer_matches_incidents_to_logged_events(setup):
    log, run, incidents, recorder, _ = setup
    near = {"type": "NEAR_MISS", "car1_id": 12, "car2_id": 3}
    records = [rec()] * 15 + [rec(collisions=[near])] * 3 + [rec()] * 10
    feed(incidents, recorder, records, frames=frames_with_two_cars(len(records)))
    recorder.finish()
    (ev,) = log.events(run, ["NEAR_MISS"])
    log.set_verdict(ev["event_id"], {"verdict": "false_alarm", "confidence": 0.6, "false_alarm_cause": "none",
                                     "explication": "x"}, "m", 1.0)
    replay_incidents = IncidentLog()
    for i, r in enumerate(records):
        replay_incidents.update(r, i / FPS)
    viewer = RunViewer(log, run)
    shown = viewer.badge(replay_incidents.incidents[0])
    assert shown.endswith("IA : 🟡 Fausse alerte probable (60%)")
    assert shown.split(" · IA")[0] in ("📐 Passage probable", "⚠️ Trajectoire de contact")
