"""Incident log: per-frame alerts -> one row per incident with cars and timestamps."""

from src.analytics.incident_log import IncidentLog, fmt_clock

EMPTY = {"collisions": [], "straddles": [], "obstructions": []}


def rec(collisions=(), straddles=(), obstructions=()):
    return {"collisions": list(collisions), "straddles": list(straddles), "obstructions": list(obstructions)}


def near(a, b, kind="NEAR_MISS"):
    return {"type": kind, "car1_id": a, "car2_id": b}


def feed(log, frames, fps=10.0, t0=0.0):
    for i, r in enumerate(frames):
        log.update(r, t0 + i / fps)


def test_one_row_per_incident_with_cars_and_times():
    log = IncidentLog()
    feed(log, [EMPTY] * 5 + [rec(collisions=[near(7, 3)])] * 20 + [EMPTY] * 5)
    assert len(log.incidents) == 1
    inc = log.incidents[0]
    assert inc["cars"] == [3, 7] and inc["start"] == 0.5 and inc["end"] == 2.4
    assert not inc["active"]
    row = log.rows()[0]
    assert row["Véhicules"] == "Car #3 ↔ Car #7"
    assert (row["Début"], row["Fin"], row["Durée (s)"]) == ("00:00.5", "00:02.4", 1.9)
    assert row["Statut"] == "✅ Terminé"


def test_brief_dropout_is_the_same_incident_long_gap_is_new():
    log = IncidentLog(gap_s=1.0)
    s = rec(straddles=[{"car_id": 4, "slot_ids": [2, 1]}])
    feed(log, [s] * 5 + [EMPTY] * 3 + [s] * 5)          # 0.3 s gap: merged
    assert len(log.incidents) == 1 and log.incidents[0]["active"]
    assert log.rows()[0]["Places"] == "Slot 01, Slot 02"
    feed(log, [EMPTY] * 20 + [s], t0=1.3)                # 2 s gap: new incident
    assert [i["n"] for i in log.incidents] == [1, 2]
    assert log.rows()[0]["#"] == 2                        # newest first


def test_types_are_kept_apart_and_counted():
    log = IncidentLog()
    feed(log, [rec(collisions=[near(1, 2)], obstructions=[{"car_id": 9, "duration": 6.0}])] * 3
              + [rec(collisions=[near(1, 2, "COLLISION")])])
    c = log.counts()
    assert (c["NEAR_MISS"], c["COLLISION"], c["OBSTRUCTION"], c["STRADDLE"]) == (1, 1, 1, 0)
    assert log.active_count() == 1  # only the collision is in the last frame


def test_version_changes_only_when_the_table_changes():
    log = IncidentLog()
    feed(log, [EMPTY] * 3)
    assert log.version == 0
    feed(log, [rec(obstructions=[{"car_id": 2, "duration": 1.0}])] * 3, t0=1.0)
    assert log.version == 1  # started; staying active does not bump it
    log.update(EMPTY, 2.0)
    assert log.version == 2  # ended


def test_held_alerts_start_when_the_car_stopped():
    # A blocked-lane alert fires after the car has been stopped 2.5 s: the incident starts then.
    log = IncidentLog()
    log.update(rec(obstructions=[{"car_id": 5, "duration": 2.5}]), 10.0)
    assert log.incidents[0]["start"] == 7.5
    log.update(rec(straddles=[{"car_id": 6, "slot_ids": [1, 2], "duration": 0.5}]), 11.0)
    assert log.incidents[1]["start"] == 10.5


def test_clock_format():
    assert fmt_clock(0) == "00:00.0"
    assert fmt_clock(75.25) == "01:15.2"
    assert fmt_clock(3725) == "1:02:05"
