"""Event log (SQLite): runs, events, LLM fields, keyframes, read-only access."""

import sqlite3

import pytest

from src.events.event_log import EventLog


@pytest.fixture
def log(tmp_path):
    return EventLog(tmp_path / "events.db", tmp_path / "events")


def test_events_round_trip_with_json_fields(log):
    run = log.start_run("clip.mp4", "video", config="c.json", model="m.pt", fps=30)
    eid = log.log_event(run, "NEAR_MISS", 4.5, 5.0, track_ids=[12, 3], slot_ids=[],
                        details={"dist": 80.5}, source="rule")
    ev = log.event(eid)
    assert ev["type"] == "NEAR_MISS" and ev["track_ids"] == [12, 3] and ev["slot_ids"] == []
    assert ev["details"] == {"dist": 80.5} and (ev["t_start"], ev["t_end"]) == (4.5, 5.0)
    assert ev["llm_status"] is None
    log.update_event(eid, t_end=6.0, slot_ids=[4, 5])
    assert log.event(eid)["t_end"] == 6.0 and log.event(eid)["slot_ids"] == [4, 5]
    assert [e["event_id"] for e in log.events(run, ["NEAR_MISS"])] == [eid]
    assert log.events(run, ["COLLISION"]) == []


def test_rejects_unknown_type_and_column(log):
    run = log.start_run("x", "simulation")
    with pytest.raises(ValueError):
        log.log_event(run, "EXPLOSION", 0.0)
    eid = log.log_event(run, "ENTRY", 0.0)
    with pytest.raises(ValueError):
        log.update_event(eid, run_id="other")


def test_verdict_is_stored_and_read_back_cheaply(log):
    run = log.start_run("x", "video")
    eid = log.log_event(run, "COLLISION", 1.0, track_ids=[1, 2])
    log.set_verdict(eid, {"verdict": "false_alarm", "confidence": 0.8, "false_alarm_cause": "perspective",
                          "explication": "Les voitures sont loin."}, model="qwen3.5:4b", seconds=3.21)
    v = log.verdicts([eid])[eid]
    assert (v["llm_status"], v["llm_verdict"], v["llm_cause"], v["llm_confidence"]) == \
           ("done", "false_alarm", "perspective", 0.8)
    assert log.event(eid)["llm_seconds"] == 3.21


def test_same_key_replaces_the_earlier_run_and_its_keyframes(log):
    old = log.start_run("clip.mp4", "video", run_key="k1")
    eid = log.log_event(old, "NEAR_MISS", 1.0, track_ids=[1, 2])
    log.save_keyframes(eid, [b"jpeg0", b"jpeg1"], strip=b"strip")
    assert len(log.keyframe_paths(eid)) == 2 and log.strip_path(eid).exists()
    assert log.event(eid)["keyframes"] == 2
    log.end_run(old, 100)
    assert log.run_for_key("k1")["run_id"] == old

    new = log.start_run("clip.mp4", "video", run_key="k1")
    assert log.event(eid) is None and not log.strip_path(eid).exists()
    assert log.run_for_key("k1") is None          # the new run is not complete yet
    log.end_run(new, 100)
    assert log.run_for_key("k1")["run_id"] == new
    assert [r["run_id"] for r in log.runs()] == [new]


def test_readonly_connection_cannot_write(log):
    log.start_run("x", "video")
    con = log.connect_readonly()
    try:
        with pytest.raises(sqlite3.OperationalError):
            con.execute("DELETE FROM runs")
    finally:
        con.close()
