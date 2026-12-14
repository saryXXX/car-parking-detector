import json

import pytest

from src.video import replay_cache


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(replay_cache, "CACHE_DIR", tmp_path / "replays")
    return tmp_path / "replays"


def analytics(occupied=(1,)):
    return {
        "total_slots": 3, "free_count": 3 - len(occupied), "occupied_count": len(occupied),
        "occupancy_rate": 100.0 * len(occupied) / 3, "total_entries": 2,
        "states": {1: 1 in occupied, 2: 2 in occupied, 3: 3 in occupied},
        "dwell_data": {1: {"car_id": 4, "elapsed_seconds": 1.5}},
        "collision_alerts": [{"type": "NEAR_MISS", "car1_id": 4, "car2_id": 5}],
        "line_straddle_alerts": [], "obstruction_alerts": [],
    }


def record(key, frames):
    w = replay_cache.ReplayWriter(key, meta={"fps": 24.0})
    for jpeg in frames:
        w.add(jpeg, replay_cache.ui_record(analytics()))
    return w


def test_round_trip(tmp_cache):
    frames = [b"frame-0", b"frame-one", b"f2"]
    record("k1", frames).commit()
    r = replay_cache.load("k1")
    try:
        assert r.frame_count == 3 and r.fps == 24.0
        assert [r.frame(i) for i in range(3)] == frames
        assert r.records[0]["occupied"] == [1]
        assert r.records[0]["dwell"] == {"1": [4, 1.5]}
    finally:
        r.close()


def test_ui_record_is_json_safe():
    json.dumps(replay_cache.ui_record(analytics((1, 3))))


def test_abort_leaves_nothing(tmp_cache):
    w = record("k2", [b"x"])
    w.abort()
    assert replay_cache.load("k2") is None
    assert not any(tmp_cache.iterdir())


def test_corrupt_index_is_dropped(tmp_cache):
    record("k3", [b"x"]).commit()
    (tmp_cache / "k3" / "index.json").write_text("{not json")
    assert replay_cache.load("k3") is None
    assert not (tmp_cache / "k3").exists()


def test_prune_keeps_most_recent(tmp_cache):
    import os
    import time
    for i, key in enumerate(("a", "b", "c")):
        record(key, [b"x"]).commit()
        t = time.time() - 100 + i  # a oldest, c newest
        os.utime(tmp_cache / key, (t, t))
    replay_cache.prune(keep=2)
    assert sorted(p.name for p in tmp_cache.iterdir()) == ["b", "c"]


def test_key_changes_with_settings(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"123")
    k = lambda **s: replay_cache.make_key(str(video), None, "m.pt", **s)
    before = k(conf=0.25)
    assert k(conf=0.25) == before
    assert k(conf=0.3) != before
    video.write_bytes(b"1234")  # re-encoded video: different size
    assert k(conf=0.25) != before

def test_commit_retries_a_briefly_locked_folder(monkeypatch):
    # Windows antivirus can hold the new frames file for a moment: the rename must retry.
    real, calls = replay_cache.os.replace, []

    def flaky(src, dst):
        calls.append(src)
        if len(calls) < 3:
            raise PermissionError("[WinError 5] Access denied")
        return real(src, dst)

    monkeypatch.setattr(replay_cache.os, "replace", flaky)
    monkeypatch.setattr(replay_cache.time, "sleep", lambda s: None)
    record("k9", [b"a", b"b"]).commit()
    assert len(calls) == 3 and replay_cache.load("k9").frame_count == 2
