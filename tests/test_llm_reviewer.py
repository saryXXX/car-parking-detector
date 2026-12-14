"""Local LLM layer with a fake Ollama client: no server, model or GPU needed."""

import json
from types import SimpleNamespace

import pytest

from src.llm import llm_reviewer
from src.events.event_log import EventLog


class FakeClient:
    def __init__(self, replies, models=("qwen3.5:4b",)):
        self.replies = list(replies)
        self.calls = []
        self.models = models

    def chat(self, **kw):
        self.calls.append(kw)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(message=SimpleNamespace(content=reply))

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model=m) for m in self.models])


@pytest.fixture
def log(tmp_path):
    return EventLog(tmp_path / "events.db", tmp_path / "events")


@pytest.fixture
def fake(monkeypatch):
    def install(replies, **kw):
        client = FakeClient(replies, **kw)
        monkeypatch.setattr(llm_reviewer, "_client", client)
        monkeypatch.setattr(llm_reviewer, "_status", (0.0, False, ""))
        return client
    return install


def alert(log, kind="NEAR_MISS", with_images=True):
    run = log.start_run("clip.mp4", "video")
    eid = log.log_event(run, kind, 4.2, 4.8, track_ids=[3, 12], details={"dist": 80.0, "closing_speed": 120.0})
    if with_images:
        log.save_keyframes(eid, [b"k"] * 5, strip=b"s")
    return eid


VERDICT = {"verdict": "false_alarm", "confidence": 0.85, "false_alarm_cause": "perspective",
           "explication": "La voiture B passe derrière la voiture A."}


def test_status_reports_missing_model(fake):
    fake([], models=("qwen3:1.7b",))
    ok, msg = llm_reviewer.status()
    assert not ok and "ollama pull" in msg
    fake([])
    assert llm_reviewer.status() == (True, f"Assistant IA local prêt · {llm_reviewer.MODEL} (Ollama)")


def test_review_sends_the_strip_and_the_measurements_and_stores_the_verdict(fake, log):
    client = fake([json.dumps(VERDICT)])
    eid = alert(log)
    assert llm_reviewer.review_event(log, eid) == VERDICT
    call = client.calls[0]
    user = call["messages"][1]
    assert user["images"] == [str(log.strip_path(eid))]
    payload = json.loads(user["content"].split("\n", 1)[1])
    assert payload["vehicules"] == {"A": 3, "B": 12} and payload["mesures"]["distance_px"] == 80.0
    assert call["options"] == {"temperature": 0} and call["think"] is False
    assert call["format"]["properties"]["verdict"]["enum"] == ["collision", "near_miss", "false_alarm", "uncertain"]
    ev = log.event(eid)
    assert (ev["llm_status"], ev["llm_verdict"], ev["llm_cause"]) == ("done", "false_alarm", "perspective")


def test_cause_is_cleared_when_the_alert_is_confirmed(fake, log):
    fake([json.dumps({**VERDICT, "verdict": "near_miss"})])
    eid = alert(log)
    assert llm_reviewer.review_event(log, eid)["false_alarm_cause"] == "none"


@pytest.mark.parametrize("reply, reason", [("not json", "réponse invalide"),
                                           (ConnectionError("refused"), "ConnectionError")])
def test_failures_are_recorded_not_raised(fake, log, reply, reason):
    fake([reply])
    eid = alert(log)
    assert llm_reviewer.review_event(log, eid) is None
    ev = log.event(eid)
    assert ev["llm_status"] == "failed" and reason in ev["llm_explanation"]


def test_no_images_or_wrong_type_means_no_call(fake, log):
    client = fake([])
    eid = alert(log, with_images=False)
    assert llm_reviewer.review_event(log, eid) is None and log.event(eid)["llm_status"] == "failed"
    assert llm_reviewer.review_event(log, alert(log, kind="STRADDLE")) is None
    assert client.calls == []


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM events WHERE type = 'NEAR_MISS'",
    "select e.type, r.source from events e join runs r on r.run_id = e.run_id limit 5;",
    "SELECT value AS slot, COUNT(*) FROM events, json_each(events.slot_ids) GROUP BY value",
])
def test_valid_sql_is_accepted(sql):
    assert llm_reviewer.validate_sql(sql).lower().startswith("select")


@pytest.mark.parametrize("sql", [
    "DELETE FROM events",
    "SELECT 1; DROP TABLE events",
    "SELECT * FROM sqlite_master",
    "SELECT * FROM users",
    "PRAGMA table_info(events)",
    "",
])
def test_unsafe_sql_is_refused(sql):
    with pytest.raises(ValueError):
        llm_reviewer.validate_sql(sql)


def test_ask_history_runs_the_checked_sql_read_only_and_answers(fake, log):
    alert(log)
    alert(log, kind="COLLISION")
    client = fake(['{"sql": "SELECT type, COUNT(*) AS n FROM events GROUP BY type ORDER BY type"}',
                   "Il y a eu une collision et un risque d'accrochage."])
    out = llm_reviewer.ask_history(log, "Combien d'incidents par type ?")
    assert out["error"] is None and out["columns"] == ["type", "n"]
    assert out["rows"] == [("COLLISION", 1), ("NEAR_MISS", 1)]
    assert out["answer"].startswith("Il y a eu")
    assert '"type": "COLLISION"' in client.calls[1]["messages"][1]["content"]


def test_ask_history_retries_once_after_a_refused_query(fake, log):
    alert(log)
    client = fake(['{"sql": "DELETE FROM events"}', '{"sql": "SELECT COUNT(*) AS n FROM events"}', "Un événement."])
    out = llm_reviewer.ask_history(log, "Combien d'événements ?")
    assert out["rows"] == [(1,)] and len(log.events()) == 1
    assert "failed" in client.calls[1]["messages"][-1]["content"]


def test_ask_history_gives_up_after_two_bad_queries(fake, log):
    fake(['{"sql": "SELECT * FROM users"}', '{"sql": "SELECT * FROM users"}'])
    out = llm_reviewer.ask_history(log, "?")
    assert out["error"] and "table inconnue" in out["answer"]
