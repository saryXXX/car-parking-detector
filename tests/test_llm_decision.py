"""G4 dispatcher with a fake Ollama client: rulebook parsing, the application's checks on the
model's decision, the facts it is given, storage, operator override, and the recorder hook."""

import json
import sqlite3
from types import SimpleNamespace

import pytest

from src.llm import llm_decision, llm_reviewer
from src.events.event_log import EventLog
from src.events.event_recorder import EventRecorder
from src.analytics.incident_log import IncidentLog

POLICY = llm_decision.DEFAULT_POLICY.read_text(encoding="utf-8")


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, **kw):
        self.calls.append(kw)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(message=SimpleNamespace(content=reply))


def answer(regle, priorite, action, recidive=False):
    return json.dumps({"comparaison": "…", "regle": regle, "test_recidive": "…", "recidive": recidive,
                       "priorite": priorite, "action": action, "justification": "parce que"})


@pytest.fixture
def fake(monkeypatch):
    def install(replies):
        client = FakeClient(replies)
        monkeypatch.setattr(llm_reviewer, "_client", client)
        return client
    return install


@pytest.fixture
def log(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_decision, "POLICY_PATH", tmp_path / "policy.md")
    monkeypatch.setattr(llm_decision, "CONSIGNE_PATH", tmp_path / "consigne.txt")
    return EventLog(tmp_path / "events.db", tmp_path / "events")


# ------------------------------------------------------------------ rulebook
def test_rule_ids_and_outcomes_are_read_from_the_rulebook_text():
    assert llm_decision.rule_ids(POLICY) == [f"R{i}" for i in range(1, 11)] + ["AUTRE"]
    assert llm_decision.rule_ids(POLICY, "livraisons")[-1] == "CONSIGNE"
    out = llm_decision.rule_outcomes(POLICY)
    assert out["R1"] == {"base": ("P1", "intervention_immediate"), "recidive": None}
    assert out["R8"] == {"base": ("P4", "classer_sans_suite"), "recidive": ("P3", "surveiller")}
    edited = POLICY.replace("→ `P3`, `avertissement`.\nEn récidive → `P2`, `avertissement`.\n\n**R8",
                            "→ `P2`, `envoyer_agent`.\nEn récidive → `P1`, `envoyer_agent`.\n\n**R8")
    assert llm_decision.rule_outcomes(edited)["R7"]["base"] == ("P2", "envoyer_agent")


def test_the_schema_only_allows_rules_the_rulebook_defines():
    schema = llm_decision.decision_schema(POLICY)
    assert schema["properties"]["regle"]["enum"] == llm_decision.rule_ids(POLICY)
    assert list(schema["properties"])[0] == "comparaison"  # compare before choosing


# ------------------------------------------------------------- the checks
def test_outcome_is_brought_back_to_the_cited_rule():
    d = {"regle": "R7", "recidive": True, "priorite": "P2", "action": "envoyer_agent"}
    note = llm_decision.apply_guardrail("OBSTRUCTION", d, POLICY)
    assert (d["priorite"], d["action"]) == ("P2", "avertissement") and "R7" in note


def test_repeat_offence_is_dropped_for_rules_without_it():
    d = {"regle": "R3", "recidive": True, "priorite": "P1", "action": "envoyer_agent"}
    llm_decision.apply_guardrail("NEAR_MISS", d, POLICY)
    assert d == {"regle": "R3", "recidive": False, "priorite": "P2", "action": "envoyer_agent"}


def test_a_consistent_decision_is_left_alone():
    d = {"regle": "R8", "recidive": True, "priorite": "P3", "action": "surveiller"}
    assert llm_decision.apply_guardrail("OBSTRUCTION", d, POLICY) is None


def test_a_collision_is_never_closed_even_by_the_rulebook_or_a_consigne():
    lax = POLICY.replace("→ `P1`, `intervention_immediate`.", "→ `P4`, `classer_sans_suite`.")
    d = {"regle": "R1", "recidive": False, "priorite": "P1", "action": "intervention_immediate"}
    note = llm_decision.apply_guardrail("COLLISION", d, lax)
    assert d["action"] == "surveiller" and "jamais" in note
    d = {"regle": "CONSIGNE", "recidive": False, "priorite": "P4", "action": "classer_sans_suite"}
    llm_decision.apply_guardrail("COLLISION", d, POLICY)
    assert d["action"] == "surveiller"


# -------------------------------------------------------------------- facts
def test_facts_use_earlier_incidents_of_the_same_car_occupancy_and_geometry(log, tmp_path):
    cfg = tmp_path / "slots.json"
    cfg.write_text(json.dumps({"slots": [{"id": i} for i in range(10)]}))
    run = log.start_run("clip.mp4", "video", config=str(cfg))
    for t in (1, 2, 3):
        log.log_event(run, "PARKED", t, track_ids=[t], slot_ids=[t])
    log.log_event(run, "LEFT", 4, track_ids=[1], slot_ids=[1])
    log.log_event(run, "STRADDLE", 5, 6, track_ids=[7], slot_ids=[1, 2])
    log.log_event(run, "OBSTRUCTION", 7, 9, track_ids=[7])
    later = log.log_event(run, "OBSTRUCTION", 30, 31, track_ids=[7])  # after: must not count
    eid = log.log_event(run, "NEAR_MISS", 10, 10.5, track_ids=[7, 8],
                        details={"dist_m": 0.61, "geometry": {"verdict": "false_alarm", "reason": "écart 1.3"}})
    f = llm_decision.decision_facts(log, log.event(eid))
    assert f["incident"] == "NEAR_MISS" and f["duree_s"] == 0.5
    assert f["autres_incidents_du_vehicule"] == 2 and f["incidents_precedents"] == ["STRADDLE", "OBSTRUCTION"]
    assert f["controle_geometrique"] == "passage probable" and f["distance_sol_m"] == 0.61
    assert f["occupation_pct"] == 20  # 3 parked - 1 left, of 10 slots
    assert llm_decision.decision_facts(log, log.event(later))["autres_incidents_du_vehicule"] == 3


def test_occupancy_is_unknown_without_a_slot_config(log):
    run = log.start_run("clip.mp4", "video")
    eid = log.log_event(run, "STRADDLE", 1, 2, track_ids=[4], slot_ids=[1, 2])
    f = llm_decision.decision_facts(log, log.event(eid))
    assert f["occupation_pct"] == "inconnue" and "controle_geometrique" not in f


# ----------------------------------------------------------------- decisions
def test_decision_is_stored_with_the_checks_applied(fake, log):
    client = fake([answer("R7", "P2", "envoyer_agent")])  # wrong outcome for R7
    run = log.start_run("clip.mp4", "video")
    eid = log.log_event(run, "OBSTRUCTION", 0, 45, track_ids=[3])
    d = llm_decision.decide_event(log, eid)
    ev = log.event(eid)
    assert (ev["decision_status"], ev["decision_rule"], ev["decision_priority"], ev["decision_action"]) == \
        ("done", "R7", "P3", "avertissement")
    assert ev["decision_by"] == "ia" and "R7" in ev["decision_guard"]
    assert d["brut"]["action"] == "envoyer_agent"  # what the model wrote, kept for the record
    system = client.calls[0]["messages"][0]["content"]
    assert "R10 · À cheval" in system and '"duree_s": 45' in client.calls[0]["messages"][1]["content"]


def test_operator_edits_reach_the_model(fake, log):
    client = fake([answer("R8", "P4", "classer_sans_suite")])
    llm_decision.save_policy(POLICY.replace("30 s", "10 s"))
    run = log.start_run("clip.mp4", "video")
    llm_decision.decide_event(log, log.log_event(run, "OBSTRUCTION", 0, 5, track_ids=[3]))
    assert "durée de moins de 10 s" in client.calls[0]["messages"][0]["content"]
    llm_decision.reset_policy()
    assert llm_decision.load_policy() == POLICY


def test_a_consigne_that_applies_decides_in_one_extra_call(fake, log):
    check = json.dumps({"type_vise": True, "comparaison": "45 < 600", "applicable": True,
                        "priorite": "P4", "action": "classer_sans_suite"})
    client = fake([check])
    llm_decision.save_consigne("Livraisons : voie bloquée tolérée 10 min.")
    run = log.start_run("clip.mp4", "video")
    eid = log.log_event(run, "OBSTRUCTION", 0, 45, track_ids=[3])
    llm_decision.decide_event(log, eid)
    ev = log.event(eid)
    assert ev["decision_rule"] == "CONSIGNE" and ev["decision_action"] == "classer_sans_suite"
    assert len(client.calls) == 1 and "Livraisons" in client.calls[0]["messages"][0]["content"]


def test_a_consigne_that_does_not_apply_falls_back_to_the_rulebook(fake, log):
    check = json.dumps({"type_vise": False, "comparaison": "-", "applicable": False,
                        "priorite": "P3", "action": "surveiller"})
    client = fake([check, answer("R10", "P4", "surveiller")])
    llm_decision.save_consigne("Livraisons : voie bloquée tolérée 10 min.")
    run = log.start_run("clip.mp4", "video")
    eid = log.log_event(run, "STRADDLE", 0, 4, track_ids=[3], slot_ids=[1, 2])
    llm_decision.decide_event(log, eid)
    assert log.event(eid)["decision_rule"] == "R10" and len(client.calls) == 2


@pytest.mark.parametrize("reply, reason", [
    (ConnectionError("refused"), "ConnectionError"),
    ("{not json", "réponse invalide"),
    (answer("R42", "P1", "surveiller"), "règle inconnue"),
])
def test_failures_are_recorded_not_raised(fake, log, reply, reason):
    fake([reply])
    run = log.start_run("clip.mp4", "video")
    eid = log.log_event(run, "OBSTRUCTION", 0, 45, track_ids=[3])
    assert llm_decision.decide_event(log, eid) is None
    ev = log.event(eid)
    assert ev["decision_status"] == "failed" and reason in ev["decision_reason"]


def test_operator_override_and_badges(log):
    run = log.start_run("clip.mp4", "video")
    eid = log.log_event(run, "OBSTRUCTION", 0, 45, track_ids=[3])
    assert llm_decision.decision_badge(log.event(eid)) == "—"
    llm_decision.override(log, eid, "P1", "intervention_immediate", "ambulance bloquée")
    ev = log.event(eid)
    assert ev["decision_by"] == "operateur" and ev["decision_reason"] == "ambulance bloquée"
    assert llm_decision.decision_badge(ev) == "🔴 P1 · intervention immédiate · 👤"
    with pytest.raises(ValueError):
        llm_decision.override(log, eid, "P0", "surveiller")


def test_old_databases_get_the_decision_columns(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE events (event_id INTEGER PRIMARY KEY, run_id TEXT, type TEXT)")
    con.commit()
    con.close()
    EventLog(db, tmp_path / "old")
    cols = {r[1] for r in sqlite3.connect(db).execute("PRAGMA table_info(events)")}
    assert {"decision_rule", "decision_priority", "decision_action", "decision_by"} <= cols


# --------------------------------------------------------------- recorder hook
def rec(straddles=()):
    return {"occupied": [], "dwell": {}, "entries": 0, "collisions": [], "straddles": list(straddles),
            "obstructions": []}


def test_recorder_asks_for_a_decision_once_when_an_incident_ends(log):
    run = log.start_run("clip.mp4", "video")
    incidents, decided = IncidentLog(), []
    recorder = EventRecorder(log, run, incidents, decide=decided.append)
    s = {"car_id": 4, "slot_ids": [1, 2], "duration": 0.5}
    records = [rec()] + [rec([s])] * 10 + [rec()] * 15
    for i, r in enumerate(records):
        incidents.update(r, i / 10)
        recorder.update(i / 10, r)
        if i == 8:
            assert decided == []  # still going on: its duration is not known yet
    (ev,) = log.events(run, ["STRADDLE"])
    assert decided == [ev["event_id"]]
    recorder.finish()
    assert decided == [ev["event_id"]]


def test_incidents_still_open_at_the_end_are_decided_by_finish(log):
    run = log.start_run("clip.mp4", "video")
    incidents, decided = IncidentLog(), []
    recorder = EventRecorder(log, run, incidents, decide=decided.append)
    s = {"car_id": 4, "slot_ids": [1, 2], "duration": 0.5}
    for i in range(6):
        incidents.update(rec([s]), i / 10)
        recorder.update(i / 10, rec([s]))
    assert decided == []
    recorder.finish()
    assert len(decided) == 1
