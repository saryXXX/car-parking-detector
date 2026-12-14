"""
G4 · the LLM as the lot's dispatcher: for every incident it DECIDES the priority (P1..P4) and
the action (intervention, agent, warning, watch, close), by applying the lot's rulebook written
in French (prompts/parking_policy.md, editable from the dashboard) plus an optional
"consigne du jour". It cites the rule it applied and justifies the decision.

Division of labour:
  the application  measures the facts (type, duration, geometric check, lot occupancy,
                   earlier incidents of the same car) and never decides;
  the LLM          reads the rulebook and decides;
  the guardrails   coherence: the priority / action are the ones the cited rule prescribes
                   (read from the rulebook text); safety: a COLLISION is never closed
                   without a human look ("classer_sans_suite" becomes "surveiller");
  the operator     can override any decision (decision_by = 'operateur').

Why an LLM and not an if/else table: the rulebook and the day's instructions are plain French
that the lot manager edits without touching code ("livraison ce matin : tolérer la voie
bloquée jusqu'à 10 minutes"), and every decision comes with a sentence a human can check.
tools/evaluation/eval_llm_decisions.py measures how faithfully the model applies the rulebook, and that a
changed rulebook changes its decisions.
"""

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ValidationError

from src.events.event_log import EventLog
from src.analytics.incident_log import LABELS as INCIDENT_LABELS
from src.llm.llm_reviewer import KEEP_ALIVE, MODEL, NUM_CTX, PROMPT_DIR, _prompt, client

DEFAULT_POLICY = PROMPT_DIR / "parking_policy.md"
POLICY_PATH = Path("data/parking_policy.md")      # the operator's edited copy, if any
CONSIGNE_PATH = Path("data/parking_consigne.txt")  # today's instruction, if any
DECIDED_TYPES = tuple(INCIDENT_LABELS)             # COLLISION, NEAR_MISS, STRADDLE, OBSTRUCTION
PRIORITIES = ("P1", "P2", "P3", "P4")
ACTIONS = ("intervention_immediate", "envoyer_agent", "avertissement", "surveiller", "classer_sans_suite")
GEOMETRY_TEXT = {"false_alarm": "passage probable", "keep": "trajectoire de contact possible"}

PRIORITY_BADGE = {"P1": "🔴 P1", "P2": "🟠 P2", "P3": "🟡 P3", "P4": "⚪ P4"}
ACTION_LABEL = {
    "intervention_immediate": "intervention immédiate",
    "envoyer_agent": "envoyer un agent",
    "avertissement": "avertissement",
    "surveiller": "surveiller",
    "classer_sans_suite": "classer sans suite",
}


class Decision(BaseModel):
    # Field order is the order the model writes them in: it compares the facts with the
    # thresholds BEFORE it commits to a rule. (With the rule first, it once picked R7 for a
    # 3.8 s stop and then wrote that R8 applied.)
    comparaison: str
    regle: str
    test_recidive: str  # "autres incidents : 1 ; 1 < 2" -- the count compared, before the flag
    recidive: bool
    priorite: Literal["P1", "P2", "P3", "P4"]
    action: Literal["intervention_immediate", "envoyer_agent", "avertissement", "surveiller",
                    "classer_sans_suite"]
    justification: str


class ConsigneCheck(BaseModel):
    type_vise: bool
    comparaison: str
    applicable: bool
    priorite: Literal["P1", "P2", "P3", "P4"]
    action: Literal["intervention_immediate", "envoyer_agent", "avertissement", "surveiller",
                    "classer_sans_suite"]


# ------------------------------------------------------------------ rulebook
# Returns the rulebook text: the operator's edited copy if one exists, else the default prompt file.
def load_policy() -> str:
    return (POLICY_PATH if POLICY_PATH.exists() else DEFAULT_POLICY).read_text(encoding="utf-8")


# Writes the operator's edited rulebook to data/parking_policy.md, creating the folder if needed.
def save_policy(text: str) -> None:
    POLICY_PATH.parent.mkdir(parents=True, exist_ok=True)
    POLICY_PATH.write_text(text, encoding="utf-8")


# Deletes the operator's edited rulebook so the default one applies again.
def reset_policy() -> None:
    POLICY_PATH.unlink(missing_ok=True)


# Returns today's instruction (consigne du jour), or "" when none is saved.
def load_consigne() -> str:
    return CONSIGNE_PATH.read_text(encoding="utf-8").strip() if CONSIGNE_PATH.exists() else ""


# Saves today's instruction (stripped) to data/parking_consigne.txt, creating the folder if needed.
def save_consigne(text: str) -> None:
    CONSIGNE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONSIGNE_PATH.write_text(text.strip(), encoding="utf-8")


# Lists the rule ids found in the rulebook (R1, R2, ...) plus AUTRE, and CONSIGNE if an instruction is set.
def rule_ids(policy: str, consigne: str = "") -> List[str]:
    """Rule identifiers the rulebook defines (**R1 ·, **R2 ·, ...), AUTRE, and CONSIGNE when
    there is an instruction of the day."""
    ids = [i for i in dict.fromkeys(re.findall(r"\*\*(R\d+)\b", policy))]
    return ids + ["AUTRE"] + (["CONSIGNE"] if consigne else [])


_OUTCOME = re.compile(r"→\s*`(P[1-4])`\s*,\s*`([a-z_]+)`")


# Parses the rulebook into each rule's prescribed (priority, action), normal and repeat-offence.
def rule_outcomes(policy: str) -> Dict[str, Dict]:
    """What each rule of the rulebook prescribes, read from its text:
    {"R7": {"base": ("P3", "avertissement"), "recidive": ("P2", "avertissement")}, ...}.
    A rule without an "En récidive" line has recidive None."""
    out = {}
    blocks = re.split(r"(?=\*\*(?:R\d+|AUTRE)\b)", policy)
    for block in blocks:
        m = re.match(r"\*\*(R\d+|AUTRE)\b", block)
        if not m:
            continue
        base, rec = None, None
        for line in block.splitlines():
            o = _OUTCOME.search(line)
            if not o:
                continue
            if "récidive" in line.lower():
                rec = (o.group(1), o.group(2))
            elif base is None:
                base = (o.group(1), o.group(2))
        if base:
            out[m.group(1)] = {"base": base, "recidive": rec}
    return out


# Builds the Decision JSON schema with the "regle" field restricted to the rulebook's rule ids.
def decision_schema(policy: str, consigne: str = "") -> Dict:
    """JSON schema for Ollama's structured output: the rule must be one the rulebook defines."""
    schema = Decision.model_json_schema()
    schema["properties"]["regle"] = {"type": "string", "enum": rule_ids(policy, consigne)}
    return schema


# --------------------------------------------------------------------- facts
# Returns the number of slots in a run's slot config file, or None if it can't be read or is empty.
def _slot_total(config_path: str) -> Optional[int]:
    try:
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    slots = data if isinstance(data, list) else data.get("slots") if isinstance(data, dict) else None
    return len(slots) if slots else None


# Gathers the measured facts sent to the dispatcher: duration, cars, slots, prior incidents, occupancy.
def decision_facts(log: EventLog, ev: Dict) -> Dict:
    """What the dispatcher is told: measured by the application, never by the LLM. Only the
    past of the run is used (earlier incidents, occupancy at the start), as it would be live."""
    run_events = log.events(ev["run_id"])
    cars = set(ev["track_ids"])
    earlier = [e for e in run_events
               if e["type"] in DECIDED_TYPES and e["event_id"] != ev["event_id"]
               and (e["t_start"], e["event_id"]) < (ev["t_start"], ev["event_id"])
               and cars & set(e["track_ids"])]
    facts = {
        "incident": ev["type"],
        "incident_en_clair": INCIDENT_LABELS.get(ev["type"], ev["type"]).split(" ", 1)[-1],
        "duree_s": round(max(0.0, (ev["t_end"] or ev["t_start"]) - ev["t_start"]), 1),
        "vehicules": ev["track_ids"],
        "places": ev["slot_ids"],
        "autres_incidents_du_vehicule": len(earlier),
    }
    if earlier:
        facts["incidents_precedents"] = [e["type"] for e in earlier]
    details = ev.get("details") or {}
    if ev["type"] in ("COLLISION", "NEAR_MISS"):
        geo = details.get("geometry") or {}
        facts["controle_geometrique"] = GEOMETRY_TEXT.get(geo.get("verdict"), "non disponible")
        if geo.get("reason"):
            facts["detail_controle"] = geo["reason"]
        if "dist_m" in details:
            facts["distance_sol_m"] = round(details["dist_m"], 2)
        if "p_collision" in details:
            facts["p_collision_modele"] = round(details["p_collision"], 2)
    run = next((r for r in log.runs(limit=1000) if r["run_id"] == ev["run_id"]), None)
    total = _slot_total(run["config"]) if run and run.get("config") else None
    if total:
        parked = sum(1 for e in run_events if e["type"] == "PARKED" and e["t_start"] <= ev["t_start"])
        left = sum(1 for e in run_events if e["type"] == "LEFT" and e["t_start"] <= ev["t_start"])
        facts["occupation_pct"] = round(100 * min(total, max(0, parked - left)) / total)
    else:
        facts["occupation_pct"] = "inconnue"
    return facts


# ------------------------------------------------------------------ decision
# Overrides the model's answer when it contradicts the cited rule's outcome, or dismisses a collision.
def apply_guardrail(incident: str, decision: Dict, policy: Optional[str] = None) -> Optional[str]:
    """Checks the application makes on the model's decision, in place. Returns what was changed.
      1. coherence: the priority and action must be the ones the cited rule prescribes (its
         "En récidive" line when the model said recidive). The model's judgement is WHICH rule
         applies and whether the repeat offence counts; copying the outcome is bookkeeping,
         and a 4B model gets it wrong. Not applied to CONSIGNE (free text) or unknown rules.
      2. safety: a COLLISION is never closed without a human look."""
    notes = []
    rule = (rule_outcomes(policy) if policy else {}).get(decision.get("regle"))
    if rule:
        if decision.get("recidive") and rule["recidive"] is None:
            decision["recidive"] = False
        want = rule["recidive"] if decision.get("recidive") else rule["base"]
        if (decision["priorite"], decision["action"]) != want:
            notes.append(f"décision ramenée à celle de la règle {decision['regle']} "
                         f"(le modèle avait écrit {decision['priorite']} · {decision['action']})")
            decision["priorite"], decision["action"] = want
    if incident == "COLLISION" and decision["action"] == "classer_sans_suite":
        decision["action"] = "surveiller"
        notes.append("une collision n'est jamais classée sans suite : action passée à « surveiller »")
    return " ; ".join(notes) or None


# Sends one incident's facts to the local Ollama model with a JSON schema; returns the raw reply text.
def _chat(system: str, facts: Dict, schema: Dict) -> str:
    resp = client().chat(
        model=MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": "Incident à traiter :\n" + json.dumps(facts, ensure_ascii=False)}],
        format=schema, think=False, options={"temperature": 0, "num_ctx": NUM_CTX}, keep_alive=KEEP_ALIVE,
    )
    return resp.message.content


# Asks the model, in a separate call, whether today's instruction covers this incident and what it prescribes.
def check_consigne(facts: Dict, consigne: str) -> ConsigneCheck:
    """Step 1, only when there is an instruction of the day: does it cover this incident?
    A separate, focused call: with the rulebook and the instruction in one prompt the 4B model
    applied the rulebook and ignored the instruction (0 / 16 blocked lanes)."""
    return ConsigneCheck.model_validate_json(
        _chat(_prompt("consigne_check_system.txt") + consigne, facts, ConsigneCheck.model_json_schema()))


# Gets the model's raw decision: from today's instruction if it applies, else from the rulebook.
def ask_model(facts: Dict, policy: str, consigne: str = "") -> Decision:
    """The model's decision (before the application's checks). Raises on connection or
    validation errors. With an instruction of the day that covers the incident, the decision
    is the instruction's (rule CONSIGNE); otherwise the rulebook's."""
    if consigne:
        c = check_consigne(facts, consigne)
        if c.type_vise and c.applicable:
            return Decision(comparaison=c.comparaison, regle="CONSIGNE", test_recidive="sans objet (consigne)",
                            recidive=False, priorite=c.priorite, action=c.action,
                            justification=f"Consigne du jour appliquée : {c.comparaison}")
    system = _prompt("incident_decision_system.txt") + "\n" + policy
    decision = Decision.model_validate_json(_chat(system, facts, decision_schema(policy)))
    if decision.regle not in rule_ids(policy):
        raise ValueError(f"règle inconnue {decision.regle!r}")
    return decision


# Decides one incident end to end (facts, model, guardrails) and saves it to the event log; None on failure.
def decide_event(log: EventLog, event_id: int, policy: Optional[str] = None,
                 consigne: Optional[str] = None) -> Optional[Dict]:
    """G4. Decide one incident and store the decision. Returns it, or None on failure
    (recorded as decision_status = 'failed' with the reason)."""
    ev = log.event(event_id)
    if ev is None or ev["type"] not in DECIDED_TYPES:
        return None
    policy = load_policy() if policy is None else policy
    consigne = load_consigne() if consigne is None else consigne
    facts = decision_facts(log, ev)
    t0 = time.perf_counter()
    try:
        d = ask_model(facts, policy, consigne).model_dump()
    except ValidationError as e:
        log.update_event(event_id, decision_status="failed",
                         decision_reason=f"réponse invalide : {e.errors()[0]['msg']}")
        return None
    except Exception as e:  # noqa: BLE001 -- ollama.ResponseError, connection refused, timeout
        log.update_event(event_id, decision_status="failed", decision_reason=f"{type(e).__name__}: {e}"[:300])
        return None
    raw = dict(d)
    guard = apply_guardrail(ev["type"], d, policy)
    log.update_event(event_id, decision_status="done", decision_rule=d["regle"],
                     decision_priority=d["priorite"], decision_action=d["action"],
                     decision_recidive=int(d["recidive"]), decision_reason=d["justification"],
                     decision_by="ia", decision_guard=guard, decision_model=MODEL,
                     decision_seconds=round(time.perf_counter() - t0, 2))
    return {**d, "garde_fou": guard, "faits": facts, "brut": raw}


# Stores the operator's own priority/action for an incident in place of the LLM's (decision_by='operateur').
def override(log: EventLog, event_id: int, priority: str, action: str, reason: str = "") -> None:
    """The operator replaces the decision. The LLM's rule is kept for the record."""
    if priority not in PRIORITIES or action not in ACTIONS:
        raise ValueError("priorité ou action inconnue")
    log.update_event(event_id, decision_status="done", decision_priority=priority, decision_action=action,
                     decision_by="operateur", decision_reason=reason or "décision modifiée par l'opérateur",
                     decision_guard=None)


# Formats an event's decision status as the short badge text shown in the dashboard's 'Décision' column.
def decision_badge(row: Optional[Dict]) -> str:
    """Text of the board's 'Décision' column."""
    if not row:
        return "—"
    status = row.get("decision_status")
    if status == "pending":
        return "⏳ en attente"
    if status == "failed":
        return "⚠️ échec"
    if status != "done" or not row.get("decision_priority"):
        return "—"
    text = f"{PRIORITY_BADGE.get(row['decision_priority'], row['decision_priority'])} · " \
           f"{ACTION_LABEL.get(row.get('decision_action'), row.get('decision_action'))}"
    return text + (" · 👤" if row.get("decision_by") == "operateur" else "")
