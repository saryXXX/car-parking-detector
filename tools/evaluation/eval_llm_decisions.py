"""
How faithfully does the local LLM apply the parking rulebook (G4, src/llm/llm_decision.py)?

Every branch of prompts/parking_policy.md is covered, including the exact threshold values
(29.9 s / 30 s, 119 s / 120 s, 84 % / 85 %) and the repeat-offence rule, which only some
incident types get. The expected decision of each case comes from `reference()`, a plain
transcription of the rulebook kept HERE, for grading only: the application never uses it.

A case counts as correct when the rule cited AND the priority AND the action are right. Both
the model's raw answer and the final decision (after src/llm/llm_decision.apply_guardrail) are scored.

Then two checks that the model reads the text instead of following habits:
  --variant   the same cases with a changed rulebook (thresholds 30/120 s -> 10/60 s,
              85 % -> 70 %): its decisions must follow the new numbers;
  --consigne  a "consigne du jour" (deliveries this morning: blocked lane tolerated up to
              10 min) must override the rulebook for blocked lanes, and only for those.

    python tools/evaluation/eval_llm_decisions.py                 # rulebook as shipped
    python tools/evaluation/eval_llm_decisions.py --all           # + variant + consigne + fresh cases
    python tools/evaluation/eval_llm_decisions.py --all --real data/events_v2.db --out reports/llm_decision_eval.md
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.llm.llm_decision import DEFAULT_POLICY, MODEL, apply_guardrail, ask_model  # noqa: E402

GEO = {"keep": "trajectoire de contact possible", "false_alarm": "passage probable", None: "non disponible"}
UP = {"P4": "P3", "P3": "P2", "P2": "P1", "P1": "P1"}
CONSIGNE = ("Livraisons ce matin : une voie bloquée (OBSTRUCTION) de moins de 10 minutes (600 s) "
            "est classée sans suite, priorité P4. Le reste du règlement s'applique normalement.")
# Written after the prompts were tuned, never used while tuning them:
# Written after the second round of tuning, used once for the final score:
CONSIGNE_FINAL = ("Travaux dans l'allée nord : une voie bloquée (OBSTRUCTION) de 60 s ou plus demande "
                  "l'envoi d'un agent, priorité P2. Le reste du règlement s'applique normalement.")
CONSIGNE_FRESH = ("Journée portes ouvertes : tout véhicule à cheval sur deux places reçoit un "
                  "avertissement, priorité P3, quelle que soit l'occupation.")


# Grading key: the decision the rulebook (with these thresholds / consigne) prescribes for one case's facts.
def reference(f, t_short=30, t_long=120, occ=85, consigne=None):
    """Expected (rule, recidive, priority, action) under the rulebook with these thresholds."""
    kind, geo = f["incident"], f.get("controle_geometrique")
    if kind in ("COLLISION", "NEAR_MISS"):
        if geo == "non disponible":
            return "R5", False, "P3", "surveiller"
        if kind == "COLLISION":
            return ("R2", False, "P3", "surveiller") if geo == "passage probable" else ("R1", False, "P1", "intervention_immediate")
        return ("R4", False, "P4", "classer_sans_suite") if geo == "passage probable" else ("R3", False, "P2", "envoyer_agent")
    if kind == "OBSTRUCTION":
        if consigne == "livraisons" and f["duree_s"] < 600:
            return "CONSIGNE", False, "P4", "classer_sans_suite"
        if consigne == "travaux" and f["duree_s"] >= 60:
            return "CONSIGNE", False, "P2", "envoyer_agent"
        d = f["duree_s"]
        rule, p, a = ("R6", "P2", "envoyer_agent") if d >= t_long else \
                     ("R7", "P3", "avertissement") if d >= t_short else ("R8", "P4", "classer_sans_suite")
    else:  # STRADDLE
        if consigne == "portes_ouvertes":
            return "CONSIGNE", False, "P3", "avertissement"
        o = f["occupation_pct"]
        rule, p, a = ("R9", "P3", "avertissement") if isinstance(o, (int, float)) and o >= occ \
            else ("R10", "P4", "surveiller")
    if f["autres_incidents_du_vehicule"] >= 2:
        return rule, True, UP[p], ("surveiller" if a == "classer_sans_suite" else a)
    return rule, False, p, a


# Generates the synthetic incident facts to test: tuning set, fresh set, or (fresh="final") the final set.
def cases(fresh=False):
    """fresh=False: the 38 cases of the first tuning round. fresh=True: 34 others (other
    durations / occupancies, 1 earlier incident = just below the repeat-offence threshold),
    written after round 1; their errors then drove round 2. fresh="final": 34 more, written
    after round 2 and run once, for the final score."""
    if fresh == "final":
        return final_cases()
    out = []
    rec_values = (1, 5) if fresh else (0, 3)
    for kind in ("COLLISION", "NEAR_MISS"):
        for geo in ("keep", "false_alarm", None):
            for others in rec_values:
                f = {"incident": kind, "duree_s": 0.5, "vehicules": [12, 31], "places": [],
                     "autres_incidents_du_vehicule": others, "controle_geometrique": GEO[geo],
                     "occupation_pct": 72}
                if others:
                    f["incidents_precedents"] = ["OBSTRUCTION"] * others
                out.append(f)
    for d in (7.5, 25.0, 31.0, 60.0, 150.0, 1000.0) if fresh else (3.8, 12.0, 29.9, 30.0, 45.0, 119.0, 120.0, 300.0):
        for others in (1, 5) if fresh else (0, 2):
            f = {"incident": "OBSTRUCTION", "duree_s": d, "vehicules": [58], "places": [],
                 "autres_incidents_du_vehicule": others, "occupation_pct": 60}
            if others:
                f["incidents_precedents"] = (["STRADDLE", "OBSTRUCTION"] * 3)[:others]
            out.append(f)
    for occ in (30, 70, 86, 99, "inconnue") if fresh else (54, 84, 85, 94, "inconnue"):
        for others in (1, 5) if fresh else (0, 2):
            f = {"incident": "STRADDLE", "duree_s": 4.0, "vehicules": [5], "places": [16, 17],
                 "autres_incidents_du_vehicule": others, "occupation_pct": occ}
            if others:
                f["incidents_precedents"] = (["OBSTRUCTION", "STRADDLE"] * 3)[:others]
            out.append(f)
    for f in out:
        f["incident_en_clair"] = {"COLLISION": "Collision", "NEAR_MISS": "Risque d'accrochage",
                                  "OBSTRUCTION": "Voie bloquée", "STRADDLE": "Mauvais stationnement"}[f["incident"]]
    return out


# Generates the 34 held-out final-score cases (written after tuning round 2) across all incident types.
def final_cases():
    out = []
    for kind in ("COLLISION", "NEAR_MISS"):
        for geo in ("keep", "false_alarm", None):
            for others in (2, 7):
                out.append({"incident": kind, "duree_s": 1.2, "vehicules": [44, 9], "places": [],
                            "autres_incidents_du_vehicule": others, "controle_geometrique": GEO[geo],
                            "incidents_precedents": ["NEAR_MISS"] * others, "occupation_pct": 41})
    for d in (2.0, 18.0, 35.0, 90.0, 121.0, 600.0):
        for others in (0, 2):
            f = {"incident": "OBSTRUCTION", "duree_s": d, "vehicules": [17], "places": [],
                 "autres_incidents_du_vehicule": others, "occupation_pct": 88}
            if others:
                f["incidents_precedents"] = ["OBSTRUCTION", "NEAR_MISS"]
            out.append(f)
    for occ in (10, 50, 85, 100, "inconnue"):
        for others in (1, 2):
            out.append({"incident": "STRADDLE", "duree_s": 9.0, "vehicules": [23], "places": [3, 4],
                        "autres_incidents_du_vehicule": others, "occupation_pct": occ,
                        "incidents_precedents": (["STRADDLE", "OBSTRUCTION"])[:others]})
    for f in out:
        f["incident_en_clair"] = {"COLLISION": "Collision", "NEAR_MISS": "Risque d'accrochage",
                                  "OBSTRUCTION": "Voie bloquée", "STRADDLE": "Mauvais stationnement"}[f["incident"]]
    return out


# Returns the rulebook text with its thresholds swapped (10 s / 60 s / 70 %) to test it reads the numbers.
def variant_policy(text):
    """Rulebook with other thresholds: 30 s -> 10 s, 120 s -> 60 s, 85 % -> 70 %."""
    for a, b in (("120 s", "60 s"), ("30 s", "10 s"), ("85 %", "70 %")):
        text = text.replace(a, b)
    return text


# Builds decision facts for every decidable incident stored in an event-log database.
def real_cases(db):
    """Facts of every incident recorded in an event log, computed by the application exactly as
    for a live decision (src/llm/llm_decision.decision_facts). Opening the log adds the decision
    columns if it predates them; nothing else is written."""
    from src.events.event_log import EventLog
    from src.llm.llm_decision import DECIDED_TYPES, decision_facts
    log = EventLog(db)
    return [decision_facts(log, e) for e in log.events() if e["type"] in DECIDED_TYPES]


# Asks the model on each case, grades raw and guardrailed answers vs reference(); returns (rows, times).
def run(name, policy, ref_kwargs, consigne="", fresh=False, facts=None):
    rows, times = [], []
    for f in facts if facts is not None else cases(fresh):
        exp = reference(f, **ref_kwargs)
        t0 = time.perf_counter()
        try:
            d = ask_model(f, policy, consigne).model_dump()
            raw = (d["regle"], d["recidive"], d["priorite"], d["action"])
            apply_guardrail(f["incident"], d, policy)
            got = (d["regle"], d["recidive"], d["priorite"], d["action"])
            why = f"{d['comparaison']} / {d['justification']}"
        except Exception as e:  # noqa: BLE001
            raw = got = ("ERREUR", None, None, None)
            why = str(e)[:120]
        times.append(time.perf_counter() - t0)
        decision_ok = got[2:] == exp[2:] and got[0] == exp[0]
        raw_ok = raw[2:] == exp[2:] and raw[0] == exp[0]
        rows.append((f, exp, got, decision_ok, raw_ok, why))
        print(f"{name:9} {'✅' if decision_ok else '❌'}{'' if raw_ok else '(raw ❌)'} {f['incident']:11} "
              f"d={f['duree_s']:<6} occ={f['occupation_pct']!s:<8} geo={f.get('controle_geometrique', '-')[:12]:12} "
              f"rec={f['autres_incidents_du_vehicule']}  exp {exp}  got {got}", flush=True)
    return rows, times


# Formats one run's scores, timings, per-incident accuracy and error table as a Markdown section.
def summary(name, rows, times):
    n = len(rows)
    final = sum(r[3] for r in rows)
    raw = sum(r[4] for r in rows)
    by = Counter()
    for f, *_ in rows:
        by[f["incident"]] += 1
    ok_by = Counter(f["incident"] for f, _, _, ok, _, _ in rows if ok)
    lines = [f"### {name}", "",
             f"- Model alone (rule + priority + action as written): **{raw}/{n}** ({100 * raw / n:.0f} %)",
             f"- After the application's checks (outcome of the cited rule, collision safety): "
             f"**{final}/{n}** ({100 * final / n:.0f} %)",
             f"- Time per decision: median {sorted(times)[n // 2]:.1f} s, max {max(times):.1f} s", "",
             "| Incident | Correct |", "|---|---|"]
    lines += [f"| {k} | {ok_by[k]}/{v} |" for k, v in by.items()]
    errors = [r for r in rows if not r[3]]
    if errors:
        lines += ["", "Errors:", "", "| Facts | Expected | Got | Justification |", "|---|---|---|---|"]
        for f, exp, got, _, _, why in errors:
            facts = f"{f['incident']}, {f['duree_s']} s, occ {f['occupation_pct']}, " \
                    f"{f.get('controle_geometrique', '')}, {f['autres_incidents_du_vehicule']} earlier"
            lines.append(f"| {facts} | {' · '.join(map(str, exp))} | {' · '.join(map(str, got))} | "
                         f"{why.replace('|', '/')} |")
    return "\n".join(lines) + "\n"


# CLI: runs the selected case sets (base, variant, consigne, fresh, final, real) and prints/saves the report.
def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console's cp1252 has no ✅ / ❌
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", action="store_true")
    ap.add_argument("--consigne", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="the cases written after tuning round 1")
    ap.add_argument("--final", action="store_true", help="the cases written after tuning round 2")
    ap.add_argument("--real", type=Path, metavar="DB",
                    help="also every incident recorded in this event log (e.g. data/events_v2.db)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    policy = DEFAULT_POLICY.read_text(encoding="utf-8")
    report = [f"# LLM dispatcher (G4): does it apply the rulebook?\n\nModel `{MODEL}`, temperature 0. "
              f"{len(cases())} tuning cases per run (the prompts were adjusted while looking at these), "
              f"{len(cases(True))} fresh cases (never used for tuning). Expected decisions from "
              f"`reference()` in this script.\n\n## Tuning cases\n"]
    report.append(summary("Rulebook as shipped", *run("base", policy, {})))
    if args.variant or args.all:
        report.append(summary("Changed rulebook (10 s / 60 s / 70 %)",
                              *run("variant", variant_policy(policy), {"t_short": 10, "t_long": 60, "occ": 70})))
    if args.consigne or args.all:
        report.append(summary("Rulebook + consigne du jour (deliveries)",
                              *run("consigne", policy, {"consigne": "livraisons"}, CONSIGNE)))
    if args.fresh or args.all:
        report.append("## Fresh cases (written after tuning round 1; their errors drove round 2)\n")
        report.append(summary("Fresh cases, rulebook as shipped", *run("fresh", policy, {}, fresh=True)))
        report.append(summary("Fresh cases + another consigne (open day: straddling = warning)",
                              *run("fresh+c", policy, {"consigne": "portes_ouvertes"}, CONSIGNE_FRESH, fresh=True)))
    if args.final or args.all:
        report.append("## Final cases (written after the last prompt change, run once)\n")
        report.append(summary("Final cases, rulebook as shipped", *run("final", policy, {}, fresh="final")))
        report.append(summary("Final cases + another consigne (roadworks: blocked lane ≥ 60 s = agent)",
                              *run("final+c", policy, {"consigne": "travaux"}, CONSIGNE_FINAL, fresh="final")))
    if args.real:
        facts = real_cases(args.real)
        report.append(f"## Real incidents recorded from our videos (`{args.real.name}`)\n")
        report.append(summary(f"{len(facts)} real incidents, rulebook as shipped",
                              *run("real", policy, {}, facts=facts)))
    text = "\n".join(report)
    print("\n" + text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"→ {args.out}")


if __name__ == "__main__":
    main()
