"""
Measure the local LLM alert reviewer (G1) against hand labels, before trusting its badges.

Labels: a CSV with columns  event_id,true_label  where true_label is collision, near_miss
or false_alarm (look at data/events/<event_id>/strip.jpg to decide). Events come from the
event log, e.g. after tools/evaluation/record_events.py.

    python tools/evaluation/eval_llm_review.py --db data/events_eval.db --labels data/gt/llm_review_labels.csv
    python tools/evaluation/eval_llm_review.py ... --frames      # send the 5 keyframes instead of the strip
    python tools/evaluation/eval_llm_review.py ... --reuse       # score the verdicts already stored

The costly error is a REAL alert the LLM calls a false alarm ("dismissed"): the dashboard
only tags alerts, but an operator could trust the tag.
"""

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

TRUE = ("collision", "near_miss", "false_alarm")
PRED = ("collision", "near_miss", "false_alarm", "uncertain", "failed")


# Reads the hand-label CSV into {event_id: true_label}; exits on an unknown label.
def load_labels(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = {int(r["event_id"]): r["true_label"].strip() for r in csv.DictReader(f)}
    bad = {k: v for k, v in rows.items() if v not in TRUE}
    if bad:
        sys.exit(f"error: unknown labels {bad} (use {', '.join(TRUE)})")
    return rows


# Tallies (true, predicted) pairs: confusion counts, real alerts confirmed/dismissed, false alarms caught.
def summarize(pairs):
    """pairs: [(true, pred)]. Counts the two errors that matter."""
    conf = Counter(pairs)
    real = [p for t, p in pairs if t != "false_alarm"]
    fake = [p for t, p in pairs if t == "false_alarm"]
    return {
        "confusion": conf,
        "n": len(pairs),
        "real_alerts": len(real),
        "real_dismissed": sum(p == "false_alarm" for p in real),
        "real_confirmed": sum(p in ("collision", "near_miss") for p in real),
        "false_alarms": len(fake),
        "false_alarms_caught": sum(p == "false_alarm" for p in fake),
        "uncertain_or_failed": sum(p in ("uncertain", "failed") for _, p in pairs),
    }


# Renders the reviewer evaluation summary and confusion matrix as a Markdown report.
def to_markdown(s, args, seconds, model):
    lines = [
        "# LLM alert review (G1) evaluation", "",
        f"- Model `{model}` via Ollama · images: {'5 keyframes' if args.frames else 'one strip of 5 crops'}",
        f"- Events: `{args.db}` · labels: `{args.labels}` ({s['n']} alerts)",
        f"- Mean time per review: {seconds:.1f} s" if seconds else "- Verdicts reused from the event log", "",
        "| | |", "|---|---|",
        f"| False alarms correctly tagged | **{s['false_alarms_caught']} / {s['false_alarms']}** |",
        f"| Real alerts confirmed | **{s['real_confirmed']} / {s['real_alerts']}** |",
        f"| Real alerts wrongly called false alarm (costly) | **{s['real_dismissed']} / {s['real_alerts']}** |",
        f"| Uncertain or failed | {s['uncertain_or_failed']} |", "",
        "Confusion (rows = hand label, columns = LLM):", "",
        "| true \\ LLM | " + " | ".join(PRED) + " |", "|---" * (len(PRED) + 1) + "|",
    ]
    for t in TRUE:
        lines.append(f"| {t} | " + " | ".join(str(s["confusion"][(t, p)]) for p in PRED) + " |")
    return "\n".join(lines) + "\n"


# CLI: reviews (or reuses verdicts for) each labelled alert, scores the LLM and writes the report.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/events.db")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--frames", action="store_true", help="Send the 5 keyframes instead of the strip")
    ap.add_argument("--reuse", action="store_true", help="Score stored verdicts, do not call the model")
    ap.add_argument("--out", default="reports/llm_review_eval.md")
    args = ap.parse_args()

    from src.llm import llm_reviewer
    from src.events.event_log import EventLog

    log = EventLog(args.db)
    labels = load_labels(args.labels)
    if not args.reuse:
        ok, msg = llm_reviewer.status()
        if not ok:
            sys.exit(f"error: {msg}")
    pairs, spent = [], []
    for eid, true in sorted(labels.items()):
        if not args.reuse:
            t0 = time.perf_counter()
            llm_reviewer.review_event(log, eid, tile=not args.frames)
            spent.append(time.perf_counter() - t0)
        ev = log.event(eid)
        if ev is None:
            sys.exit(f"error: no event {eid} in {args.db}")
        pred = ev["llm_verdict"] if ev["llm_status"] == "done" else "failed"
        pairs.append((true, pred))
        print(f"#{eid:<5} {true:<12} -> {pred:<12} {ev['llm_confidence'] or '':<5} {ev['llm_cause'] or ''} "
              f"| {ev['llm_explanation'] or ''}")
    s = summarize(pairs)
    md = to_markdown(s, args, sum(spent) / len(spent) if spent else 0.0, llm_reviewer.MODEL)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md, encoding="utf-8")
    print("\n" + md + f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
