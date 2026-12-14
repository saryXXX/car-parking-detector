"""
Score slot occupancy against hand-labelled ground truth.

The video runs through the same pipeline as the dashboard (GMC-warped slots, same detector,
aerial / oblique rules -- see src/video/presets.py), and at every labelled frame the slots shown
as occupied are compared with the labels.

  # 1. label ~10 frames (one every few seconds) -- see tools/evaluation/label_slots_interactive.py
  python tools/evaluation/label_slots_interactive.py --preset r2 --out data/gt/r2_occupancy.csv --every-sec 3

  # 2. score it
  python tools/evaluation/eval_occupancy.py --preset r2 --labels data/gt/r2_occupancy.csv
  python tools/evaluation/eval_occupancy.py --preset r1 --labels data/gt/r1_occupancy.csv \
      --modes rule cnn fusion --weights runs/classify/train/weights/best.pt

labels CSV columns: frame,slot_id,occupied (0/1); frame is the 0-based index in the video.
A slot counts as predicted-occupied when its hysteresis state is occupied OR a car is
straddling it (what the dashboard counts). Labels on slots that are out of view at that
frame (moving camera) are skipped and reported.

Writes reports/occupancy_eval_<video>.md and .json.
"""

import argparse
import csv
import json
import sys
import itertools
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analytics.metrics import binary_metrics, count_errors  # noqa: E402
from tools.evaluation.eval_common import (REPORTS_DIR, NullVisualizer, add_video_args, build_engine,  # noqa: E402
                               build_tracker, describe, resolve_video_args)

Labels = Dict[int, Dict[int, int]]           # frame -> slot id -> 0/1
Predictions = Dict[int, Dict[int, bool]]     # frame -> visible slot id -> occupied


# Reads the occupancy label CSV into {frame: {slot_id: 0/1}}.
def load_labels(path) -> Labels:
    by_frame: Labels = defaultdict(dict)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_frame[int(row["frame"])][int(row["slot_id"])] = int(row["occupied"])
    return dict(by_frame)


# Compares predicted vs labelled occupancy on visible slots: overall metrics, count error, per-slot stats.
def score(labels: Labels, preds: Predictions) -> Dict:
    """Compare labels with predictions. Slots missing from preds[frame] were out of view."""
    y_true: List[int] = []
    y_pred: List[int] = []
    gt_counts, pred_counts = [], []
    per_slot = defaultdict(lambda: {"n": 0, "tp": 0, "tn": 0, "fp": 0, "fn": 0})
    per_frame = []
    skipped = 0
    for frame in sorted(labels):
        visible = preds.get(frame)
        if visible is None:
            skipped += len(labels[frame])  # video ended before this frame
            continue
        g_n = p_n = 0
        for sid, gt in labels[frame].items():
            if sid not in visible:
                skipped += 1
                continue
            p = int(visible[sid])
            y_true.append(gt)
            y_pred.append(p)
            g_n += gt
            p_n += p
            s = per_slot[sid]
            s["n"] += 1
            s[("tp" if p else "fn") if gt else ("fp" if p else "tn")] += 1
        gt_counts.append(g_n)
        pred_counts.append(p_n)
        per_frame.append({"frame": frame, "gt_occupied": g_n, "pred_occupied": p_n})
    worst = sorted(((sid, s) for sid, s in per_slot.items() if s["fp"] + s["fn"]),
                   key=lambda kv: -(kv[1]["fp"] + kv[1]["fn"]))
    return {**binary_metrics(y_true, y_pred), "skipped_not_visible": skipped,
            "count_error": count_errors(gt_counts, pred_counts), "per_frame": per_frame,
            "worst_slots": [{"slot_id": sid, **s} for sid, s in worst[:15]],
            "per_slot": {str(sid): s for sid, s in sorted(per_slot.items())}}


# Groups slots two ways for the report: by name series letter and by polygon-area third (small/medium/large).
def slot_groups(slots: List[Dict]) -> Dict[str, Dict[int, str]]:
    """Two ways to split the score:
    * series: the letters of the slot name (Slot_A1 -> "A", Slot_M12 -> "M"), i.e. how the
      slot was made (painted-line trace, auto-detected car, hand-drawn...);
    * size: thirds by polygon area in frame 0. On an oblique camera small = far away."""
    # Returns a polygon's area in pixels (shoelace formula).
    def area(poly):
        x, y = np.asarray(poly, float).T
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    series = {}
    for s in slots:
        name = str(s.get("name", "")).removeprefix("Slot_")
        series[s["id"]] = "".join(itertools.takewhile(str.isalpha, name)) or "?"
    areas = {s["id"]: area(s["polygon"]) for s in slots}
    lo, hi = np.percentile(list(areas.values()), [100 / 3, 200 / 3]) if areas else (0, 0)
    size = {sid: ("1 small / far" if a <= lo else "3 large / near" if a > hi else "2 medium")
            for sid, a in areas.items()}
    return {"series": series, "size": size}


# Sums per-slot confusion counts by group and returns accuracy/precision/recall metrics for each group.
def breakdown(per_slot: Dict[str, Dict], groups: Dict[int, str]) -> Dict[str, Dict]:
    """binary_metrics per group, from the per-slot confusion counts."""
    acc = defaultdict(lambda: {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "slots": 0})
    for sid, c in per_slot.items():
        g = acc[groups.get(int(sid), "?")]
        g["slots"] += 1
        for k in ("tp", "tn", "fp", "fn"):
            g[k] += c[k]
    out = {}
    for name, c in sorted(acc.items()):
        m = binary_metrics([1] * (c["tp"] + c["fn"]) + [0] * (c["tn"] + c["fp"]),
                           [1] * c["tp"] + [0] * c["fn"] + [0] * c["tn"] + [1] * c["fp"])
        out[name] = {**m, "slots": c["slots"]}
    return out


# Runs the pipeline in one occupancy mode (rule/cnn/fusion) to the last labelled frame and scores it.
def run_mode(cfg: Dict, labels: Labels, mode: str, weights: str) -> Dict:
    from src.analytics.pipeline import FramePipeline
    from src.video.video_io import FrameReader

    classifier = None
    if mode != "rule":
        from src.slots.slot_classifier import SlotClassifier
        classifier = SlotClassifier(weights, every_n_frames=1)
    engine = build_engine(cfg, occupancy_mode=mode, classifier=classifier)
    reader = FrameReader(cfg["video"], keep_full=bool(cfg.get("far_band")))
    if not reader.isOpened():
        sys.exit(f"error: cannot open {cfg['video']}")
    tracker = build_tracker(cfg, fps=reader.fps)
    pipe = FramePipeline(engine, tracker, NullVisualizer())

    last = max(labels)
    preds: Predictions = {}
    flips, prev = 0, {}
    frame_idx, started = 0, time.perf_counter()
    try:
        while frame_idx <= last:
            ok, frame, pos_ms = reader.read()
            if not ok:
                break
            _, analytics, _ = pipe.process(frame, pos_ms / 1000.0, full_frame=reader.last_full)
            straddled = set(analytics["straddled_slot_ids"])
            for sid, state in engine.occupancy_state.items():
                flips += int(sid in prev and prev[sid] != state)
                prev[sid] = state
            if frame_idx in labels:
                preds[frame_idx] = {s["id"]: bool(engine.occupancy_state.get(s["id"]) or s["id"] in straddled)
                                    for s in engine.slots if s.get("is_visible", True)}
            frame_idx += 1
    finally:
        reader.release()
        pipe.close()
    elapsed = time.perf_counter() - started

    result = score(labels, preds)
    minutes = frame_idx / reader.fps / 60.0
    result.update(mode=mode, frames_processed=frame_idx, pipeline_fps=frame_idx / max(elapsed, 1e-9),
                  flips_per_slot_per_min=flips / max(1, len(engine.occupancy_state)) / max(minutes, 1e-9))
    return result


# Renders the occupancy results of all modes, worst slots and per-group breakdowns as a Markdown report.
def to_markdown(cfg: Dict, labels_path: str, rows: List[Dict], groups: Dict = None) -> str:
    out = ["# Occupancy evaluation", "", f"- Video: {describe(cfg)}", f"- Slot config: `{cfg['config']}`",
           f"- Labels: `{labels_path}`", "",
           "| mode | n | accuracy | precision | recall | F1 | count MAE | count bias | flips/slot/min | fps |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ce = r["count_error"]
        out.append(f"| {r['mode']} | {r['n']} | {r['accuracy']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | "
                   f"{r['f1']:.3f} | {ce['mae']:.2f} | {ce['bias']:+.2f} | {r['flips_per_slot_per_min']:.2f} | "
                   f"{r['pipeline_fps']:.1f} |")
    out += ["", "*count MAE / bias*: error on the number of occupied slots per labelled frame "
            "(bias > 0 = over-counting). *flips*: occupancy state changes per slot per minute "
            "(lower = steadier display).", ""]
    for r in rows:
        if r["skipped_not_visible"]:
            out.append(f"- `{r['mode']}`: {r['skipped_not_visible']} labels skipped (slot out of view)")
        if r["worst_slots"]:
            worst = ", ".join(f"{w['slot_id']} (FP {w['fp']}, FN {w['fn']})" for w in r["worst_slots"][:10])
            out.append(f"- `{r['mode']}` most-missed slots: {worst}")
    for kind, title in (("series", "slot series (how the slot was made)"),
                        ("size", "slot size (oblique camera: small = far)")):
        if not groups or not rows:
            break
        per_mode = [breakdown(r["per_slot"], groups[kind]) for r in rows]
        out += ["", f"## By {title}", "",
                "| group | slots | " + " | ".join(f"{r['mode']} acc | {r['mode']} recall" for r in rows) + " |",
                "|---|---|" + "---|---|" * len(rows)]
        for name in sorted(per_mode[0]):
            cells = " | ".join(f"{b[name]['accuracy']:.3f} | {b[name]['recall']:.3f}" for b in per_mode)
            out.append(f"| {name} | {per_mode[0][name]['slots']} | {cells} |")
    return "\n".join(out) + "\n"


# CLI: scores occupancy for each requested mode against the labels and writes the Markdown/JSON report.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_video_args(ap)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--weights", default="runs/classify/train/weights/best.pt",
                    help="Slot classifier weights for cnn/fusion modes")
    ap.add_argument("--modes", nargs="+", default=["rule"], choices=["rule", "cnn", "fusion"])
    ap.add_argument("--out", help="Report path stem (default reports/occupancy_eval_<video>)")
    args = ap.parse_args()

    cfg = resolve_video_args(args)
    if not cfg.get("config"):
        sys.exit("error: give --preset or --config")
    labels = load_labels(args.labels)
    if not labels:
        sys.exit(f"error: no labels in {args.labels}")

    rows = []
    for mode in args.modes:
        if mode != "rule" and not Path(args.weights).exists():
            print(f"[skip] mode={mode}: classifier weights not found at {args.weights}")
            continue
        print(f"[run] mode={mode} on {describe(cfg)} ...")
        rows.append(run_mode(cfg, labels, mode, args.weights))

    from src.analytics.spatial_engine import SpatialEngine
    md = to_markdown(cfg, args.labels, rows, slot_groups(SpatialEngine(config_path=cfg["config"]).slots))
    print("\n" + md)
    stem = Path(args.out) if args.out else REPORTS_DIR / f"occupancy_eval_{Path(cfg['video']).stem}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps({"settings": cfg, "labels": args.labels, "results": rows},
                                                    indent=2), encoding="utf-8")
    print(f"[OK] wrote {stem}.md / .json")


if __name__ == "__main__":
    main()
