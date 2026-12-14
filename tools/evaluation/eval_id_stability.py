"""
Label-free tracking check: do parked cars keep ONE track ID for the whole clip?

Full tracking metrics (MOTA / IDF1, tools/evaluation/eval_tracking.py) need every car boxed in every
frame. This tool only needs the occupancy labels: a slot labelled occupied in EVERY
labelled frame holds the same parked car the whole time (on these short clips), so every
ID the pipeline gives the car in that slot beyond the first is an ID switch.

  python tools/evaluation/eval_id_stability.py --preset r1 --labels data/gt/r1_occupancy.csv
  python tools/evaluation/eval_id_stability.py --preset r1 --labels data/gt/r1_occupancy.csv --far-band off

Per frame, the car in a slot is the track the spatial engine assigned to it (dwell car_id).
Reported: share of always-parked slots that kept a single ID, mean IDs per parked car,
ID switches per parked car per minute, and the share of frames where the slot had a car.
Writes reports/id_stability_<video>.md / .json.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.evaluation.eval_common import (REPORTS_DIR, NullVisualizer, add_video_args, build_engine,  # noqa: E402
                               build_tracker, describe, resolve_video_args)
from tools.evaluation.eval_occupancy import load_labels  # noqa: E402


# Returns the slot ids labelled occupied in every labelled frame (the cars that never move).
def always_parked(labels: Dict[int, Dict[int, int]]) -> List[int]:
    """Slots labelled occupied in every labelled frame (and labelled in all of them)."""
    frames = list(labels.values())
    if not frames:
        return []
    ids = set(frames[0])
    for f in frames[1:]:
        ids &= set(f)
    return sorted(sid for sid in ids if all(f[sid] == 1 for f in frames))


# Computes ID-stability stats from each slot's per-frame car ids: distinct IDs, switches/min, coverage.
def stability(seq: Dict[int, List[Optional[int]]], fps: float) -> Dict:
    """seq: slot id -> car id per frame (None = no car assigned that frame)."""
    rows = {}
    for sid, ids in seq.items():
        seen = [i for i in ids if i is not None]
        switches = sum(1 for a, b in zip(seen, seen[1:]) if a != b)
        rows[sid] = {"distinct_ids": len(set(seen)), "switches": switches,
                     "coverage": len(seen) / len(ids) if ids else 0.0}
    n = len(rows)
    minutes = (max((len(v) for v in seq.values()), default=0) / fps) / 60.0
    tracked = [r for r in rows.values() if r["distinct_ids"]]
    return {
        "parked_slots": n,
        "never_tracked": n - len(tracked),
        "single_id_share": sum(r["distinct_ids"] == 1 for r in tracked) / len(tracked) if tracked else 0.0,
        "mean_ids_per_car": sum(r["distinct_ids"] for r in tracked) / len(tracked) if tracked else 0.0,
        "switches_per_car_per_min": (sum(r["switches"] for r in tracked) / len(tracked) / minutes
                                     if tracked and minutes else 0.0),
        "mean_coverage": sum(r["coverage"] for r in rows.values()) / n if n else 0.0,
        "per_slot": {str(k): v for k, v in sorted(rows.items())},
    }


# Runs the pipeline up to last_frame, recording each slot's assigned car id; returns (seq, fps, speed).
def run(cfg: Dict, slots: List[int], last_frame: int):
    from src.analytics.pipeline import FramePipeline
    from src.video.video_io import FrameReader

    engine = build_engine(cfg)
    reader = FrameReader(cfg["video"], keep_full=bool(cfg.get("far_band")))
    tracker = build_tracker(cfg, fps=reader.fps)
    pipe = FramePipeline(engine, tracker, NullVisualizer())
    seq = {sid: [] for sid in slots}
    n, started = 0, time.perf_counter()
    try:
        while n <= last_frame:
            ok, frame, pos_ms = reader.read()
            if not ok:
                break
            pipe.process(frame, pos_ms / 1000.0, full_frame=reader.last_full)
            for sid in slots:
                seq[sid].append(engine.dwell_data.get(sid, {}).get("car_id"))
            n += 1
    finally:
        reader.release()
        pipe.close()
    return seq, reader.fps, n / max(time.perf_counter() - started, 1e-9)


# CLI: measures whether parked cars keep one track ID and writes the Markdown/JSON report.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_video_args(ap)
    ap.add_argument("--labels", required=True, help="Occupancy labels (frame,slot_id,occupied)")
    ap.add_argument("--out", help="Report path stem (default reports/id_stability_<video>)")
    args = ap.parse_args()
    cfg = resolve_video_args(args)
    labels = load_labels(args.labels)
    slots = always_parked(labels)
    if not slots:
        sys.exit("error: no slot is labelled occupied in every labelled frame")

    print(f"[run] {describe(cfg)} -- {len(slots)} always-parked slots ...")
    seq, fps, speed = run(cfg, slots, max(labels))
    r = stability(seq, fps)
    worst = sorted(r["per_slot"].items(), key=lambda kv: -kv[1]["distinct_ids"])[:10]
    md = "\n".join([
        "# Track ID stability of parked cars", "",
        f"- Video: {describe(cfg)}", f"- Parked cars: slots labelled occupied in every frame of `{args.labels}`", "",
        "| parked cars | kept one ID | mean IDs per car | ID switches / car / min | frames with the car tracked | never tracked |",
        "|---|---|---|---|---|---|",
        f"| {r['parked_slots']} | {r['single_id_share']:.1%} | {r['mean_ids_per_car']:.2f} | "
        f"{r['switches_per_car_per_min']:.2f} | {r['mean_coverage']:.1%} | {r['never_tracked']} |", "",
        "A parked car should keep one ID; every extra ID is a track that broke and restarted.", "",
        "Most IDs: " + ", ".join(f"slot {k} ({v['distinct_ids']} IDs)" for k, v in worst if v["distinct_ids"] > 1), ""])
    print("\n" + md)
    stem = Path(args.out) if args.out else REPORTS_DIR / f"id_stability_{Path(cfg['video']).stem}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps({"settings": cfg, "labels": args.labels, "fps": speed, **r},
                                                    indent=2, default=str), encoding="utf-8")
    print(f"[OK] wrote {stem}.md / .json")


if __name__ == "__main__":
    main()
