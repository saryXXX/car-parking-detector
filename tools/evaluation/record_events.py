"""
Run the dashboard pipeline on a video WITHOUT the dashboard and record its events into the
event log (data/events.db): slot changes, incidents, and the keyframes of every collision /
near-miss alert. Used to build an evaluation set for the local LLM reviewer
(tools/evaluation/eval_llm_review.py), and to fill the history the LLM answers questions about.

    python tools/evaluation/record_events.py --preset r1
    python tools/evaluation/record_events.py --preset r1 --same-depth 10 --tag no-depth-gate
        # turns the oblique same-depth gate off: brings back the 7 false near misses the gate
        # removed (cars behind a parked one) -- known false alarms for the LLM evaluation
    python tools/evaluation/record_events.py --preset r2 --review   # also ask the LLM about each alert
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.evaluation.eval_common import NullVisualizer, add_video_args, build_engine, build_tracker, describe, resolve_video_args  # noqa: E402


# CLI: runs the pipeline headless on a video and records its events (and optional LLM reviews) to the DB.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_video_args(ap)
    ap.add_argument("--same-depth", type=float, help="Override SpatialEngine.OBLIQUE_SAME_DEPTH (0.2); "
                                                     "a large value disables the gate")
    ap.add_argument("--tag", default="", help="Text added to the run's source name")
    ap.add_argument("--review", action="store_true", help="Review every alert with the local LLM")
    ap.add_argument("--db", default="data/events.db")
    ap.add_argument("--collision-model", help="LightGBM weights: use the ML collision mode instead of the rules")
    args = ap.parse_args()
    cfg = resolve_video_args(args)

    from src.events.event_log import EventLog
    from src.events.event_recorder import EventRecorder
    from src.analytics.incident_log import IncidentLog
    from src.analytics.pipeline import FramePipeline
    from src.video.replay_cache import ui_record
    from src.video.video_io import FrameReader

    engine = build_engine(cfg, collision_model=args.collision_model)
    if args.same_depth is not None:
        engine.OBLIQUE_SAME_DEPTH = args.same_depth
    reader = FrameReader(cfg["video"], keep_full=bool(cfg.get("far_band")))
    if not reader.isOpened():
        sys.exit(f"error: cannot open {cfg['video']}")
    pipe = FramePipeline(engine, build_tracker(cfg, fps=reader.fps), NullVisualizer())

    log = EventLog(args.db)
    source = Path(cfg["video"]).name + (f" [{args.tag}]" if args.tag else "")
    run_id = log.start_run(source, "video", config=cfg["config"], model=cfg["model"], fps=reader.fps)
    incidents = IncidentLog()
    worker = None
    if args.review:
        from src.llm import llm_reviewer
        ok, msg = llm_reviewer.status()
        if not ok:
            sys.exit(f"error: {msg}")
        worker = llm_reviewer.get_worker(log)
    rec_ = EventRecorder(log, run_id, incidents, engine.slots, review=worker.submit if worker else None,
                         view="top_down" if cfg["aerial"] else "oblique")

    print(f"Recording events: {describe(cfg)} -> run {run_id}")
    started, n = time.perf_counter(), 0
    try:
        while True:
            ok, frame, pos_ms = reader.read()
            if not ok:
                break
            t = pos_ms / 1000.0
            _, analytics, tracks = pipe.process(frame, t, full_frame=reader.last_full)
            rec = ui_record(analytics)
            incidents.update(rec, t)
            rec_.update(t, rec, frame, tracks)
            n += 1
            if n % 50 == 0:
                print(f"  {n} frames · {n / (time.perf_counter() - started):.1f} fps")
        rec_.finish(complete=True)
    finally:
        reader.release()
        pipe.close()

    counts = incidents.counts()
    alerts = log.events(run_id, ("COLLISION", "NEAR_MISS"))
    print(f"Done: {n} frames, incidents {counts}, {len(alerts)} alerts with keyframes "
          f"in {log.keyframe_dir}/<event_id>/ (event ids {[e['event_id'] for e in alerts]})")
    if worker:
        print("Waiting for the LLM reviews...")
        worker.unload()
        worker._pool.shutdown(wait=True)
        for e in log.events(run_id, ("COLLISION", "NEAR_MISS")):
            print(f"  #{e['event_id']} {e['type']} {e['track_ids']}: {e['llm_verdict']} "
                  f"({e['llm_confidence']}) {e['llm_cause'] or ''} -- {e['llm_explanation']}")


if __name__ == "__main__":
    main()
