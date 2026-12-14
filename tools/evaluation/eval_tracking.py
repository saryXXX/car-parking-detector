"""
Score vehicle tracking (MOTA, IDF1, ID switches, ...) against a ground-truth track file.

Ground truth comes from CVAT (free, open source): create a task with the video, draw a box
around EVERY vehicle and use "track" mode so parked cars are interpolated between keyframes,
then export as "MOT 1.1". Boxes are in the video's native resolution; this tool scales
them to the 1280x720 frames the pipeline sees.

  # Pre-annotations: export our own tracks, import them into CVAT (MOT 1.1) and fix them.
  python tools/evaluation/eval_tracking.py --preset r1 --export-only

  # Score
  python tools/evaluation/eval_tracking.py --preset r1 --gt data/gt/r1_gt.txt

Unlabelled vehicles count as false positives, so label all of them (or crop the
evaluation with --frames). Pre-annotating from the tracker is faster but anchors you on
its boxes: check every frame you accept, especially cars it missed.

Writes reports/tracking_eval_<video>.md / .json and the predicted tracks (MOT format,
native resolution) to reports/tracks_<video>.txt -- also readable by TrackEval for HOTA.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analytics.metrics import mot_metrics, read_mot, write_mot  # noqa: E402
from src.video.video_io import PIPELINE_SIZE  # noqa: E402
from tools.evaluation.eval_common import (REPORTS_DIR, add_video_args, build_tracker, describe,  # noqa: E402
                               resolve_video_args)


# Returns the video's native frame width in pixels (to scale ground-truth boxes).
def native_width(path: str) -> int:
    cap = cv2.VideoCapture(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    return w


# Runs the tracker over the video (up to last_frame, -1 = all); returns ({frame: [(id, bbox)]}, fps).
def run_tracker(cfg: dict, last_frame: int):
    from src.video.video_io import FrameReader
    reader = FrameReader(cfg["video"], keep_full=bool(cfg.get("far_band")))
    if not reader.isOpened():
        sys.exit(f"error: cannot open {cfg['video']}")
    tracker = build_tracker(cfg, fps=reader.fps)
    pred, idx, started = {}, 0, time.perf_counter()
    try:
        while last_frame < 0 or idx <= last_frame:
            ok, frame, _ = reader.read()
            if not ok:
                break
            pred[idx] = [(int(v["id"]), tuple(float(c) for c in v["bbox"])) for v in tracker.track(frame, full_frame=reader.last_full)]
            idx += 1
    finally:
        reader.release()
    return pred, idx / max(time.perf_counter() - started, 1e-9)


# CLI: exports predicted tracks in MOT format and, with --gt, scores MOTA/IDF1 and writes the report.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_video_args(ap)
    ap.add_argument("--gt", help="Ground truth, MOTChallenge format (CVAT 'MOT 1.1' export)")
    ap.add_argument("--export-only", action="store_true", help="Only write the predicted tracks")
    ap.add_argument("--frames", help="Evaluate a 0-based frame range only, e.g. 0-149")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU for a detection to match the GT")
    ap.add_argument("--gt-scale", type=float,
                    help="Multiplier from GT coordinates to pipeline pixels (default: auto from video width)")
    args = ap.parse_args()
    if not args.gt and not args.export_only:
        ap.error("give --gt, or --export-only to just write predictions")

    cfg = resolve_video_args(args)
    w = native_width(cfg["video"])
    to_pipe = args.gt_scale or (PIPELINE_SIZE[0] / w if w > PIPELINE_SIZE[0] else 1.0)
    name = Path(cfg["video"]).stem

    gt = read_mot(args.gt, scale=to_pipe) if args.gt else {}
    if args.frames:
        lo, hi = (int(v) for v in args.frames.split("-"))
    else:
        lo, hi = (min(gt), max(gt)) if gt else (0, -1)

    print(f"[run] tracking {describe(cfg)} ...")
    pred, fps = run_tracker(cfg, hi)
    pred_path = REPORTS_DIR / f"tracks_{name}.txt"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    write_mot(str(pred_path), pred, scale=1.0 / to_pipe)
    print(f"[OK] predicted tracks ({len(pred)} frames, {fps:.1f} fps) -> {pred_path}")
    if args.export_only:
        return

    if not pred:
        sys.exit("error: no frames could be read from the video")
    frames = range(lo, min(hi, max(pred)) + 1)
    in_range = lambda d: {f: v for f, v in d.items() if lo <= f <= hi}
    m = mot_metrics(in_range(gt), in_range(pred), iou_threshold=args.iou, frames=frames)
    m["tracker_fps"] = fps

    md = "\n".join([
        "# Tracking evaluation", "",
        f"- Video: {describe(cfg)}", f"- Ground truth: `{args.gt}` (frames {lo}-{frames[-1]}, IoU >= {args.iou})", "",
        "| MOTA | IDF1 | MOTP (IoU) | precision | recall | ID switches | FP | FN | GT ids | pred ids | fps |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        f"| {m['mota']:.3f} | {m['idf1']:.3f} | {m['motp']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | "
        f"{m['idsw']} | {m['fp']} | {m['fn']} | {m['gt_ids']} | {m['pred_ids']} | {fps:.1f} |", "",
        "*MOTA* counts every miss, false alarm and ID switch; *IDF1* measures how long each car keeps "
        "one ID; *pred ids* far above *GT ids* means tracks are breaking up.", ""])
    print("\n" + md)
    stem = REPORTS_DIR / f"tracking_eval_{name}"
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps({"settings": cfg, "gt": args.gt, "metrics": m}, indent=2),
                                         encoding="utf-8")
    print(f"[OK] wrote {stem}.md / .json")


if __name__ == "__main__":
    main()
