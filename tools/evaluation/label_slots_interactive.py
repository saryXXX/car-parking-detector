"""
Interactive ground-truth labeler for slot occupancy (live URL or recorded clip).

Samples frames at a fixed interval, overlays the slot polygons exactly where the pipeline
sees them (frames resized to the pipeline's 1280x720, slots moved with the camera by the
same keyframe GMC), and lets you click each slot to cycle empty -> occupied -> unset.

The model's predictions are deliberately NOT shown: labels made by correcting the model
end up agreeing with it more than they should.

Writes labels.csv (frame,slot_id,occupied) for tools/evaluation/eval_occupancy.py and
tools/training/build_slot_dataset.py --source video:

  python tools/evaluation/label_slots_interactive.py --preset r2 --out data/gt/r2_occupancy.csv --every-sec 3
  python tools/evaluation/eval_occupancy.py --preset r2 --labels data/gt/r2_occupancy.csv

  # your own camera
  python src/slots/calibrate.py --source <video_or_rtsp_url> --output configs/my_cam.json
  python tools/evaluation/label_slots_interactive.py --video <video_or_rtsp_url> \
      --config configs/my_cam.json --out my_cam_labels.csv --every-sec 5

Controls (per sampled frame):
  Colours match the dashboard: RED = occupied (a car is there), GREEN = empty, CYAN = not labeled.
  Click a slot   : cycle its label  occupied (red) -> empty (green) -> unset (cyan)
  [A] / [E]      : set every still-unset visible slot to occupied / empty
                   (on a mostly full lot: press A, then click each empty bay once -> green)
  [C]            : clear this frame's labels
  [N] / [Space]  : accept this frame, go to the next sample
  [S]            : accept, save and quit
  [Q] / [ESC]    : save the accepted frames and quit (current frame is dropped)
The window can be resized; with --resume, frames already in --out are kept and skipped.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.detection.motion_compensator import CameraMotionCompensator  # noqa: E402
from src.analytics.spatial_engine import SpatialEngine  # noqa: E402
from src.video.video_io import fit_pipeline  # noqa: E402
from tools.evaluation.eval_common import VIDEO_PRESETS  # noqa: E402

UNSET, EMPTY, OCCUPIED = -1, 0, 1
# BGR. Same convention as the dashboard: red = occupied, green = free.
# Unlabeled = bright cyan outline, no fill: gray vanished on overcast / near-monochrome footage.
COLORS = {UNSET: (255, 255, 0), EMPTY: (0, 200, 0), OCCUPIED: (0, 0, 230)}


# True if the point lies inside or on the edge of the polygon.
def point_in_poly(pt, poly):
    return cv2.pointPolygonTest(np.array(poly, dtype=np.float32), pt, False) >= 0


# Loads slot polygons from a config file via SpatialEngine (accepts both config shapes).
def load_slots(config_path):
    """Slots from either config shape (flat list, or {"slots": [...]} from src/slots/calibrate.py)."""
    return SpatialEngine(config_path=str(config_path)).slots


# Reads an existing labels CSV as (frame, slot_id, occupied) tuples, for --resume.
def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [(int(r["frame"]), int(r["slot_id"]), int(r["occupied"])) for r in csv.DictReader(f)]


class InteractiveLabeler:
    # Opens the video, sets the sampling interval, optional camera-motion compensation and prior labels.
    def __init__(self, source, slots, every_sec, max_frames, use_gmc=True, rows=()):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.every_n = max(1, int(round(every_sec * self.fps)))
        self.max_frames = max_frames
        self.base_slots = slots
        self.slots = slots
        self.gmc = CameraMotionCompensator() if use_gmc else None
        self.rows = list(rows)  # (frame_idx, slot_id, occupied)
        self.done_frames = {r[0] for r in self.rows}
        self.labels = {}
        self.window = "Slot labeler -- click=cycle  A/E=fill unset  C=clear  N/space=accept  S=save+quit  Q=quit"

    # On left click, cycles the clicked slot's label: unset -> occupied -> empty -> unset.
    def mouse_callback(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for s in self.slots:
            if point_in_poly((x, y), s["polygon"]):
                cur = self.labels[s["id"]]
                self.labels[s["id"]] = {UNSET: OCCUPIED, OCCUPIED: EMPTY, EMPTY: UNSET}[cur]
                break

    # Returns the frame with slots coloured by label, slot ids, a status banner and the colour legend.
    def draw(self, frame, frame_idx):
        img = frame.copy()
        overlay = img.copy()
        for s in self.slots:
            if self.labels[s["id"]] != UNSET:
                cv2.fillPoly(overlay, [np.array(s["polygon"], np.int32)], COLORS[self.labels[s["id"]]])
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
        small = len(self.slots) > 80  # dense lots: thin outlines, small ids
        for s in self.slots:
            pts = np.array(s["polygon"], np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts], True, COLORS[self.labels[s["id"]]], 1 if small else 2, cv2.LINE_AA)
            cx, cy = (int(v) for v in np.mean(s["polygon"], axis=0))
            scale, thick = (0.3, 1) if small else (0.55, 1)
            cv2.putText(img, str(s["id"]), (cx - 6, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                        thick + 2, cv2.LINE_AA)  # dark halo: readable on white cars and grey asphalt
            cv2.putText(img, str(s["id"]), (cx - 6, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                        thick, cv2.LINE_AA)
        h, w = img.shape[:2]
        n_labeled = sum(1 for v in self.labels.values() if v != UNSET)
        self._banner(img, f"frame {frame_idx} | labeled {n_labeled}/{len(self.slots)} | "
                          f"frames done: {len({r[0] for r in self.rows})}   N=next  S=save+quit")
        cv2.rectangle(img, (0, h - 56), (w, h - 30), (20, 20, 20), -1)
        x = 10
        for text, color in (("RED = occupied (car)", COLORS[OCCUPIED]), ("GREEN = empty", COLORS[EMPTY]),
                            ("CYAN = not labeled", COLORS[UNSET]), ("A = all cyan -> red", (255, 255, 255))):
            cv2.putText(img, text, (x, h - 37), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
                        cv2.LINE_AA)
            x += 230
        return img

    # Draws a dark status bar with the given text along the bottom of the image, in place.
    @staticmethod
    def _banner(img, text):
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, h - 30), (w, h), (20, 20, 20), -1)
        cv2.putText(img, text, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    # True if the user closed the labeler window (or it no longer exists).
    def _window_closed(self):
        try:
            return cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    # Adds this frame's set (non-unset) slot labels to the rows to be saved.
    def _accept(self, frame_idx):
        for sid, lab in self.labels.items():
            if lab != UNSET:
                self.rows.append((frame_idx, sid, lab))

    # Main loop: samples frames, warps slots with the camera, handles keys/clicks, always saves on exit.
    def run(self, out_path):
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)  # resizable; clicks stay in image coords
        cv2.setMouseCallback(self.window, self.mouse_callback)
        frame_idx = n_sampled = 0
        last_img = None
        self.stop_reason = "end of video"
        try:
            while self.max_frames == 0 or n_sampled < self.max_frames:
                ok, frame = self.cap.read()
                if not ok:
                    break
                frame = fit_pipeline(frame)
                h, w = frame.shape[:2]
                if self.gmc is not None:  # every frame, so the keyframe tracking stays in sync
                    self.gmc.update(frame)
                if frame_idx % self.every_n or frame_idx in self.done_frames:
                    # Seeking to the next sample decodes several 4K frames: keep the window
                    # responsive (otherwise Windows marks it "Not Responding") and say so.
                    if last_img is not None:
                        busy = last_img.copy()
                        self._banner(busy, f"Loading next frame... ({frame_idx}/{frame_idx - frame_idx % self.every_n + self.every_n})")
                        cv2.imshow(self.window, busy)
                    cv2.waitKey(1)
                    if last_img is not None and self._window_closed():
                        self.stop_reason = "window closed"
                        return
                    frame_idx += 1
                    continue

                if self.gmc is not None:
                    warped = self.gmc.transform_polygons(self.base_slots, frame_width=w, frame_height=h)
                    self.slots = [s for s in warped if s["is_visible"]]
                self.labels = {s["id"]: UNSET for s in self.slots}
                while True:
                    last_img = self.draw(frame, frame_idx)
                    cv2.imshow(self.window, last_img)
                    key = cv2.waitKey(20) & 0xFF
                    if key in (ord('a'), ord('e')):
                        fill = OCCUPIED if key == ord('a') else EMPTY
                        self.labels = {sid: fill if v == UNSET else v for sid, v in self.labels.items()}
                    elif key == ord('c'):
                        self.labels = {sid: UNSET for sid in self.labels}
                    elif key in (ord('n'), ord(' ')):
                        self._accept(frame_idx)
                        n_sampled += 1
                        break
                    elif key == ord('s'):
                        self._accept(frame_idx)
                        self.stop_reason = "S pressed"
                        return
                    elif key in (ord('q'), 27):
                        self.stop_reason = "Q pressed (current frame not kept)"
                        return
                    elif self._window_closed():
                        self.stop_reason = "window closed (current frame not kept)"
                        return
                frame_idx += 1
        finally:
            self._save(out_path)
            cv2.destroyAllWindows()
            self.cap.release()

    # Writes all accepted labels to the CSV (sorted) and prints why labeling stopped.
    def _save(self, out_path):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "slot_id", "occupied"])
            w.writerows(sorted(self.rows))
        print(f"[OK] Wrote {len(self.rows)} labeled rows ({len({r[0] for r in self.rows})} frames) to {out_path}"
              f" -- stopped: {getattr(self, 'stop_reason', 'end of video')}")
        if getattr(self, "stop_reason", "") != "end of video":
            print("     To continue later, run the same command with --resume added.")


# CLI: resolves video/config (preset or flags), handles --resume, and starts the interactive labeler.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(VIDEO_PRESETS), help="Bundled video (src/video/presets.py)")
    ap.add_argument("--video", "--source", dest="video", help="Video file path or RTSP/HTTP stream URL")
    ap.add_argument("--config", type=Path, help="Slot polygon config (from src/slots/calibrate.py)")
    ap.add_argument("--out", required=True, type=Path, help="Output labels.csv")
    ap.add_argument("--every-sec", type=float, default=5.0, help="Seconds between sampled frames")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="Stop after labeling this many frames (0 = until source ends or you quit)")
    ap.add_argument("--no-gmc", action="store_true", help="Fixed camera: don't move slots with the image")
    ap.add_argument("--resume", action="store_true", help="Keep frames already labeled in --out")
    args = ap.parse_args()

    preset = VIDEO_PRESETS.get(args.preset, {})
    video, config = args.video or preset.get("video"), args.config or preset.get("config")
    if not video or not config:
        ap.error("give --preset, or both --video and --config")
    if args.out.exists() and not args.resume:
        ap.error(f"{args.out} exists: pass --resume to add to it, or choose another --out")
    rows = read_rows(args.out) if args.resume and args.out.exists() else []

    labeler = InteractiveLabeler(video, load_slots(config), args.every_sec, args.max_frames,
                                 use_gmc=not args.no_gmc, rows=rows)
    labeler.run(args.out)


if __name__ == "__main__":
    main()
