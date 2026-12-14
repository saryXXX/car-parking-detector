"""
Add, redraw or delete parking slots on a (moving-camera) video, keeping the rest of the
config (lane_zones, no_slot_zones, px_per_metre...) untouched.

Slots are stored in frame-0 coordinates and moved with the camera by the GMC, exactly like
the pipeline does. So you can scrub to the frame where a bay is best seen, click its 4
corners there, and the tool converts them back to frame-0 coordinates.

  python tools/mapping/edit_slots.py --preset r1
  python tools/mapping/edit_slots.py --video my.mp4 --config configs/my_cam.json

Controls:
  Frame slider / [,] [.]  : previous / next frame   ( [<] [>] : 10 frames )
  Left click x4           : corners of a new slot (go around the bay, ground level)
  Right click on a slot   : delete it (redraw it afterwards if its shape was wrong)
  [Z]                     : undo the last corner / last added slot / last deletion
  [S] or [Enter]          : save (a backup of the old config is written first) and quit
  [Q] / [Esc]             : quit; press twice if there are unsaved changes

Existing ids are never reused, so labels already made with tools/evaluation/label_slots_interactive.py
stay valid: a deleted slot's labels are just no longer scored.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.detection.motion_compensator import CameraMotionCompensator  # noqa: E402
from src.video.video_io import fit_pipeline  # noqa: E402
from tools.evaluation.eval_common import VIDEO_PRESETS  # noqa: E402

EXISTING, NEW, CORNER = (255, 255, 0), (255, 0, 255), (0, 140, 255)  # BGR: cyan, magenta, orange


# Converts points clicked in the current frame back to frame-0 coordinates using the inverse GMC homography.
def to_frame0(points, H):
    """Points clicked in a frame -> frame-0 coordinates (H maps frame 0 -> that frame)."""
    pts = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.linalg.inv(np.asarray(H, np.float64))).reshape(-1, 2)


# Projects a frame-0 slot polygon into the current frame with the GMC homography.
def to_frame(polygon, H):
    pts = np.asarray(polygon, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(-1, 2)


# Builds a new manual slot dict (fresh id, next Slot_M name, rounded frame-0 polygon).
def new_slot(slots, polygon0, max_dwell):
    """Next free id (never reuses a deleted one) and a name in the M (manual) series."""
    next_id = max((s["id"] for s in slots), default=0) + 1
    n_manual = sum(1 for s in slots if str(s.get("name", "")).startswith("Slot_M")) + 1
    return {"id": next_id, "name": f"Slot_M{n_manual}", "zone": "ZONE_M",
            "polygon": [[int(round(x)), int(round(y))] for x, y in polygon0], "max_dwell_minutes": max_dwell}


# Reads the whole video into JPEG buffers and computes each frame's GMC homography; returns (frames, Hs).
def load_frames(video):
    """Every frame (JPEG in memory, pipeline size) + the GMC homography frame 0 -> frame."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"error: cannot open {video}")
    gmc = CameraMotionCompensator()
    frames, Hs = [], []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = fit_pipeline(frame)
        Hs.append(gmc.update(frame).astype(np.float64).copy())
        frames.append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
        if len(frames) % 25 == 0:
            print(f"  loading frames {len(frames)}/{total or '?'}", end="\r")
    cap.release()
    print(f"  loaded {len(frames)} frames            ")
    return frames, Hs


class SlotEditor:
    # Loads the slot config (dict or flat list) and sets up the editor state: frame index, corners, undo history.
    def __init__(self, config_path, frames, Hs, max_dwell=15):
        self.config_path = Path(config_path)
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.raw = raw if isinstance(raw, dict) else {"slots": raw}
        self.flat_list = not isinstance(raw, dict)
        self.slots = self.raw["slots"]
        self.frames, self.Hs = frames, Hs
        self.max_dwell = max_dwell
        self.idx = 0
        self.corners = []
        self.history = []  # ("add", slot) / ("del", slot, position)
        self.dirty = False
        self.quit_armed = False
        self.window = "Slot editor -- 4 clicks = new slot, right click = delete, Z = undo, S = save"

    # ---------------------------------------------------------------- events
    # Left clicks collect 4 corners into a new slot; a right click deletes the topmost slot under the cursor.
    def on_mouse(self, event, x, y, flags, param):
        H = self.Hs[self.idx]
        if event == cv2.EVENT_LBUTTONDOWN:
            self.corners.append((x, y))
            if len(self.corners) == 4:
                slot = new_slot(self.slots, to_frame0(self.corners, H), self.max_dwell)
                self.slots.append(slot)
                self.history.append(("add", slot))
                print(f"[ADD] {slot['name']} (id {slot['id']})")
                self.corners = []
                self.dirty = True
        elif event == cv2.EVENT_RBUTTONDOWN and not self.corners:
            for pos in range(len(self.slots) - 1, -1, -1):  # topmost (last drawn) first
                poly = to_frame(self.slots[pos]["polygon"], H).astype(np.float32)
                if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
                    slot = self.slots.pop(pos)
                    self.history.append(("del", slot, pos))
                    print(f"[DEL] {slot['name']} (id {slot['id']})")
                    self.dirty = True
                    break

    # Jumps to the frame chosen on the slider and drops any half-clicked corners.
    def on_trackbar(self, value):
        if value != self.idx:
            self.idx = value
            self.corners = []  # corners belong to one frame

    # Undoes the last corner, or else the last slot addition/deletion.
    def undo(self):
        if self.corners:
            self.corners.pop()
        elif self.history:
            action = self.history.pop()
            if action[0] == "add":
                self.slots.remove(action[1])
                print(f"[UNDO] add {action[1]['name']}")
            else:
                self.slots.insert(action[2], action[1])
                print(f"[UNDO] delete {action[1]['name']}")
            self.dirty = bool(self.history)

    # ---------------------------------------------------------------- drawing
    # Renders the current frame with slot outlines and ids, pending corners and a status bar; returns the image.
    def draw(self):
        img = cv2.imdecode(self.frames[self.idx], cv2.IMREAD_COLOR)
        H = self.Hs[self.idx]
        added = {a[1]["id"] for a in self.history if a[0] == "add"}
        h, w = img.shape[:2]
        for s in self.slots:
            pts = to_frame(s["polygon"], H).astype(np.int32)
            if not ((pts[:, 0] >= -50) & (pts[:, 0] <= w + 50) & (pts[:, 1] >= -50) & (pts[:, 1] <= h + 50)).any():
                continue
            color = NEW if s["id"] in added else EXISTING
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
            cx, cy = (int(v) for v in pts.mean(axis=0))
            for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(img, str(s["id"]), (cx - 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, th, cv2.LINE_AA)
        for i, p in enumerate(self.corners):
            cv2.circle(img, p, 5, CORNER, -1)
            if i:
                cv2.line(img, self.corners[i - 1], p, CORNER, 2, cv2.LINE_AA)
        cv2.rectangle(img, (0, h - 30), (w, h), (20, 20, 20), -1)
        n_new = len(added & {s["id"] for s in self.slots})
        n_del = sum(1 for a in self.history if a[0] == "del")
        status = (f"frame {self.idx}/{len(self.frames) - 1}  ,/. step  </> 10 | slots {len(self.slots)} "
                  f"(+{n_new} new, -{n_del} deleted) | corners {len(self.corners)}/4 | S=save  Q=quit")
        if self.quit_armed:
            status = "UNSAVED CHANGES -- press Q again to quit without saving, S to save"
        cv2.putText(img, status, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        return img

    # ---------------------------------------------------------------- io
    # Writes a .backup.json copy of the old config, then saves the edited slots in its original layout.
    def save(self):
        backup = self.config_path.with_suffix(".backup.json")
        shutil.copyfile(self.config_path, backup)
        payload = self.slots if self.flat_list else self.raw
        self.config_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] saved {len(self.slots)} slots to {self.config_path} (previous version: {backup})")

    # Main OpenCV window loop: handles keys for frame stepping, undo, save and quit until the editor closes.
    def run(self):
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, 1280, 720)
        cv2.setMouseCallback(self.window, self.on_mouse)
        cv2.createTrackbar("frame", self.window, 0, len(self.frames) - 1, self.on_trackbar)
        while True:
            cv2.imshow(self.window, self.draw())
            key = cv2.waitKey(30) & 0xFF
            step = {ord(','): -1, ord('.'): 1, ord('<'): -10, ord('>'): 10}.get(key)
            if step:
                self.idx = int(np.clip(self.idx + step, 0, len(self.frames) - 1))
                self.corners = []  # corners belong to one frame
                cv2.setTrackbarPos("frame", self.window, self.idx)
            elif key in (ord('z'), ord('u')):
                self.undo()
            elif key in (ord('s'), 13):
                if self.dirty:
                    self.save()
                else:
                    print("[OK] no changes")
                break
            elif key in (ord('q'), 27):
                if not self.dirty or self.quit_armed:
                    print("[OK] quit" + (" -- changes discarded" if self.dirty else ""))
                    break
                self.quit_armed = True
                continue
            if key != 255:
                self.quit_armed = False
            try:
                if cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                    print("[!] window closed" + (" -- changes NOT saved" if self.dirty else ""))
                    break
            except cv2.error:
                break
        cv2.destroyAllWindows()


# CLI entry point: resolves the video/config (or preset), loads frames and opens the slot editor.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(VIDEO_PRESETS), help="Bundled video (src/video/presets.py)")
    ap.add_argument("--video", help="Video file")
    ap.add_argument("--config", help="Slot config JSON to edit in place")
    ap.add_argument("--max-dwell", type=int, default=15, help="max_dwell_minutes for new slots")
    args = ap.parse_args()
    preset = VIDEO_PRESETS.get(args.preset, {})
    video, config = args.video or preset.get("video"), args.config or preset.get("config")
    if not video or not config:
        ap.error("give --preset, or both --video and --config")

    print(f"Loading {video} (camera motion is computed once, ~1 min for a 4K clip)...")
    frames, Hs = load_frames(video)
    SlotEditor(config, frames, Hs, args.max_dwell).run()


if __name__ == "__main__":
    main()
