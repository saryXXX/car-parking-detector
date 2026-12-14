"""
Turns the dashboard's per-frame records into rows of the event log (src/events/event_log.py), and
saves the keyframes the local LLM needs to check an alert.

Per frame (`update`):
  * ENTRY            each time the tripwire counter goes up;
  * PARKED / LEFT    each time a slot turns occupied / free (car id and parking time);
  * DWELL_EXCEEDED   once per stay, when a car passes its slot's max_dwell_minutes;
  * STRADDLE, OBSTRUCTION, NEAR_MISS, COLLISION
                     one row per incident, exactly the rows of the dashboard's incident board
                     (the IncidentLog is shared with it), with the measurements of the first
                     frame and the end time once the incident is over.

Keyframes (COLLISION / NEAR_MISS): 5 frames from 1.0 s before to 0.5 s after the alert,
taken from the RAW frames -- the annotated ones carry the alert text, which would tell the
LLM the answer. Each is cropped around the two cars, with only their two boxes drawn
("A #id", "B #id"), and the 5 crops are also joined into one strip (small local models read
one image more reliably than five). The two cars' boxes over the same window are stored in
the event's details ("track"), for the geometric check of src/collision/alert_geometry.py.

`RunViewer` does the read side for replays: a recorded analysis already has its events, so
it only looks up the LLM verdicts for the board.
"""

import json
import time
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.collision.alert_geometry import assess as assess_geometry
from src.events.event_log import REVIEWED_TYPES, EventLog
from src.analytics.incident_log import LABELS as INCIDENT_LABELS
from src.analytics.incident_log import IncidentLog
from src.llm.llm_decision import decision_badge

KEY_OFFSETS = (-1.0, -0.6, -0.2, 0.2, 0.5)  # seconds around the alert's first frame
BUFFER_S = 1.2       # raw frames kept before an alert (covers the -1.0 s keyframe)
BUFFER_STEP_S = 0.08 # ...at most ~12 per second: 720p frames are 2.7 MB each
TILE_H = 288         # keyframe crop height in the strip
COLORS = ((60, 220, 60), (255, 200, 0))  # car A green, car B cyan (BGR)

# Board badge of an LLM verdict.
VERDICT_BADGE = {
    "collision": "✅ Collision confirmée",
    "near_miss": "✅ Risque confirmé",
    "false_alarm": "🟡 Fausse alerte probable",
    "uncertain": "❔ Incertain",
}
# Board badge of the geometric check (src/collision/alert_geometry.py).
GEOMETRY_BADGE = {
    "false_alarm": "📐 Passage probable",
    "keep": "⚠️ Trajectoire de contact",
}


# Returns the geometric check's verdict for an event row, from the board query or the stored details.
def _geometry_verdict(row: Dict) -> Optional[str]:
    if row.get("geo_verdict"):
        return row["geo_verdict"]
    return ((row.get("details") or {}).get("geometry") or {}).get("verdict")


# Builds the board's verification cell text from the geometric verdict and the LLM verdict.
def badge(row: Optional[Dict], llm_on: bool = True) -> str:
    """Text of the board's 'Vérification' column: the geometric check, then the LLM's verdict."""
    if row is None:
        return "—"
    geo = GEOMETRY_BADGE.get(_geometry_verdict(row))
    llm = _llm_badge(row, llm_on)
    if geo:
        return f"{geo} · IA : {llm}" if llm != "—" else geo
    return llm


# Returns the French label for the LLM's review status: verdict with cause and confidence, waiting, or failed.
def _llm_badge(row: Dict, llm_on: bool) -> str:
    status = row.get("llm_status")
    if status == "done":
        text = VERDICT_BADGE.get(row.get("llm_verdict"), "❔ Incertain")
        if row.get("llm_verdict") == "false_alarm" and row.get("llm_cause") not in (None, "none", "other"):
            text += f" · {row['llm_cause']}"
        conf = row.get("llm_confidence")
        return f"{text} ({conf:.0%})" if conf is not None else text
    if status == "pending":
        return "⏳ Vérification…"
    if status == "failed":
        return "⚠️ Non vérifié"
    return "⏳ Vérification…" if llm_on else "—"


# Picks a 4:3 crop window around the cars' boxes, enlarged and kept inside the frame.
def crop_box(boxes: Sequence[Sequence[float]], w: int, h: int, scale: float = 1.8,
             min_side: int = 240) -> Tuple[int, int, int, int]:
    """Crop (x1, y1, x2, y2) around the union of `boxes`, 4:3, at least `min_side` tall, inside the frame."""
    b = np.asarray(boxes, np.float64)
    x1, y1, x2, y2 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ch = max(min_side, (y2 - y1) * scale, (x2 - x1) * scale * 3 / 4)
    ch = min(ch, h, w * 3 / 4)
    cw = ch * 4 / 3
    left = int(round(min(max(cx - cw / 2, 0), w - cw)))
    top = int(round(min(max(cy - ch / 2, 0), h - ch)))
    return left, top, left + int(round(cw)), top + int(round(ch))


# Crops each keyframe around the two cars, draws their A/B boxes, and returns the JPEGs plus a strip.
def render_keyframes(frames: List[Tuple[float, np.ndarray, Dict[int, Tuple]]], cars: Sequence[int],
                     t_alert: float) -> Tuple[List[bytes], Optional[bytes]]:
    """JPEG crops (one per frame) and one strip joining them, the two cars boxed and labelled."""
    if not frames:
        return [], None
    h, w = frames[0][1].shape[:2]
    seen = [f[2][c] for f in frames for c in cars if c in f[2]]
    box = crop_box(seen, w, h) if seen else (0, 0, w, h)
    tiles, jpegs = [], []
    for t, frame, bboxes in (f[:3] for f in frames):
        img = frame[box[1]:box[3], box[0]:box[2]].copy()
        for k, car in enumerate(cars[:2]):
            if car in bboxes:
                x1, y1, x2, y2 = bboxes[car]
                p1 = (int(x1 - box[0]), int(y1 - box[1]))
                p2 = (int(x2 - box[0]), int(y2 - box[1]))
                cv2.rectangle(img, p1, p2, COLORS[k], 2, cv2.LINE_AA)
                cv2.putText(img, f"{'AB'[k]} #{car}", (p1[0], max(14, p1[1] - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[k], 2, cv2.LINE_AA)
        s = TILE_H / img.shape[0]
        img = cv2.resize(img, (max(1, int(round(img.shape[1] * s))), TILE_H), interpolation=cv2.INTER_AREA)
        jpegs.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        label = f"t{t - t_alert:+.1f}s"
        cv2.rectangle(img, (0, 0), (8 + 11 * len(label), 22), (0, 0, 0), -1)
        cv2.putText(img, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    gap = np.full((TILE_H, 4, 3), 255, np.uint8)
    strip = np.hstack([x for tile in tiles for x in (tile, gap)][:-1])
    return jpegs, cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


class EventRecorder:
    # Links the recorder to the event log, run, shared incident board and LLM callbacks; resets buffers.
    def __init__(self, log: EventLog, run_id: str, incidents: IncidentLog,
                 slots: Sequence[Dict] = (), review: Optional[Callable[[int], None]] = None,
                 view: str = "oblique", decide: Optional[Callable[[int], None]] = None):
        """slots: the engine's slot dicts (id, name, max_dwell_minutes). review(event_id) is
        called once an alert's keyframes are saved (the LLM worker's submit), or None.
        decide(event_id) is called once per incident, when it has ended and (for alerts) its
        geometric check is stored: the LLM dispatcher's submit_decision, or None.
        view: "oblique" or "top_down", for the geometric check's ground point."""
        self.log, self.run_id, self.incidents, self.review = log, run_id, incidents, review
        self.decide = decide
        self._closed: set = set()     # event ids of incidents that have ended
        self._decided: set = set()    # event ids already sent to decide()
        self.view = view
        self.max_dwell = {int(s["id"]): float(s.get("max_dwell_minutes") or 0) for s in slots}
        self.frames: Deque[Tuple[float, np.ndarray, Dict[int, Tuple]]] = deque()
        self.before: Dict[int, List] = {}         # event_id -> buffered frames before the alert
        self.after: Dict[int, List] = {}          # event_id -> frames since the alert
        self.pending: Dict[int, Tuple[float, List[int]]] = {}  # event_id -> (t_alert, cars)
        self.event_of: Dict[int, int] = {}        # incident number -> event_id
        self._written_end: Dict[int, float] = {}  # incident number -> t_end in the db
        self.occupied: Dict[int, Tuple[Optional[int], float]] = {}  # slot -> (car, since)
        self.dwell_flagged: set = set()
        self.entries: Optional[int] = None
        self.n_frames = 0
        self._item = None
        self._verdicts: Dict[int, Dict] = {}
        self._verdicts_at = 0.0
        self.errors = 0

    # ---------------------------------------------------------------- frames
    # Logs one frame's events, counting and printing errors instead of letting them stop the video.
    def update(self, t: float, rec: Dict, frame: Optional[np.ndarray] = None,
               tracks: Optional[List[Dict]] = None) -> None:
        """Call AFTER the shared IncidentLog was updated with the same record. Never raises:
        a logging problem must not stop the video."""
        try:
            self._update(t, rec, frame, tracks)
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            if self.errors <= 3:
                print(f"[event log] {type(e).__name__}: {e}")

    # Buffers raw frames and logs entries, slot changes, overstays and incidents; saves due keyframes.
    def _update(self, t, rec, frame, tracks):
        self.n_frames += 1
        self._item = None
        if frame is not None:
            bboxes = {int(v["id"]): tuple(map(float, v["bbox"])) for v in (tracks or [])}
            # Ground position in metres, when the engine has a ground calibration.
            grounds = {int(v["id"]): tuple(v["ground_m"]) for v in (tracks or []) if v.get("ground_m")}
            item = self._item = (t, frame, bboxes, grounds)
            for eid in self.after:
                self.after[eid].append(item)
            if not self.frames or t - self.frames[-1][0] >= BUFFER_STEP_S:
                self.frames.append(item)
            while self.frames and t - self.frames[0][0] > BUFFER_S:
                self.frames.popleft()

        # Tripwire entries (the record only has the counter).
        entries = int(rec.get("entries", 0))
        if self.entries is not None:
            for _ in range(max(0, entries - self.entries)):
                self.log.log_event(self.run_id, "ENTRY", t)
        self.entries = entries

        # Slot changes.
        now = {int(s) for s in rec.get("occupied", [])}
        dwell = rec.get("dwell", {})
        for sid in now - set(self.occupied):
            car = (dwell.get(str(sid)) or [None])[0]
            self.occupied[sid] = (car, t)
            self.log.log_event(self.run_id, "PARKED", t, track_ids=[car] if car is not None else [],
                               slot_ids=[sid], details={"present_at_start": self.n_frames == 1})
        for sid in set(self.occupied) - now:
            car, since = self.occupied.pop(sid)
            self.dwell_flagged.discard(sid)
            self.log.log_event(self.run_id, "LEFT", t, track_ids=[car] if car is not None else [],
                               slot_ids=[sid], details={"parked_seconds": round(t - since, 1)})
        for sid in now:
            car, elapsed = (dwell.get(str(sid)) or [None, 0.0])[:2]
            limit = self.max_dwell.get(sid, 0) * 60
            if limit and elapsed > limit and sid not in self.dwell_flagged:
                self.dwell_flagged.add(sid)
                self.log.log_event(self.run_id, "DWELL_EXCEEDED", t, track_ids=[car] if car is not None else [],
                                   slot_ids=[sid], details={"parked_seconds": round(elapsed, 1),
                                                            "max_dwell_minutes": self.max_dwell[sid]})

        # Incidents: one event per row of the shared incident board.
        measures = {(c["type"], *sorted((int(c["car1_id"]), int(c["car2_id"])))): c
                    for c in rec.get("collisions", [])}
        for inc in self.incidents.incidents:
            n = inc["n"]
            if n not in self.event_of:
                details = {}
                m = measures.get((inc["type"], *inc["cars"]))
                if m:
                    details = {k: m[k] for k in ("dist", "dist_m", "closing_speed", "p_collision", "ttc_s")
                               if m.get(k) is not None}
                eid = self.log.log_event(self.run_id, inc["type"], inc["start"], inc["end"], inc["cars"],
                                         inc["slots"], details, source=(m or {}).get("source", "rule"))
                self.event_of[n] = eid
                self._written_end[n] = inc["end"]
                if not inc["active"]:
                    self._closed.add(eid)
                if inc["type"] in REVIEWED_TYPES:
                    self.pending[eid] = (t, list(inc["cars"]))
                    # Snapshot now: by the time the +0.5 s frame arrives the buffer has moved on.
                    self.before[eid] = [f for f in self.frames if f[0] < t]
                    self.after[eid] = [self._item] if self._item is not None else []
            elif not inc["active"] and self._written_end.get(n) != inc["end"]:
                self._written_end[n] = inc["end"]
                self.log.update_event(self.event_of[n], t_end=inc["end"], slot_ids=inc["slots"])
                self._closed.add(self.event_of[n])

        for eid, (t_alert, _) in list(self.pending.items()):
            if t >= t_alert + KEY_OFFSETS[-1]:
                self._save_keyframes(eid)
        self._submit_decisions(self._closed)

    # Sends each ended incident with no keyframes still pending to the LLM dispatcher, once.
    def _submit_decisions(self, event_ids) -> None:
        """Ended incidents whose facts are complete (keyframes / geometry saved) -> decide()."""
        if self.decide is None:
            return
        for eid in sorted(set(event_ids) - self._decided):
            if eid not in self.pending:
                self._decided.add(eid)
                self.decide(eid)

    # Picks the frames nearest the keyframe offsets, saves them and the cars' track, then queues LLM review.
    def _save_keyframes(self, eid: int) -> None:
        t_alert, cars = self.pending.pop(eid)
        after = self.after.pop(eid, [])
        before = self.before.pop(eid, [])
        pool = before + after
        if pool:
            picked, used = [], set()
            for off in KEY_OFFSETS:
                i = min(range(len(pool)), key=lambda k: abs(pool[k][0] - (t_alert + off)))
                if i not in used:
                    used.add(i)
                    picked.append(pool[i])
            picked.sort(key=lambda f: f[0])
            jpegs, strip = render_keyframes(picked, cars, t_alert)
            self.log.save_keyframes(eid, jpegs, strip)
        if pool:
            self._save_track(eid, pool, cars, t_alert)
        if self.review is not None and pool:
            self.review(eid)

    # Stores both cars' boxes (and ground positions) around the alert plus the geometric verdict.
    def _save_track(self, eid: int, pool: List, cars: Sequence[int], t_alert: float) -> None:
        """Both cars' boxes around the alert: {"A": [[t_rel, x1, y1, x2, y2], ...], "B": ...},
        plus "GA" / "GB": [[t_rel, x_m, y_m], ...] on the ground when the camera is calibrated."""
        track = {}
        pool = sorted(pool, key=lambda f: f[0])
        for key, car in zip("AB", cars[:2]):
            track[key] = [[round(f[0] - t_alert, 3), *(round(v, 1) for v in f[2][car])]
                          for f in pool if car in f[2]]
            ground = [[round(f[0] - t_alert, 3), round(f[3][car][0], 3), round(f[3][car][1], 3)]
                      for f in pool if len(f) > 3 and car in f[3]]
            if ground:
                track["G" + key] = ground
        ev = self.log.event(eid)
        details = {**((ev or {}).get("details") or {}), "track": track,
                   "geometry": assess_geometry(track, self.view)}
        self.log.update_event(eid, details_json=json.dumps(details))

    # Wraps up the run: saves pending keyframes, writes end times, sends decisions, marks the run ended.
    def finish(self, complete: bool = True) -> None:
        """End of the run: save the keyframes still waiting, close open incidents."""
        try:
            for eid in list(self.pending):
                self._save_keyframes(eid)
            for inc in self.incidents.incidents:
                eid = self.event_of.get(inc["n"])
                if eid is not None and self._written_end.get(inc["n"]) != inc["end"]:
                    self.log.update_event(eid, t_end=inc["end"], slot_ids=inc["slots"])
            self._submit_decisions(self.event_of.values())  # incidents still open at the end too
            self.log.end_run(self.run_id, self.n_frames, complete)
        except Exception as e:  # noqa: BLE001
            print(f"[event log] could not finish run: {e}")

    # ----------------------------------------------------------- board side
    # Returns the verification badge of a collision / near-miss incident on the board ("—" otherwise).
    def badge(self, inc: Dict, llm_on: bool = True) -> str:
        eid = self.event_of.get(inc["n"])
        if eid is None or inc["type"] not in REVIEWED_TYPES:
            return "—"
        return badge(self._verdicts.get(eid), llm_on)

    # Returns the board label of the LLM's decision (priority/action) for an incident.
    def decision_badge(self, inc: Dict) -> str:
        eid = self.event_of.get(inc["n"])
        return decision_badge(self._verdicts.get(eid)) if eid is not None else "—"

    # Re-reads verdicts and decisions from the db at most once per interval; True if anything changed.
    def refresh_verdicts(self, min_interval: float = 1.0) -> bool:
        """Reload the LLM fields of the logged incidents; True if any badge changed."""
        now = time.perf_counter()
        if now - self._verdicts_at < min_interval:
            return False
        self._verdicts_at = now
        ids = [eid for n, eid in self.event_of.items()]
        try:
            fresh = self.log.verdicts(ids)
        except Exception:  # noqa: BLE001
            return False
        changed = fresh != self._verdicts
        self._verdicts = fresh
        return changed


class RunViewer:
    """Board badges for a replay: the events were logged when the clip was analysed."""

    # Loads a recorded run's incident events and their stored verdicts for replay.
    def __init__(self, log: EventLog, run_id: str):
        self.log, self.run_id = log, run_id
        self.events = log.events(run_id, INCIDENT_LABELS)
        self._verdicts: Dict[int, Dict] = {e["event_id"]: e for e in self.events}
        self._verdicts_at = 0.0

    # Finds the logged event with the same type and cars starting closest (within 0.6 s) to an incident.
    def _match(self, inc: Dict) -> Optional[int]:
        best, best_dt = None, 0.6
        for e in self.events:
            if e["type"] == inc["type"] and sorted(e["track_ids"]) == inc["cars"]:
                dt = abs(e["t_start"] - inc["start"])
                if dt <= best_dt:
                    best, best_dt = e["event_id"], dt
        return best

    # Returns a replayed collision / near-miss incident's verification badge via its matching event.
    def badge(self, inc: Dict, llm_on: bool = True) -> str:
        if inc["type"] not in REVIEWED_TYPES:
            return "—"
        eid = self._match(inc)
        return badge(self._verdicts.get(eid), llm_on) if eid is not None else "—"

    # Returns the LLM decision label of a replayed incident via its matching event.
    def decision_badge(self, inc: Dict) -> str:
        eid = self._match(inc)
        return decision_badge(self._verdicts.get(eid)) if eid is not None else "—"

    # Does nothing: a replay's events were already logged when the clip was analysed.
    def update(self, *args, **kwargs) -> None:
        pass

    # Does nothing: a replayed run is already finished.
    def finish(self, complete: bool = True) -> None:
        pass

    # Merges fresh LLM review/decision fields into the replay's events; True if a badge would change.
    def refresh_verdicts(self, min_interval: float = 1.0) -> bool:
        now = time.perf_counter()
        if now - self._verdicts_at < min_interval:
            return False
        self._verdicts_at = now
        fresh = self.log.verdicts(self._verdicts)
        changed = any(fresh.get(k, {}).get(f) != v.get(f) for k, v in self._verdicts.items()
                      for f in ("llm_status", "decision_status", "decision_priority", "decision_action"))
        for k, v in fresh.items():
            self._verdicts[k] = {**self._verdicts[k], **v}
        return changed
