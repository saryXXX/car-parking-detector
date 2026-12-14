"""
Event log: what happened in each analysed video, kept in SQLite (data/events.db) so it
outlives the dashboard session (add-on D of docs/planning/add-ons-plan.md). The local LLM layer
(src/llm/llm_reviewer.py) reads it to check alerts, write incident reports and answer
questions about the history.

Tables:
    runs    one per analysis (video, simulation, live stream)
    events  one per incident or slot change, with the LLM's verdict / report / decision once written

Keyframes of collision / near-miss events are JPEGs in data/events/<event_id>/ (next to the db).

Every method opens its own short connection, so the dashboard loop and the background
LLM worker can use the same EventLog from different threads.
"""

import json
import os
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Dict, Iterable, List, Optional

# PARKING_EVENTS_DB lets the dashboard browse another log, e.g. data/events_eval.db.
DB_PATH = Path(os.environ.get("PARKING_EVENTS_DB", "data/events.db"))

EVENT_TYPES = ("ENTRY", "PARKED", "LEFT", "DWELL_EXCEEDED",
               "STRADDLE", "OBSTRUCTION", "NEAR_MISS", "COLLISION")
# Alerts the LLM checks (G1): the ones with keyframes.
REVIEWED_TYPES = ("COLLISION", "NEAR_MISS")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  run_key TEXT,                 -- replay-cache key of a video analysis (NULL for live / simulations)
  source TEXT,                  -- video file name, simulation name or stream URL
  kind TEXT,                    -- 'video' | 'simulation' | 'live'
  config TEXT, model TEXT,
  started_at TEXT,              -- wall clock, ISO 8601
  fps REAL,
  n_frames INTEGER,
  complete INTEGER DEFAULT 0    -- 1 once the whole video was analysed
);
CREATE TABLE IF NOT EXISTS events (
  event_id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT REFERENCES runs(run_id),
  type TEXT CHECK(type IN ('ENTRY','PARKED','LEFT','DWELL_EXCEEDED',
                           'STRADDLE','OBSTRUCTION','NEAR_MISS','COLLISION')),
  t_start REAL, t_end REAL,     -- seconds from the start of the run (video time)
  track_ids TEXT,               -- JSON list of car ids
  slot_ids TEXT,                -- JSON list of slot ids
  details_json TEXT,            -- measurements known at detection time
  source TEXT,                  -- 'rule' | 'ml'
  keyframes INTEGER DEFAULT 0,  -- number of JPEGs saved in data/events/<event_id>/
  llm_status TEXT,              -- NULL | 'pending' | 'done' | 'failed'
  llm_verdict TEXT, llm_confidence REAL, llm_cause TEXT, llm_explanation TEXT,
  llm_model TEXT, llm_seconds REAL,
  llm_report TEXT,
  decision_status TEXT,         -- NULL | 'pending' | 'done' | 'failed' (G4: the LLM's decision)
  decision_rule TEXT,           -- rule of prompts/parking_policy.md it applied (R1.., AUTRE)
  decision_priority TEXT,       -- P1 (urgence) .. P4 (basse)
  decision_action TEXT,         -- intervention_immediate | envoyer_agent | avertissement | surveiller | classer_sans_suite
  decision_recidive INTEGER,    -- 1 if the repeat-offence rule raised it
  decision_reason TEXT,         -- justification, in French
  decision_by TEXT,             -- 'ia' | 'operateur' (an operator overrode it)
  decision_guard TEXT,          -- guardrail the application applied on top, if any
  decision_model TEXT, decision_seconds REAL
);
CREATE INDEX IF NOT EXISTS events_run ON events(run_id, type);
"""
DECISION_COLUMNS = (("decision_status", "TEXT"), ("decision_rule", "TEXT"), ("decision_priority", "TEXT"),
                    ("decision_action", "TEXT"), ("decision_recidive", "INTEGER"), ("decision_reason", "TEXT"),
                    ("decision_by", "TEXT"), ("decision_guard", "TEXT"), ("decision_model", "TEXT"),
                    ("decision_seconds", "REAL"))


# Serialises a value to JSON for a text column, keeping accented French characters readable.
def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False)


class EventLog:
    # Opens or creates the SQLite event database and adds decision columns missing from older files.
    def __init__(self, db_path=DB_PATH, keyframe_dir=None):
        """keyframe_dir defaults to the db path without its suffix (data/events.db ->
        data/events/), so two databases never share event-id folders."""
        self.db_path = Path(db_path)
        self.keyframe_dir = Path(keyframe_dir) if keyframe_dir else self.db_path.with_suffix("")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con, con:
            con.execute("PRAGMA journal_mode=WAL")  # readers never block the writer
            con.executescript(SCHEMA)
            have = {r["name"] for r in con.execute("PRAGMA table_info(events)")}
            for col, kind in DECISION_COLUMNS:  # databases made before the decision columns
                if col not in have:
                    con.execute(f"ALTER TABLE events ADD COLUMN {col} {kind}")

    # Opens a new read-write connection whose rows can be read by column name.
    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=10)
        con.row_factory = sqlite3.Row
        return con

    # Opens a read-only connection so SQL written by the LLM cannot modify the log.
    def connect_readonly(self) -> sqlite3.Connection:
        """Read-only connection (used for the LLM's SQL: it cannot change anything)."""
        con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True, timeout=10)
        con.row_factory = sqlite3.Row
        return con

    # ------------------------------------------------------------------ runs
    # Records a new analysis run (replacing any earlier run with the same video key) and returns its id.
    def start_run(self, source: str, kind: str, config: str = "", model: str = "",
                  fps: Optional[float] = None, run_key: Optional[str] = None) -> str:
        """New run. A video analysed again with the same key replaces its earlier, unfinished
        or finished run, so one analysis never appears twice in the history."""
        run_id = uuid.uuid4().hex[:12]
        with closing(self._connect()) as con, con:
            if run_key:
                old = [r["run_id"] for r in con.execute("SELECT run_id FROM runs WHERE run_key = ?", (run_key,))]
                for rid in old:
                    self._delete_run(con, rid)
            con.execute(
                "INSERT INTO runs (run_id, run_key, source, kind, config, model, started_at, fps, n_frames) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (run_id, run_key, source, kind, config, model,
                 time.strftime("%Y-%m-%dT%H:%M:%S"), fps))
        return run_id

    # Deletes a run, its events and their keyframe folders, inside the caller's transaction.
    def _delete_run(self, con: sqlite3.Connection, run_id: str) -> None:
        for (eid,) in con.execute("SELECT event_id FROM events WHERE run_id = ?", (run_id,)).fetchall():
            folder = self.keyframe_dir / str(eid)
            if folder.exists():
                for f in folder.iterdir():
                    f.unlink(missing_ok=True)
                folder.rmdir()
        con.execute("DELETE FROM events WHERE run_id = ?", (run_id,))
        con.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))

    # Stores the run's final frame count and whether the whole video was analysed.
    def end_run(self, run_id: str, n_frames: int, complete: bool = True) -> None:
        with closing(self._connect()) as con, con:
            con.execute("UPDATE runs SET n_frames = ?, complete = ? WHERE run_id = ?",
                        (int(n_frames), int(complete), run_id))

    # Returns the latest completed run for a replay-cache key, or None.
    def run_for_key(self, run_key: str) -> Optional[Dict]:
        """The finished run recorded for a replay-cache key, if any."""
        with closing(self._connect()) as con:
            row = con.execute("SELECT * FROM runs WHERE run_key = ? AND complete = 1 "
                              "ORDER BY started_at DESC LIMIT 1", (run_key,)).fetchone()
        return dict(row) if row else None

    # Lists the most recent runs, newest first, each with its number of incidents.
    def runs(self, limit: int = 50) -> List[Dict]:
        with closing(self._connect()) as con:
            rows = con.execute(
                "SELECT r.*, (SELECT COUNT(*) FROM events e WHERE e.run_id = r.run_id "
                "AND e.type IN ('COLLISION','NEAR_MISS','STRADDLE','OBSTRUCTION')) AS n_incidents "
                "FROM runs r ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # ---------------------------------------------------------------- events
    # Inserts one event (incident or slot change) for a run and returns its new event id.
    def log_event(self, run_id: str, type: str, t_start: float, t_end: Optional[float] = None,
                  track_ids: Iterable[int] = (), slot_ids: Iterable[int] = (),
                  details: Optional[Dict] = None, source: str = "rule") -> int:
        if type not in EVENT_TYPES:
            raise ValueError(f"unknown event type {type!r}")
        with closing(self._connect()) as con, con:
            cur = con.execute(
                "INSERT INTO events (run_id, type, t_start, t_end, track_ids, slot_ids, details_json, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, type, float(t_start), float(t_start if t_end is None else t_end),
                 _dumps([int(i) for i in track_ids]), _dumps([int(i) for i in slot_ids]),
                 _dumps(details or {}), source))
            return int(cur.lastrowid)

    # Updates whitelisted columns of one event, e.g. its end time or the LLM's results.
    def update_event(self, event_id: int, **fields) -> None:
        """Set columns of one event (t_end, slot_ids, keyframes, llm_* ...)."""
        if not fields:
            return
        cols = []
        for k, v in fields.items():
            if k not in ("t_end", "slot_ids", "details_json", "keyframes", "llm_status", "llm_verdict",
                         "llm_confidence", "llm_cause", "llm_explanation", "llm_model", "llm_seconds",
                         "llm_report", *(c for c, _ in DECISION_COLUMNS)):
                raise ValueError(f"cannot update column {k!r}")
            cols.append(k)
            if k == "slot_ids":
                fields[k] = _dumps([int(i) for i in v])
        with closing(self._connect()) as con, con:
            con.execute(f"UPDATE events SET {', '.join(c + ' = ?' for c in cols)} WHERE event_id = ?",
                        [fields[c] for c in cols] + [int(event_id)])

    # Saves the LLM's review of an alert (verdict, confidence, cause, explanation) and marks it done.
    def set_verdict(self, event_id: int, verdict: Dict, model: str, seconds: float) -> None:
        self.update_event(event_id, llm_status="done", llm_verdict=verdict["verdict"],
                          llm_confidence=float(verdict["confidence"]), llm_cause=verdict.get("false_alarm_cause"),
                          llm_explanation=verdict.get("explication"), llm_model=model, llm_seconds=round(seconds, 2))

    # Returns one event with its JSON fields decoded, or None if it does not exist.
    def event(self, event_id: int) -> Optional[Dict]:
        with closing(self._connect()) as con:
            row = con.execute("SELECT * FROM events WHERE event_id = ?", (int(event_id),)).fetchone()
        return self._decode(row) if row else None

    # Returns events in time order, optionally filtered by run and by event type.
    def events(self, run_id: Optional[str] = None, types: Optional[Iterable[str]] = None) -> List[Dict]:
        q, args = "SELECT * FROM events WHERE 1=1", []
        if run_id is not None:
            q += " AND run_id = ?"
            args.append(run_id)
        if types:
            types = list(types)
            q += f" AND type IN ({', '.join('?' * len(types))})"
            args += types
        with closing(self._connect()) as con:
            rows = con.execute(q + " ORDER BY t_start, event_id", args).fetchall()
        return [self._decode(r) for r in rows]

    # Fetches just the LLM, decision and geometry verdict fields for the given events, keyed by id.
    def verdicts(self, event_ids: Iterable[int]) -> Dict[int, Dict]:
        """{event_id: {llm_*, decision_*, geo_verdict}} -- cheap, for the board."""
        ids = [int(i) for i in event_ids]
        if not ids:
            return {}
        with closing(self._connect()) as con:
            rows = con.execute(
                f"SELECT event_id, llm_status, llm_verdict, llm_cause, llm_confidence, "
                f"decision_status, decision_priority, decision_action, decision_by, "
                f"json_extract(details_json, '$.geometry.verdict') AS geo_verdict FROM events "
                f"WHERE event_id IN ({', '.join('?' * len(ids))})", ids).fetchall()
        return {r["event_id"]: dict(r) for r in rows}

    # Turns a database row into a dict, parsing the JSON car ids, slot ids and details.
    @staticmethod
    def _decode(row: sqlite3.Row) -> Dict:
        d = dict(row)
        for k in ("track_ids", "slot_ids"):
            d[k] = json.loads(d[k] or "[]")
        d["details"] = json.loads(d.pop("details_json") or "{}")
        return d

    # ------------------------------------------------------------- keyframes
    # Returns the saved keyframe JPEG paths of an event, in order (empty if none).
    def keyframe_paths(self, event_id: int) -> List[Path]:
        folder = self.keyframe_dir / str(int(event_id))
        return sorted(folder.glob("key_*.jpg")) if folder.exists() else []

    # Returns where an event's combined keyframe strip image is stored.
    def strip_path(self, event_id: int) -> Path:
        return self.keyframe_dir / str(int(event_id)) / "strip.jpg"

    # Writes an event's keyframe JPEGs (and optional strip) to its folder and records how many.
    def save_keyframes(self, event_id: int, jpegs: List[bytes], strip: Optional[bytes] = None) -> None:
        folder = self.keyframe_dir / str(int(event_id))
        folder.mkdir(parents=True, exist_ok=True)
        for i, data in enumerate(jpegs):
            (folder / f"key_{i}.jpg").write_bytes(data)
        if strip is not None:
            (folder / "strip.jpg").write_bytes(strip)
        self.update_event(event_id, keyframes=len(jpegs))
