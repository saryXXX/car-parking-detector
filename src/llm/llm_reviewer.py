"""
Local LLM layer (add-on G of docs/planning/add-ons-plan.md): a free, open-weight model served by Ollama on
this machine. Nothing leaves the laptop; no account, key or paid API.

  G1  review_event(event_id)  second opinion on a COLLISION / NEAR_MISS alert, from its
                              keyframe strip + the tracker's measurements; stored in the
                              event log. It only TAGS alerts, it never hides one.
  G2  write_report(event_id)  short French incident report for the lot operator.
  G3  ask_history(question)   question in French or English about the event log: the model
                              writes one SELECT, we check it and run it read-only, then the
                              model answers from the rows.
  G4  src/llm/llm_decision.py     the dispatcher: DECIDES priority and action for every incident
                              by applying the lot's rulebook (prompts/parking_policy.md).

The model never runs per frame: alerts are queued to ONE background worker
(ReviewWorker), because the GPU is shared with YOLO.

Settings (environment): PARKING_LLM_MODEL (default qwen3.5:4b), OLLAMA_HOST
(default http://localhost:11434).
"""

import json
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

from src.events.event_log import REVIEWED_TYPES, EventLog
from src.analytics.incident_log import LABELS as INCIDENT_LABELS
from src.analytics.incident_log import fmt_clock

MODEL = os.environ.get("PARKING_LLM_MODEL", "qwen3.5:4b")
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
KEEP_ALIVE = "10m"      # stay loaded between alerts of one run; unload() frees the GPU after
SQL_ROW_LIMIT = 200
SQL_TIMEOUT_S = 2.0
ANSWER_ROWS = 20
ANSWER_CHARS = 6000  # JSON of those rows, at most
NUM_CTX = 8192  # Ollama's default context is too small for schema + examples + rows
INSTALL_HINT = "lancez Ollama puis `ollama pull qwen3.5:4b`"


class AlertVerdict(BaseModel):
    verdict: Literal["collision", "near_miss", "false_alarm", "uncertain"]
    confidence: float = Field(ge=0, le=1)
    false_alarm_cause: Literal["none", "perspective", "parked_vehicle", "id_switch",
                               "occlusion", "shadow_reflection", "other"]
    explication: str


class SqlQuery(BaseModel):
    sql: str


# Reads a system-prompt text file from the project's prompts/ folder.
def _prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


_client = None
_client_lock = threading.Lock()


# Returns the shared Ollama client, creating it lazily (thread-safe) on first use.
def client():
    global _client
    with _client_lock:
        if _client is None:
            from ollama import Client  # imported here: the rest of the app works without it
            _client = Client(host=HOST, timeout=180)
        return _client


# ------------------------------------------------------------- availability
_status: Tuple[float, bool, str] = (0.0, False, "")


# Checks (with caching) that Ollama is reachable and the model is pulled; returns (ok, French message).
def status(max_age: float = 60.0) -> Tuple[bool, str]:
    """(available, message). Cached for `max_age` s: the dashboard asks on every rerun."""
    global _status
    checked, ok, msg = _status
    if time.time() - checked < max_age:
        return ok, msg
    try:
        names = {m.model for m in client().list().models}
        if MODEL in names or f"{MODEL}:latest" in names:
            ok, msg = True, f"Assistant IA local prêt · {MODEL} (Ollama)"
        else:
            ok, msg = False, f"Modèle {MODEL} absent : `ollama pull {MODEL}`"
    except ImportError:
        ok, msg = False, "Paquet Python manquant : `pip install ollama`"
    except Exception:  # noqa: BLE001 -- server not running, refused connection, timeout...
        ok, msg = False, f"Assistant IA local indisponible : {INSTALL_HINT}"
    _status = (time.time(), ok, msg)
    return ok, msg


# True when the local LLM is ready to use (shortcut for status()[0]).
def is_available() -> bool:
    return status()[0]


# ------------------------------------------------------------------- G1
# Builds the JSON description of an event (cars, slots, timing, geometric check, measurements) for the LLM.
def alert_payload(ev: Dict) -> Dict:
    """What the reviewer and the report writer are told about one event (no images)."""
    cars = ev["track_ids"]
    payload = {
        "event_id": ev["event_id"],
        "type_detecte": ev["type"],
        "vehicules": {"A": cars[0], "B": cars[1]} if len(cars) == 2 else cars,
        "places": ev["slot_ids"],
        "debut_video": fmt_clock(ev["t_start"]),
        "duree_s": round(max(0.0, (ev["t_end"] or ev["t_start"]) - ev["t_start"]), 1),
        "source": ev.get("source") or "rule",
    }
    m = ev.get("details") or {}
    geo = m.get("geometry") or {}
    if geo.get("verdict") in ("false_alarm", "keep"):
        payload["verification_geometrique"] = {
            "resultat": "passage probable, pas de trajectoire de contact" if geo["verdict"] == "false_alarm"
            else "trajectoire de contact possible", "detail": geo.get("reason")}
    if m:
        payload["mesures"] = {
            **({"distance_px": round(m["dist"], 1)} if "dist" in m else {}),
            **({"distance_sol_m": round(m["dist_m"], 2)} if "dist_m" in m else {}),
            **({"vitesse_rapprochement_px_s": round(m["closing_speed"], 1)} if m.get("closing_speed") else {}),
            **({"p_collision": round(m["p_collision"], 2)} if "p_collision" in m else {}),
            **({"ttc_s": round(m["ttc_s"], 2)} if "ttc_s" in m else {}),
            **({k: v for k, v in m.items() if k in ("parked_seconds", "max_dwell_minutes")}),
        }
    return payload


# Asks the vision model to confirm or flag a collision/near-miss alert from its keyframes; stores the verdict.
def review_event(log: EventLog, event_id: int, tile: bool = True) -> Optional[Dict]:
    """G1. Stores and returns the verdict dict, or None (failure recorded in llm_status)."""
    ev = log.event(event_id)
    if ev is None or ev["type"] not in REVIEWED_TYPES:
        return None
    strip = log.strip_path(event_id)
    images = [strip] if tile and strip.exists() else log.keyframe_paths(event_id)
    if not images:
        log.update_event(event_id, llm_status="failed", llm_explanation="aucune image de l'événement")
        return None
    t0 = time.perf_counter()
    try:
        resp = client().chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": _prompt("alert_review_system.txt")},
                {"role": "user", "images": [str(p) for p in images],
                 "content": "Événement à vérifier :\n" + json.dumps(alert_payload(ev), ensure_ascii=False)},
            ],
            format=AlertVerdict.model_json_schema(), think=False,
            options={"temperature": 0}, keep_alive=KEEP_ALIVE,
        )
        verdict = AlertVerdict.model_validate_json(resp.message.content).model_dump()
    except ValidationError as e:
        log.update_event(event_id, llm_status="failed", llm_explanation=f"réponse invalide : {e.errors()[0]['msg']}")
        return None
    except Exception as e:  # noqa: BLE001 -- ollama.ResponseError, connection refused, timeout
        log.update_event(event_id, llm_status="failed", llm_explanation=f"{type(e).__name__}: {e}"[:300])
        return None
    if verdict["verdict"] != "false_alarm":
        verdict["false_alarm_cause"] = "none"
    log.set_verdict(event_id, verdict, MODEL, time.perf_counter() - t0)
    return verdict


# ------------------------------------------------------------------- G2
# Has the model write a short French Markdown incident report for an event, saves it and returns it.
def write_report(log: EventLog, event_id: int) -> str:
    """G2. French incident report (Markdown), stored in events.llm_report."""
    ev = log.event(event_id)
    if ev is None:
        raise ValueError(f"no event {event_id}")
    payload = alert_payload(ev)
    payload["type_en_clair"] = INCIDENT_LABELS.get(ev["type"], ev["type"])
    if ev.get("llm_status") == "done":
        payload["verification_visuelle"] = {"verdict": ev["llm_verdict"], "confiance": ev["llm_confidence"],
                                            "cause": ev["llm_cause"], "explication": ev["llm_explanation"]}
    resp = client().chat(
        model=MODEL, think=False, options={"temperature": 0.2}, keep_alive=KEEP_ALIVE,
        messages=[{"role": "system", "content": _prompt("incident_report_system.txt")},
                  {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=1)}],
    )
    report = resp.message.content.strip()
    log.update_event(event_id, llm_report=report)
    return report


# ------------------------------------------------------------------- G3
_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|create|alter|attach|detach|pragma|replace|"
                        r"vacuum|reindex|analyze|load_extension)\b|sqlite_", re.I)
_TABLE_FUNCS = {"json_each", "json_tree"}


# Rejects model SQL unless it is a single SELECT on the allowed tables; returns the cleaned query.
def validate_sql(sql: str, tables=("runs", "events")) -> str:
    """The model's SQL, accepted only as ONE read query on the known tables. Raises ValueError.
    (It also runs on a read-only connection: this check is the first of two locks.)"""
    s = sql.strip().rstrip(";").strip()
    if not s:
        raise ValueError("requête vide")
    if ";" in s:
        raise ValueError("une seule requête est autorisée")
    if not re.match(r"(?is)^select\b", s):
        raise ValueError("seules les requêtes SELECT sont autorisées")
    if _FORBIDDEN.search(s):
        raise ValueError("mot-clé interdit dans la requête")
    used = {t.lower() for t in re.findall(r"(?i)\b(?:from|join)\s+([A-Za-z_]\w*)", s)}
    unknown = used - set(tables) - _TABLE_FUNCS
    if unknown:
        raise ValueError(f"table inconnue : {', '.join(sorted(unknown))}")
    return s


# Runs a query on a read-only DB connection with a time limit; returns (column names, up to `limit` rows).
def run_readonly(log: EventLog, sql: str, limit: int = SQL_ROW_LIMIT,
                 timeout_s: float = SQL_TIMEOUT_S) -> Tuple[List[str], List[tuple]]:
    con = log.connect_readonly()
    deadline = time.perf_counter() + timeout_s
    con.set_progress_handler(lambda: int(time.perf_counter() > deadline), 10_000)
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description or []]
        rows = [tuple(r) for r in cur.fetchmany(limit)]
    finally:
        con.close()
    return cols, rows


# Answers a question about the event log: model writes SQL (one retry), we run it, model summarises rows.
def ask_history(log: EventLog, question: str) -> Dict:
    """G3. {"answer", "sql", "columns", "rows", "error"} -- the model writes the SQL, our code
    checks and runs it read-only, the model answers in French from the rows."""
    system = _prompt("history_qa_system.txt")
    ask = ("Write ONE SQLite SELECT statement that answers the question below, as JSON "
           '{"sql": "..."}. Use only the tables above. Add LIMIT 200 unless the query aggregates.\n'
           f"Question: {question}")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": ask}]
    sql, cols, rows, error = "", [], [], None
    for attempt in range(2):  # one retry with the error message
        resp = client().chat(model=MODEL, messages=messages, format=SqlQuery.model_json_schema(),
                             think=False, options={"temperature": 0, "num_ctx": NUM_CTX}, keep_alive=KEEP_ALIVE)
        try:
            sql = validate_sql(SqlQuery.model_validate_json(resp.message.content).sql)
            cols, rows = run_readonly(log, sql)
            error = None
            break
        except (ValueError, ValidationError, sqlite3.Error) as e:
            error = str(e)
            messages += [{"role": "assistant", "content": resp.message.content},
                         {"role": "user", "content": f"That query failed: {error}. Write a corrected one."}]
    if error:
        return {"answer": f"Je n'ai pas pu interroger l'historique ({error}).", "sql": sql,
                "columns": cols, "rows": rows, "error": error}
    # Rows go back to a small model: few of them, long texts cut, or the prompt overflows its context.
    shown = [{c: (v[:150] + "…" if isinstance(v, str) and len(v) > 150 else v) for c, v in zip(cols, r)}
             for r in rows[:ANSWER_ROWS]]
    rows_json = json.dumps(shown, ensure_ascii=False, default=str)
    while len(rows_json) > ANSWER_CHARS and len(shown) > 1:
        shown = shown[:len(shown) // 2]
        rows_json = json.dumps(shown, ensure_ascii=False, default=str)
    note = f", only the first {len(shown)} shown here" if len(shown) < len(rows) else ""
    try:
        answer = client().chat(
            model=MODEL, think=False, options={"temperature": 0, "num_ctx": NUM_CTX}, keep_alive=KEEP_ALIVE,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content":
                          f"Question: {question}\nSQL used:\n{sql}\nRows ({len(rows)} returned{note}):\n"
                          f"{rows_json}\n\n"
                          "Answer in French in one to three sentences, using only these rows. "
                          "If the rows cannot answer the question, say so. Do not repeat the SQL."}],
        ).message.content.strip()
    except Exception as e:  # noqa: BLE001 -- the rows are still worth showing
        answer = f"{len(rows)} ligne(s) trouvée(s), voir le tableau (pas de résumé : {type(e).__name__})."
    return {"answer": answer, "sql": sql, "columns": cols, "rows": rows, "error": None}


# ------------------------------------------------------------ background
class ReviewWorker:
    """One background thread: alerts are reviewed one at a time, off the video loop."""

    # Keeps the event log and starts a single-thread pool so LLM jobs run one at a time.
    def __init__(self, log: EventLog):
        self.log = log
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="llm-review")

    # Marks the event's review as pending and queues it on the background thread.
    def submit(self, event_id: int) -> None:
        self.log.update_event(event_id, llm_status="pending")
        self._pool.submit(self._run, event_id)

    # Worker job: reviews one event, logging any error instead of killing the thread.
    def _run(self, event_id: int) -> None:
        try:
            review_event(self.log, event_id)
        except Exception as e:  # noqa: BLE001 -- never kill the worker thread
            print(f"[llm] review of event {event_id} failed: {e}")

    # Marks the incident's decision as pending and queues the dispatcher on the same background thread.
    def submit_decision(self, event_id: int) -> None:
        """G4: queue the dispatcher's decision on one incident (same thread: one GPU job at a time)."""
        self.log.update_event(event_id, decision_status="pending")
        self._pool.submit(self._run_decision, event_id)

    # Worker job: runs the dispatcher on one incident, logging any error instead of killing the thread.
    def _run_decision(self, event_id: int) -> None:
        from src.llm.llm_decision import decide_event  # imports this module: imported here
        try:
            decide_event(self.log, event_id)
        except Exception as e:  # noqa: BLE001
            print(f"[llm] decision on event {event_id} failed: {e}")

    # Queues, after pending jobs, a request that makes Ollama unload the model and free GPU memory.
    def unload(self) -> None:
        """After the queued reviews, free the GPU memory the model holds."""
        # Sends an empty generate with keep_alive=0 so Ollama drops the model; errors are ignored.
        def _unload():
            try:
                client().generate(model=MODEL, prompt="", keep_alive=0)
            except Exception:  # noqa: BLE001
                pass
        self._pool.submit(_unload)


_worker: Optional[ReviewWorker] = None
_worker_lock = threading.Lock()


# Returns the process-wide ReviewWorker, recreating it if the event log database changed.
def get_worker(log: EventLog) -> ReviewWorker:
    """Process-wide worker (Streamlit reruns the script on every click)."""
    global _worker
    with _worker_lock:
        if _worker is None or _worker.log.db_path != log.db_path:
            _worker = ReviewWorker(log)
        return _worker
