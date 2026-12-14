"""
Incident log: turns the per-frame alert lists (collisions, bad parking, lane obstructions)
into one row per incident, with the cars involved and when it started / ended.

An alert that blinks off for a moment (missed detection, rule threshold) is the same
incident when it comes back within `gap_s`; after that it is a new one.
"""

from typing import Dict, List, Optional, Tuple

LABELS = {
    "COLLISION": "💥 Collision",
    "NEAR_MISS": "⚡ Risque d'accrochage",
    "STRADDLE": "⛔ Mauvais stationnement",
    "OBSTRUCTION": "🚧 Voie bloquée",
}


# Formats a video timestamp in seconds as a short clock string for the incident table.
def fmt_clock(t: float) -> str:
    """Video time as mm:ss.s (hh:mm:ss past one hour)."""
    t = max(0.0, t)
    m, s = divmod(t, 60.0)
    if m >= 60:
        h, m = divmod(int(m), 60)
        return f"{h:d}:{m:02d}:{int(s):02d}"
    return f"{int(m):02d}:{s:04.1f}"


class IncidentLog:
    # Starts an empty incident list; alerts reappearing within gap_s seconds merge into one incident.
    def __init__(self, gap_s: float = 1.0):
        self.gap_s = gap_s
        self.incidents: List[Dict] = []
        self._open: Dict[Tuple, Dict] = {}  # key -> incident still (or recently) active
        self.version = 0                     # bumps whenever the table would change

    # Collects this frame's collision, bad-parking and lane-block alerts keyed by type and car ids.
    @staticmethod
    def _current(rec: Dict) -> Dict[Tuple, Tuple[str, List[int], List[int], float]]:
        """key -> (type, car ids, slot ids, seconds it has already lasted) for one frame.
        Bad parking and blocked lanes only alert after a hold time; their `duration` puts
        the start of the incident back where the car actually stopped."""
        cur = {}
        for c in rec.get("collisions", []):
            cars = sorted((int(c["car1_id"]), int(c["car2_id"])))
            cur[(c["type"], *cars)] = (c["type"], cars, [], 0.0)
        for s in rec.get("straddles", []):
            cur[("STRADDLE", int(s["car_id"]))] = ("STRADDLE", [int(s["car_id"])], sorted(s["slot_ids"]),
                                                   float(s.get("duration", 0.0)))
        for o in rec.get("obstructions", []):
            cur[("OBSTRUCTION", int(o["car_id"]))] = ("OBSTRUCTION", [int(o["car_id"])], [],
                                                      float(o.get("duration", 0.0)))
        return cur

    # Opens new incidents, extends or reactivates ongoing ones, and closes those gone past the gap.
    def update(self, rec: Dict, t: float) -> None:
        """Feed one frame's record at video time t (seconds)."""
        seen = self._current(rec)
        for key, (kind, cars, slots, lasted) in seen.items():
            inc = self._open.get(key)
            if inc is None:
                inc = {"n": len(self.incidents) + 1, "type": kind, "cars": cars, "slots": slots,
                       "start": max(0.0, t - lasted), "end": t, "active": True}
                self.incidents.append(inc)
                self._open[key] = inc
                self.version += 1
            else:
                if not inc["active"]:
                    inc["active"] = True
                    self.version += 1
                inc["end"] = t
                if slots and slots != inc["slots"]:
                    inc["slots"] = sorted(set(inc["slots"]) | set(slots))
        for key, inc in list(self._open.items()):
            if key in seen:
                continue
            if inc["active"]:
                inc["active"] = False
                self.version += 1
            if t - inc["end"] > self.gap_s:
                del self._open[key]

    # Returns how many incidents of each alert type have been logged so far.
    def counts(self) -> Dict[str, int]:
        out = {k: 0 for k in LABELS}
        for inc in self.incidents:
            out[inc["type"]] += 1
        return out

    # Returns the number of incidents still in progress at the current frame.
    def active_count(self) -> int:
        return sum(inc["active"] for inc in self.incidents)

    # Builds the French-labelled incident table rows for the dashboard, newest first.
    def rows(self, limit: Optional[int] = None) -> List[Dict]:
        """Table rows, newest first."""
        incs = self.incidents[::-1][:limit] if limit else self.incidents[::-1]
        return [{
            "#": inc["n"],
            "Début": fmt_clock(inc["start"]),
            "Fin": "—" if inc["active"] else fmt_clock(inc["end"]),
            "Durée (s)": round(inc["end"] - inc["start"], 1),
            "Type": LABELS.get(inc["type"], inc["type"]),
            "Véhicules": " ↔ ".join(f"Car #{c}" for c in inc["cars"]),
            "Places": ", ".join(f"Slot {s:02d}" for s in inc["slots"]) or "—",
            "Statut": "🔴 En cours" if inc["active"] else "✅ Terminé",
        } for inc in incs]
