"""
Geometric check of a collision / near-miss alert, from the two cars' tracked boxes around it
(the "track" the EventRecorder stores in the event's details). No model, no images.

Why: almost every false alarm on our videos is one car driving PAST another (along a row of
parked cars, or behind it from the camera's point of view). A car driving INTO another one
moves along the line that joins them. Telling the two apart needs no vision model:

    p(t) = ground point of B - ground point of A     (relative position)
    v    = least-squares slope of p over the window  (relative velocity)
    miss distance = |p(0) x v| / |v|                 (how far B passes from A if nothing changes)

Only RELATIVE motion is used, so a panning camera (same shift for both cars) cancels out.
Distances are in car widths (the mean box width of the two cars), so near and far pairs
compare. Ground point: bottom-centre of the box for an oblique camera, centre for top-down.

Calibrated cameras (config "ground_homography"): the track also holds each car's ground
position in metres ("GA" / "GB"). Those are used instead of pixels, with a fixed 1.8 m car
width as the unit, so a car passing BEHIND a parked one (close on screen, metres away on the
ground) is no longer mistaken for one driving into it.
"""

from typing import Dict, List, Optional, Sequence

import numpy as np

WINDOW = (-1.0, 0.5)   # seconds around the alert used for the fit (all the recorder keeps)
MIN_SAMPLES = 4
STILL_SPEED = 0.15     # car widths per second: below this the pair is not moving relative to each other
PASSING_MISS = 0.8     # car widths: a pair passing further apart than this is not heading for contact
CAR_WIDTH_M = 1.8      # the unit when ground positions in metres are available


# Converts boxes to one ground point each: bottom-centre for oblique cameras, centre for top-down.
def _points(boxes: np.ndarray, view: str) -> np.ndarray:
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    y = boxes[:, 3] if view == "oblique" else (boxes[:, 1] + boxes[:, 3]) / 2
    return np.stack([x, y], axis=1)


# Builds the pair's relative position around the alert, in car widths (metres if calibrated), and fits it.
def features(track: Dict[str, List[Sequence[float]]], view: str = "oblique") -> Optional[Dict]:
    """Relative-motion measurements of one alert, or None if the cars were not seen together enough."""
    if track.get("GA") and track.get("GB"):
        return _features_ground(track)
    a = {round(r[0], 3): r[1:] for r in track.get("A", []) if WINDOW[0] <= r[0] <= WINDOW[1]}
    b = {round(r[0], 3): r[1:] for r in track.get("B", []) if WINDOW[0] <= r[0] <= WINDOW[1]}
    ts = sorted(set(a) & set(b))
    if len(ts) < MIN_SAMPLES:
        return None
    t = np.array(ts)
    ba, bb = np.array([a[k] for k in ts], float), np.array([b[k] for k in ts], float)
    scale = float(np.median(((ba[:, 2] - ba[:, 0]) + (bb[:, 2] - bb[:, 0])) / 2))
    if scale <= 1:
        return None
    p = (_points(bb, view) - _points(ba, view)) / scale
    return _relative_motion(t, p, scale_px=round(scale, 1))


# Same as features() but from the cars' calibrated ground positions, using a 1.8 m car width as unit.
def _features_ground(track: Dict) -> Optional[Dict]:
    a = {round(r[0], 3): r[1:] for r in track["GA"] if WINDOW[0] <= r[0] <= WINDOW[1]}
    b = {round(r[0], 3): r[1:] for r in track["GB"] if WINDOW[0] <= r[0] <= WINDOW[1]}
    ts = sorted(set(a) & set(b))
    if len(ts) < MIN_SAMPLES:
        return None
    p = (np.array([b[k] for k in ts], float) - np.array([a[k] for k in ts], float)) / CAR_WIDTH_M
    return _relative_motion(np.array(ts), p, ground=True)


# Fits the two cars' relative motion and returns speed, current/min distance, miss distance, closing.
def _relative_motion(t: np.ndarray, p: np.ndarray, **extra) -> Dict:
    v = np.polyfit(t, p, 1)[0]                       # relative velocity, car widths / s
    p0 = p[np.argmin(np.abs(t))]                     # relative position at the alert
    speed = float(np.hypot(*v))
    dist = float(np.hypot(*p0))
    if speed > 1e-6:
        miss = float(abs(p0[0] * v[1] - p0[1] * v[0]) / speed)
        t_cpa = float(-(p0 @ v) / speed ** 2)        # seconds until closest approach (<0: already passed)
        closing = float(-(p0 @ v) / max(dist, 1e-6))  # car widths / s, >0 when getting closer
    else:
        miss, t_cpa, closing = dist, 0.0, 0.0
    return {"rel_speed": round(speed, 3), "dist_now": round(dist, 3), "miss": round(miss, 3),
            "t_cpa": round(t_cpa, 3), "closing": round(closing, 3),
            "min_dist": round(float(np.min(np.hypot(p[:, 0], p[:, 1]))), 3),
            "n": len(t), **extra}


# Labels an alert a false alarm if the cars are still relative to each other or just driving past.
def assess(track: Dict, view: str = "oblique") -> Dict:
    """{"verdict": "false_alarm" | "keep" | "unknown", "reason": French text, "features": {...}}.
    "keep" means the geometry cannot rule the alert out; it never confirms a collision."""
    f = features(track or {}, view)
    if f is None:
        return {"verdict": "unknown", "reason": "trajectoires trop courtes", "features": None}
    if f["rel_speed"] < STILL_SPEED:
        return {"verdict": "false_alarm", "features": f,
                "reason": "les deux véhicules ne bougent pas l'un par rapport à l'autre"}
    if f["miss"] > PASSING_MISS:
        return {"verdict": "false_alarm", "features": f,
                "reason": f"trajectoire de passage : écart prévu {f['miss']:.1f} largeur(s) de voiture"}
    return {"verdict": "keep", "features": f,
            "reason": f"trajectoire vers l'autre véhicule : écart prévu {f['miss']:.1f} largeur(s) de voiture"}
