"""
Pairwise conflict features for the learned collision / near-miss model (add-on F1).

All distances in metres, speeds in m/s, times in seconds. Pure numpy: no dependency on
the tracker or spatial engine, so it is unit-testable in isolation and reusable both for
offline training (on simulated trajectories) and at runtime (on real tracked positions).
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

CAR_DISC_RADIUS_M = 1.2  # approximates each car as a disc of this radius for TTC
TTC_CAP_S = 10.0
VEL_WINDOW_S = 0.5       # velocity = least-squares slope over this trailing window
HEADING_MIN_SPEED = 0.5  # m/s: slower than this, the direction of travel is noise


@dataclass
class TrackSample:
    """One car's state at one instant."""
    t: float
    x: float
    y: float
    heading: float  # radians, direction of travel when moving forward


@dataclass
class TrackHistory:
    """Up to the last ~1s of samples for one car, oldest first."""
    samples: List[TrackSample] = field(default_factory=list)

    # Appends a sample and drops those older than window_s seconds.
    def push(self, sample: TrackSample, window_s: float = 1.0):
        self.samples.append(sample)
        cutoff = sample.t - window_s
        self.samples = [s for s in self.samples if s.t >= cutoff]

    # Returns the car's most recent sample.
    @property
    def latest(self) -> TrackSample:
        return self.samples[-1]

    # Adds a tracked position and infers the heading from the direction of travel when moving.
    def push_position(self, t: float, x: float, y: float, window_s: float = 1.0):
        """Push a position whose heading is not observed (a tracked box): the heading is the
        smoothed direction of travel while the car moves faster than HEADING_MIN_SPEED,
        else the previous heading is kept. Training uses this too, so the model sees
        headings the same way at runtime as in training."""
        heading = self.latest.heading if self.samples else 0.0
        self.push(TrackSample(t=t, x=x, y=y, heading=heading), window_s)
        v = self.velocity()
        if np.linalg.norm(v) > HEADING_MIN_SPEED:
            self.samples[-1].heading = float(np.arctan2(v[1], v[0]))

    # Fits a straight line to the positions in a time range and returns its velocity, or None.
    def _fit_velocity(self, t_from: float, t_to: float) -> Optional[np.ndarray]:
        """Least-squares velocity of the samples with t_from <= t <= t_to (None if < 2)."""
        pts = [s for s in self.samples if t_from - 1e-9 <= s.t <= t_to + 1e-9]
        if len(pts) < 2:
            return None
        t = np.array([s.t for s in pts])
        if t[-1] - t[0] <= 0:
            return None
        tc = t - t.mean()
        den = float(tc @ tc)
        vx = float(tc @ np.array([s.x for s in pts])) / den
        vy = float(tc @ np.array([s.y for s in pts])) / den
        return np.array([vx, vy])

    # Returns the car's current velocity (m/s) fitted over the last half second, zero if too few samples.
    def velocity(self) -> np.ndarray:
        """Velocity fitted over the last VEL_WINDOW_S (least squares, so position noise of
        a few tens of cm does not read as metres per second the way a two-frame difference does)."""
        if len(self.samples) < 2:
            return np.zeros(2)
        v = self._fit_velocity(self.latest.t - VEL_WINDOW_S, self.latest.t)
        return np.zeros(2) if v is None else v

    # Returns the car's current speed in m/s.
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity()))

    # Measures how hard the car braked recently by comparing speeds in two halves of the window.
    def max_decel_last(self, window_s: float = 0.5) -> float:
        """Braking (speed drop per second) between the two halves of the trailing window,
        each half's speed fitted by least squares. 0 when the car keeps speed or speeds up."""
        if len(self.samples) < 4:
            return 0.0
        t1 = self.latest.t
        half = window_s / 2
        early = self._fit_velocity(t1 - window_s - half, t1 - half)
        late = self._fit_velocity(t1 - half, t1)
        if early is None or late is None:
            return 0.0
        return max(0.0, float(np.linalg.norm(early) - np.linalg.norm(late)) / half)

    # Returns True when the car moves against its heading, i.e. it is backing up.
    def is_reversing(self) -> bool:
        """True if velocity points opposite to the car's heading (reversing)."""
        v = self.velocity()
        if np.linalg.norm(v) < 1e-3:
            return False
        h = np.array([np.cos(self.latest.heading), np.sin(self.latest.heading)])
        return float(np.dot(v, h)) < 0


# Returns seconds until two car-sized discs touch at constant velocity, capped at 10 s if never.
def time_to_collision(p_rel: np.ndarray, v_rel: np.ndarray, r: float = CAR_DISC_RADIUS_M) -> float:
    """TTC for two discs of radius r, relative position p_rel and velocity v_rel.
    Returns TTC_CAP_S if no future collision under constant velocity."""
    a = float(v_rel @ v_rel)
    if a < 1e-9:
        return TTC_CAP_S
    b = 2 * float(p_rel @ v_rel)
    c = float(p_rel @ p_rel) - (2 * r) ** 2
    disc = b * b - 4 * a * c
    if disc < 0:
        return TTC_CAP_S
    t = (-b - np.sqrt(disc)) / (2 * a)
    return min(t, TTC_CAP_S) if t > 0 else TTC_CAP_S


# Computes the collision model's inputs for two cars: gap, closing speed, TTC, headings, braking, etc.
def pair_features(hist_a: TrackHistory, hist_b: TrackHistory, fps: float,
                   aisle_polygon=None) -> dict:
    """Compute the F1 feature set for one pair of tracks at the current instant."""
    a, b = hist_a.latest, hist_b.latest
    p_rel = np.array([b.x - a.x, b.y - a.y])
    v_a, v_b = hist_a.velocity(), hist_b.velocity()
    v_rel = v_b - v_a

    d = float(np.linalg.norm(p_rel)) - 2 * CAR_DISC_RADIUS_M
    d = max(0.0, d)
    v_close = -float(np.dot(p_rel, v_rel)) / (np.linalg.norm(p_rel) + 1e-9)
    ttc = time_to_collision(p_rel, v_rel)

    # ttc_min_1s: recompute TTC at each sample pair in the shared trailing window
    ttc_hist = []
    n = min(len(hist_a.samples), len(hist_b.samples))
    for sa, sb in zip(hist_a.samples[-n:], hist_b.samples[-n:]):
        pr = np.array([sb.x - sa.x, sb.y - sa.y])
        ttc_hist.append(time_to_collision(pr, v_rel))
    ttc_min_1s = min(ttc_hist) if ttc_hist else ttc

    speed_a, speed_b = hist_a.speed(), hist_b.speed()
    heading_rel = float(np.arctan2(np.sin(a.heading - b.heading), np.cos(a.heading - b.heading)))

    # Checks whether a point is in the driving aisle (always True when no aisle is given).
    def in_polygon(pt):
        if aisle_polygon is None:
            return True
        from shapely.geometry import Point, Polygon
        return Polygon(aisle_polygon).contains(Point(pt))

    return {
        "d": d,
        "v_close": v_close,
        "ttc": ttc,
        "ttc_min_1s": ttc_min_1s,
        "heading_rel": heading_rel,
        "speed_a": speed_a,
        "speed_b": speed_b,
        "decel_a": hist_a.max_decel_last(),
        "decel_b": hist_b.max_decel_last(),
        "reversing_a": float(hist_a.is_reversing()),
        "reversing_b": float(hist_b.is_reversing()),
        "in_aisle_a": float(in_polygon((a.x, a.y))),
        "in_aisle_b": float(in_polygon((b.x, b.y))),
    }


FEATURE_NAMES = [
    "d", "v_close", "ttc", "ttc_min_1s", "heading_rel", "speed_a", "speed_b",
    "decel_a", "decel_b", "reversing_a", "reversing_b", "in_aisle_a", "in_aisle_b",
]
