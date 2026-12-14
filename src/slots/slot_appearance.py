"""
Training-free slot occupancy from appearance: does the bay look like empty asphalt?

The detector misses many parked cars on a wide 4K fly-over (far, dark or packed tight), so a
bay mapped from its painted lines would read "free" under an undetected car. An empty bay is
plain asphalt between its lines; a parked car of any colour (white, black, red) stands out from
it. Per frame:

  1. the inner part of each visible bay (shrunk towards its centre, so the painted lines and
     the neighbours' bumpers stay out);
  2. the asphalt colour: the median colour of the most uniform bays (empty asphalt is the
     most uniform surface in a lot);
  3. p(occupied) from the share of the bay's pixels far from that colour (CIELAB distance).

Same interface as SlotClassifier: predict(frame, slots) -> {slot_id: p}.
"""

from typing import Dict, List

import cv2
import numpy as np


class AsphaltClassifier:
    # Stores the shrink, colour-distance and lo/hi thresholds and the per-frame result cache.
    def __init__(self, every_n_frames: int = 3, shrink: float = 0.6, color_dist: float = 25.0,
                 min_px: int = 6, uniform_share: float = 0.4, lo: float = 0.2, hi: float = 0.5):
        """A bay whose off-asphalt share is <= lo reads p=0, >= hi reads p=1 (linear between)."""
        self.every_n_frames = max(1, every_n_frames)
        self.shrink, self.color_dist, self.min_px = shrink, color_dist, min_px
        self.uniform_share, self.lo, self.hi = uniform_share, lo, hi
        self._frame_count = 0
        self._last: Dict[int, float] = {}

    # Returns the LAB pixels inside the bay polygon shrunk towards its centre (empty if too small).
    def _inner_pixels(self, lab: np.ndarray, polygon) -> np.ndarray:
        p = np.asarray(polygon, np.float32)
        c = p.mean(0)
        inner = (c + (p - c) * self.shrink).astype(np.int32)
        x0, y0 = np.maximum(inner.min(0), 0)
        x1, y1 = np.minimum(inner.max(0) + 1, (lab.shape[1], lab.shape[0]))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return np.zeros((0, 3), np.float32)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [inner - [x0, y0]], 1)
        return lab[y0:y1, x0:x1][m.astype(bool)]

    # Estimates asphalt colour from the most uniform bays; returns each bay's share of off-asphalt pixels.
    def scores(self, frame: np.ndarray, slots: List[Dict]) -> Dict[int, float]:
        """{slot_id: share of off-asphalt pixels} for the slots big enough to judge."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        px = {s["id"]: self._inner_pixels(lab, s["polygon"]) for s in slots}
        px = {k: v for k, v in px.items() if len(v) >= self.min_px}
        if len(px) < 8:
            return {}
        ids = list(px)
        meds = np.array([np.median(px[k], 0) for k in ids])
        spread = np.array([np.percentile(px[k][:, 0], 90) - np.percentile(px[k][:, 0], 10) for k in ids])
        uniform = spread <= np.percentile(spread, 100 * self.uniform_share)
        ref = np.median(meds[uniform], 0)
        return {k: float((np.linalg.norm(px[k] - ref, axis=1) > self.color_dist).mean()) for k in ids}

    # Every n frames maps off-asphalt shares to p(occupied) in [0, 1]; returns cached values in between.
    def predict(self, frame: np.ndarray, slots: List[Dict]) -> Dict[int, float]:
        self._frame_count += 1
        if self._last and self._frame_count % self.every_n_frames != 0:
            return {s["id"]: self._last[s["id"]] for s in slots if s["id"] in self._last}
        sc = self.scores(frame, slots)
        self._last = {k: float(np.clip((v - self.lo) / (self.hi - self.lo), 0, 1)) for k, v in sc.items()}
        return dict(self._last)
