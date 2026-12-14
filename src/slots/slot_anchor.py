"""
Keep an auto-built slot map on the ground with the parked cars it was built from.

Feature-based camera tracking (src/detection/motion_compensator.py) drifts when the camera travels: a
drone flying over a lot sees buildings, trees and ground move differently (parallax). On a
15 s fly-over, slots built from parked cars read occupied 82 % of the time in the first third
of the clip and 12 % in the last third.

Parked cars are better landmarks than image features: they lie exactly on the ground plane
and the map was made from them. Every frame, the anchor slots (one per parked car) predicted
by GMC x the current correction are matched to the detected cars (mutual nearest neighbours,
within half a car width), and a RANSAC affine fit between the two point sets updates the
correction. Moving cars and empty anchor slots are outliers RANSAC drops; with too few
matches the previous correction is kept.
"""

from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np


# Returns the point near the bottom of a car's box where it touches the ground (its slot's centre).
def ground_point(bbox: Sequence[float]) -> np.ndarray:
    """Centre of the ground band of a car seen at an angle (the part an auto slot covers)."""
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2.0, y2 - 0.15 * (y2 - y1)], np.float64)


class SlotAnchor:
    # Stores the anchor slot centres, matching/RANSAC thresholds, and an identity correction matrix.
    def __init__(self, anchor_slots: List[Dict], min_pairs: int = 12, ransac_px: float = 4.0,
                 radius_frac: float = 0.5, max_shift_frac: float = 0.15):
        self.points = np.array([np.asarray(s["polygon"], np.float64).reshape(-1, 2).mean(0)
                                for s in anchor_slots], np.float64).reshape(-1, 2)
        self.min_pairs = min_pairs
        self.ransac_px = ransac_px
        self.radius_frac = radius_frac
        self.max_shift_frac = max_shift_frac
        self.C = np.eye(3)
        self.last_inliers = 0

    # Matches anchor slots to detected cars, refits the affine correction, returns corrected homography.
    def update(self, H: np.ndarray, tracked: List[Dict], frame_size=(1280, 720)) -> np.ndarray:
        """Refined homography frame0 -> current frame (C @ H)."""
        H = np.asarray(H, np.float64)
        if len(self.points) < self.min_pairs or len(tracked) < self.min_pairs:
            return self.C @ H
        pred = cv2.perspectiveTransform(self.points.reshape(-1, 1, 2), self.C @ H).reshape(-1, 2)
        det = np.array([ground_point(v["bbox"]) for v in tracked])
        width = np.array([v["bbox"][2] - v["bbox"][0] for v in tracked], np.float64)
        d = np.linalg.norm(pred[:, None] - det[None], axis=2)
        a_best, d_best = d.argmin(1), d.argmin(0)
        pairs = [(i, j) for i, j in enumerate(a_best)
                 if d_best[j] == i and d[i, j] < self.radius_frac * width[j]]
        if len(pairs) < self.min_pairs:
            return self.C @ H
        src = pred[[i for i, _ in pairs]].reshape(-1, 1, 2)
        dst = det[[j for _, j in pairs]].reshape(-1, 1, 2)
        # Affine, not a full homography: GMC already carries the perspective; the residual is
        # a small shift / shear, and 6 parameters stay stable with few (~15) parked cars where
        # 8 swung the map by +-100 px from frame to frame.
        A, mask = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_px)
        if A is None or mask is None or int(mask.sum()) < self.min_pairs:
            return self.C @ H
        D = np.vstack([A, [0.0, 0.0, 1.0]])
        if not self._sane(D, frame_size):
            return self.C @ H
        self.last_inliers = int(mask.sum())
        self.C = D @ self.C
        return self.C @ H

    # Rejects a correction that moves any frame corner too far (or produces non-finite values).
    def _sane(self, D: np.ndarray, frame_size) -> bool:
        """A per-frame correction is small: no frame corner moves more than max_shift_frac."""
        w, h = frame_size
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64).reshape(-1, 1, 2)
        moved = cv2.perspectiveTransform(corners, D).reshape(-1, 2) - corners.reshape(-1, 2)
        return bool(np.all(np.isfinite(moved)) and np.abs(moved).max() < self.max_shift_frac * max(w, h))


# Returns the slots whose name marks them as built from parked cars (prefix "Slot_P").
def anchor_slots_of(slots: List[Dict], prefix: str = "Slot_P") -> List[Dict]:
    """The slots an auto map built from parked cars (tools/mapping/auto_slots_oblique.py)."""
    return [s for s in slots if str(s.get("name", "")).startswith(prefix)]


# Builds a SlotAnchor when enabled and at least 12 anchor slots exist, otherwise returns None.
def maybe_anchor(slots: List[Dict], enabled: bool) -> Optional[SlotAnchor]:
    anchors = anchor_slots_of(slots) if enabled else []
    return SlotAnchor(anchors) if len(anchors) >= 12 else None
