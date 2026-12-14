"""
Runtime wrapper around the trained LightGBM collision/near-miss model (add-on F2/F3,
runtime integration step). Applies the same 3-frame hysteresis idea used for slot
occupancy, so a single noisy frame does not flip the alert state.

NOTE on units: the model was trained on metric features from the synthetic simulator
(tools/training/simulate_trajectories.py + tools/training/train_collision_model.py). Cameras with a ground
calibration (add-on A, tools/mapping/calibrate_ground.py) pass real metres per track. Others fall
back to `pixel_to_metre_scale`, a single constant (75 px -> 1.0 m), which is only a
stand-in for a calibration.
"""

import json
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np

from src.collision.trajectory_features import FEATURE_NAMES, TrackHistory, pair_features

PX_PER_METRE_FALLBACK = 75.0  # matches SpatialEngine's collision_dist_threshold=75px == 1.0 m


class CollisionModel:
    # Loads the LightGBM model and its alert thresholds, and sets up per-track and per-pair state.
    def __init__(self, model_path: str, pixel_to_metre_scale: float = 1.0 / PX_PER_METRE_FALLBACK,
                 hysteresis_frames: int = 3):
        self.model = lgb.Booster(model_file=model_path)
        meta_path = Path(model_path).with_suffix(".json")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.labels = self.meta.get("labels", ["NORMAL", "NEAR_MISS", "COLLISION"])
        self.p_collision_threshold = self.meta.get("alert_threshold_collision", 0.6)
        self.p_near_or_collision_threshold = self.meta.get("alert_threshold_near_or_collision", 0.5)
        self.scale = pixel_to_metre_scale  # metres per pixel
        self.hysteresis_frames = hysteresis_frames

        self._histories: Dict[int, TrackHistory] = {}
        self._pair_alert_streak: Dict[Tuple[int, int], int] = {}

    # Returns the position history of a track, creating an empty one the first time it is seen.
    def _get_history(self, track_id: int) -> TrackHistory:
        if track_id not in self._histories:
            self._histories[track_id] = TrackHistory()
        return self._histories[track_id]

    # Records a car's position this frame in metres (ground calibration or pixel fallback scale).
    def update_track(self, track_id: int, bbox, t: float, ground_m=None):
        """Push one frame of a track's position in metres: `ground_m` when the camera has a
        ground calibration (config "ground_homography"), else the bottom-centre pixel times
        the constant fallback scale."""
        if ground_m is not None:
            x, y = float(ground_m[0]), float(ground_m[1])
        else:
            x, y = (bbox[0] + bbox[2]) / 2.0 * self.scale, bbox[3] * self.scale
        hist = self._get_history(track_id)
        hist.push_position(t, x, y)

    # Scores each close pair with the model; returns alerts for pairs flagged several frames in a row.
    def predict(self, pairs: List[Tuple[int, int]], fps: float, t: float) -> List[Dict]:
        """pairs: list of (track_id_a, track_id_b) for tracks closer than ~8 m.
        Returns one dict per pair with the same key shape SpatialEngine's rule alerts use."""
        out = []
        for a_id, b_id in pairs:
            if a_id not in self._histories or b_id not in self._histories:
                continue
            hist_a, hist_b = self._histories[a_id], self._histories[b_id]
            if len(hist_a.samples) < 2 or len(hist_b.samples) < 2:
                continue
            feats = pair_features(hist_a, hist_b, fps=fps)
            X = np.array([[feats[name] for name in FEATURE_NAMES]])
            probs = self.model.predict(X)[0]  # [p_normal, p_near_miss, p_collision]
            p_near, p_coll = probs[1], probs[2]

            key = (min(a_id, b_id), max(a_id, b_id))
            is_alert = p_coll >= self.p_collision_threshold or (p_near + p_coll) >= self.p_near_or_collision_threshold
            self._pair_alert_streak[key] = self._pair_alert_streak.get(key, 0) + 1 if is_alert else 0

            if self._pair_alert_streak[key] >= self.hysteresis_frames:
                alert_type = "COLLISION" if p_coll >= self.p_collision_threshold else "NEAR_MISS"
                out.append({
                    "type": alert_type,
                    "car1_id": a_id,
                    "car2_id": b_id,
                    "p_collision": float(p_coll),
                    "p_near_miss": float(p_near),
                    "distance_m": feats["d"],
                    "ttc_s": feats["ttc"],
                    "source": "ml",
                })
        return out
