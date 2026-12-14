"""
One frame of the full pipeline: GMC -> slot warp -> detect/track -> spatial engine -> render.

GMC (ORB + RANSAC, CPU) and detection (GPU) don't depend on each other, so GMC runs on a
worker thread while the tracker waits on the GPU. OpenCV releases the GIL, so the two really
overlap. Only the scheduling changes: every stage gets the same inputs as before.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.detection.motion_compensator import CameraMotionCompensator
from src.slots.slot_anchor import maybe_anchor


class FramePipeline:
    # Wires the spatial engine, tracker and renderer together and keeps the original slot/lane maps.
    def __init__(self, engine, tracker, visualizer, max_features: int = 500, ground_gmc: bool = False,
                 anchor_slots: bool = False, follow_far_band: bool = False):
        """ground_gmc: estimate camera motion from features around the vehicles only (the
        ground plane), using the previous frame's boxes. For cameras that travel (a drone
        flying past buildings), where whole-image matching drifts by parallax."""
        self.engine = engine
        self.tracker = tracker
        self.visualizer = visualizer
        self.gmc = CameraMotionCompensator(max_features=max_features)
        self.ground_gmc = ground_gmc
        self._last_boxes = None
        self.base_slots = [dict(s) for s in engine.slots]
        self.base_lane_zones = [dict(lz) for lz in engine.lane_zones]
        # Auto maps of a travelling camera: re-anchor the map on its parked cars every frame.
        self.anchor = maybe_anchor(self.base_slots, anchor_slots)
        # The tracker's far band (rows tiled at native resolution) is chosen on frame 0. With
        # follow_far_band it moves with the camera: a drone tilting up slid the lot out of a
        # fixed band and detected cars fell from 211 to 27 over a 15 s clip.
        self.follow_far_band = follow_far_band
        self._base_band = getattr(tracker, "far_band", None)
        self._last_H = np.eye(3)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gmc")

    # Runs one frame through camera-motion, tracking, slot warp and analytics; returns image, stats, tracks.
    def process(self, frame: np.ndarray, t: float, fps_display: float = 30.0,
                full_frame: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict, List[Dict]]:
        """full_frame: the original high-resolution frame, if the tracker tiles its far band."""
        h, w = frame.shape[:2]
        if self.follow_far_band and self._base_band is not None:
            # Keep the last band once it leaves the view (None would switch tracker paths).
            self.tracker.far_band = self.band_in_view(self._base_band, self._last_H, h, w) or self.tracker.far_band
        gmc_job = self._pool.submit(self.gmc.update, frame, self._last_boxes)
        tracked = self.tracker.track(frame, full_frame=full_frame)  # GPU, overlaps with GMC
        gmc_job.result()
        if self.ground_gmc:
            self._last_boxes = [v["bbox"] for v in tracked]

        zone_info = self.gmc.get_active_zone_info()
        H = self.gmc.accumulated_H
        if self.anchor is not None:
            H = self.anchor.update(H, tracked, frame_size=(w, h))
        self._last_H = np.asarray(H, np.float64)
        comp_slots = self.gmc.transform_polygons(self.base_slots, frame_width=w, frame_height=h, H=H)
        self.engine.set_dynamic_slots(comp_slots)
        self.visualizer.set_dynamic_slots(comp_slots)
        if self.base_lane_zones:
            self.engine.set_dynamic_lane_zones(
                self.gmc.transform_polygons(self.base_lane_zones, frame_width=w, frame_height=h, H=H))

        analytics = self.engine.update(tracked, current_time=t, camera_dx=self.gmc.camera_dx,
                                       camera_dy=self.gmc.camera_dy, frame=frame,
                                       ground_H=self.gmc.accumulated_H)
        vis = self.visualizer.render(frame, analytics, tracked, zone_info=zone_info, fps=fps_display)
        return vis, analytics, tracked

    # Moves the tracker's far detection band along with the camera, or returns None once off-screen.
    @staticmethod
    def band_in_view(band, H, h: int, w: int):
        """Frame-0 band (top, bottom fractions of the height) as seen through homography H
        (frame 0 -> now), clipped to the frame; None once it has left the view."""
        y0, y1 = band[0] * h, band[1] * h
        pts = np.array([[0, y0], [w, y0], [0, y1], [w, y1], [w / 2, y0], [w / 2, y1]], np.float64)
        H = np.asarray(H, np.float64)
        q = (H @ np.c_[pts, np.ones(len(pts))].T).T
        ys = q[:, 1] / q[:, 2]
        top, bottom = max(0.0, ys.min() / h), min(1.0, ys.max() / h)
        return (top, bottom) if bottom - top > 0.02 else None

    # Shuts down the background camera-motion worker thread.
    def close(self):
        self._pool.shutdown(wait=False)
