"""
Pipeline settings for the bundled real videos, shared by the dashboard (app.py) and the
evaluation tools (tools/evaluation/eval_occupancy.py, tools/evaluation/eval_tracking.py) so both always run a
video the same way.

"model" is only set where the video needs a specific detector; otherwise the caller picks
one (the dashboard's model selector, or DEFAULT_MODEL in the tools).
"""

DEFAULT_MODEL = "yolov8n-seg.pt"  # dashboard default (second entry of its model list)
DEFAULT_CONF = 0.25               # dashboard default confidence threshold

VIDEO_PRESETS = {
    "r1": {
        "video": "14292633_3840_2160_30fps.mp4",
        # commercial_parking_slots.json was calibrated at the native 3840x2160 resolution
        # while the app always runs tracking/matching on a 1280x720 downscale -- its slot
        # polygons sit entirely outside that frame (3x too large), so every slot read as
        # permanently out-of-view/empty. commercial_parking_zones.json is the correct,
        # zone-aware calibration. Slots A1-A9 / B1-B9 are traced from the painted bay lines
        # (Hough), C1 is the white SUV by the kerb, P1-P54 are the other parked cars found by
        # tools/mapping/auto_slots_oblique.py.
        "config": "configs/commercial_parking_zones.json",
        # Camera looks across the lot: slot / contact tests use each car's ground band.
        "oblique": True,
        # Far rows are 30-40 px cars: YOLO at 640 sees ~38 cars per frame, at 1280 ~69.
        "imgsz": 1280,
        # Cars in the far rows (by the shops / hotel) are ~20x15 px at 720p and mostly missed;
        # the tracker also runs on native-4K tiles over this band of the image (fractions of
        # the frame height). See src/detection/tracker.py and reports/occupancy_eval_r1_*.md.
        "far_band": (0.27, 0.52),
    },
    "r2": {
        "video": "4196207-uhd_3840_2160_24fps.mp4",
        # Hand-drawn drone_parking_lot.json was misaligned (polygons spanning 1.5-2 real
        # spaces, 141 of ~260 slots). This one is generated from the parked cars by
        # tools/mapping/auto_slots_from_detections.py.
        "config": "configs/drone_parking_lot_auto.json",
        # Top-down cars are invisible to COCO YOLO -> aerial-trained detector (falls back to
        # tiled COCO detection if the weights are missing, see src/detection/aerial_detector.py).
        "aerial": True,
        "model": "models/geotrax_yolov8s_1920.pt",
    },
    "j1": {
        # Public-domain street CCTV (Wikimedia Commons, "Jilin Tonghua car rear-end collision
        # accident, 2025-03-11", {{PD-automated}}). A van drives into a parked SUV at ~38.5 s and
        # pushes it into the sedan ahead; before that, ~38 s of cars driving past parked ones.
        # Used as real positives / negatives for the LLM alert check (tools/evaluation/eval_llm_review.py).
        # Slots: tools/mapping/auto_slots_oblique.py with painted=False (the railings read as bays).
        "video": "data/raw_videos/jilin_cctv_collision_2025-03-11.webm",  # not in git: download URL in README
        "config": "configs/jilin_street_auto.json",
        "oblique": True,
        "imgsz": 1280,
    },
}
