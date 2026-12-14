"""
Shared set-up for the evaluation tools: resolve a video's settings (a --preset from
src/video/presets.py, or explicit flags) and build the engine / tracker the way app.py does.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `src.*` imports

from src.video.presets import DEFAULT_CONF, DEFAULT_MODEL, VIDEO_PRESETS  # noqa: E402

REPORTS_DIR = Path("reports")


# Adds the shared video/detector flags (--preset, --video, --config, --model, ...) to an eval CLI.
def add_video_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--preset", choices=sorted(VIDEO_PRESETS),
                    help="Bundled video settings from src/video/presets.py (r1 = commercial lot, r2 = drone)")
    ap.add_argument("--video", help="Video file (overrides the preset)")
    ap.add_argument("--config", help="Slot config JSON (overrides the preset)")
    ap.add_argument("--model", help=f"Detector weights (default: preset's, else {DEFAULT_MODEL})")
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Detector confidence threshold")
    ap.add_argument("--imgsz", type=int, help="Detector input size (default: preset's, else 640)")
    ap.add_argument("--aerial", action="store_true", help="Top-down camera (drone)")
    ap.add_argument("--oblique", action="store_true", help="Oblique pole/building camera")
    ap.add_argument("--far-band", help="Tile this band of the image at native resolution: 'TOP,BOTTOM' "
                                       "as fractions of the height (e.g. 0.27,0.52), or 'off' (default: preset's)")


# Merges the chosen preset with explicit flags into one settings dict; exits if no video is given.
def resolve_video_args(args: argparse.Namespace) -> dict:
    cfg = dict(VIDEO_PRESETS.get(args.preset, {}))
    for key in ("video", "config", "model", "imgsz"):
        if getattr(args, key, None) is not None:
            cfg[key] = getattr(args, key)
    cfg["aerial"] = cfg.get("aerial", False) or args.aerial
    cfg["oblique"] = cfg.get("oblique", False) or args.oblique
    cfg.setdefault("model", DEFAULT_MODEL)
    cfg.setdefault("imgsz", 640)
    cfg["conf"] = args.conf
    band = getattr(args, "far_band", None)
    if band:
        cfg["far_band"] = None if band.lower() == "off" else tuple(float(v) for v in band.split(","))
    if not cfg.get("video"):
        sys.exit("error: give --preset or --video")
    return cfg


# Creates the YOLO+ByteTrack VehicleTracker from the resolved settings, as app.py does.
def build_tracker(cfg: dict, fps: float):
    from src.detection.tracker import VehicleTracker
    return VehicleTracker(model_name=cfg["model"], conf_threshold=cfg["conf"],
                          aerial=cfg["aerial"], fps=fps, imgsz=cfg["imgsz"], far_band=cfg.get("far_band"))


# Creates the SpatialEngine (slots, occupancy, collisions), loading the ML collision model if given.
def build_engine(cfg: dict, occupancy_mode: str = "rule", classifier=None, collision_model: str = None):
    """collision_model: path to LightGBM weights -> ML collision mode (as the dashboard does)."""
    from src.analytics.spatial_engine import SpatialEngine
    engine = SpatialEngine(config_path=cfg["config"], occupancy_mode=occupancy_mode,
                           slot_classifier=classifier, top_down=cfg["aerial"], oblique=cfg["oblique"],
                           collision_mode="ml" if collision_model else "rule")
    if collision_model:
        from src.collision.collision_model import CollisionModel
        engine.collision_model = CollisionModel(collision_model, pixel_to_metre_scale=1.0 / engine.px_per_metre)
    return engine


class NullVisualizer:
    """FramePipeline stand-in for headless runs: nothing is drawn."""

    # No-op: headless runs don't draw the auto-detected slots.
    def set_dynamic_slots(self, slots):
        pass

    # No-op: draws nothing and returns None instead of an annotated frame.
    def render(self, frame, *args, **kwargs):
        return None


# Returns a one-line Markdown summary of the run settings (video, model, conf, imgsz, camera flags).
def describe(cfg: dict) -> str:
    flags = [k for k in ("aerial", "oblique") if cfg.get(k)]
    if cfg.get("far_band"):
        flags.append("far-band tiles {:.2f}-{:.2f}".format(*cfg["far_band"]))
    return (f"`{Path(cfg['video']).name}` · model `{cfg['model']}` · conf {cfg['conf']} · "
            f"imgsz {cfg['imgsz']}" + (f" · {'/'.join(flags)}" if flags else ""))
