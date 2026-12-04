"""
Shared set-up for the evaluation tools: resolve a video's settings (a --preset from
src/presets.py, or explicit flags) and build the engine / tracker the way app.py does.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for `src.*` imports

from src.presets import DEFAULT_CONF, DEFAULT_MODEL, VIDEO_PRESETS  # noqa: E402

REPORTS_DIR = Path("reports")


def add_video_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--preset", choices=sorted(VIDEO_PRESETS),
                    help="Bundled video settings from src/presets.py (r1 = commercial lot, r2 = drone)")
    ap.add_argument("--video", help="Video file (overrides the preset)")
    ap.add_argument("--config", help="Slot config JSON (overrides the preset)")
    ap.add_argument("--model", help=f"Detector weights (default: preset's, else {DEFAULT_MODEL})")
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Detector confidence threshold")
    ap.add_argument("--imgsz", type=int, help="Detector input size (default: preset's, else 640)")
    ap.add_argument("--aerial", action="store_true", help="Top-down camera (drone)")
    ap.add_argument("--oblique", action="store_true", help="Oblique pole/building camera")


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
    if not cfg.get("video"):
        sys.exit("error: give --preset or --video")
    return cfg


def build_tracker(cfg: dict, fps: float):
    from src.tracker import VehicleTracker
    return VehicleTracker(model_name=cfg["model"], conf_threshold=cfg["conf"],
                          aerial=cfg["aerial"], fps=fps, imgsz=cfg["imgsz"])


def build_engine(cfg: dict, occupancy_mode: str = "rule", classifier=None):
    from src.spatial_engine import SpatialEngine
    return SpatialEngine(config_path=cfg["config"], occupancy_mode=occupancy_mode,
                         slot_classifier=classifier, top_down=cfg["aerial"], oblique=cfg["oblique"])


class NullVisualizer:
    """FramePipeline stand-in for headless runs: nothing is drawn."""

    def set_dynamic_slots(self, slots):
        pass

    def render(self, frame, *args, **kwargs):
        return None


def describe(cfg: dict) -> str:
    flags = [k for k in ("aerial", "oblique") if cfg.get(k)]
    return (f"`{Path(cfg['video']).name}` · model `{cfg['model']}` · conf {cfg['conf']} · "
            f"imgsz {cfg['imgsz']}" + (f" · {'/'.join(flags)}" if flags else ""))
