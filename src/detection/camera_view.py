"""
Guess whether a video is filmed at an angle (pole camera, drone tilted forward) or straight
down (drone at 90 deg), so an uploaded video needs no setting.

Two cues from the first frame:
  * sky: a band of sky / horizon at the top of the image only exists in an angled view;
  * perspective: seen at an angle, cars near the bottom of the image are much bigger than
    cars near the top. Seen from straight above they are all about the same size.
"""

from typing import Dict, Tuple

import cv2
import numpy as np

# Measured on the first frames: top-down drone 4 % sky; angled views 47 % (cloudy drone
# fly-over) and 83 % (commercial lot). Perspective: 1.58x (commercial lot) but only 1.15x for
# a high drone -- the sky is the main cue, perspective the fallback when there is no sky
# (a pole camera aimed down at a lot).
SKY_FRACTION = 0.20      # share of smooth sky-like pixels in the top 15 % of the image
PERSPECTIVE_RATIO = 1.4  # near cars / far cars, median box height


# Returns the share of smooth, bright-or-blue (sky-like) pixels in the top band of the frame.
def sky_fraction(frame: np.ndarray, top: float = 0.15) -> float:
    """Share of sky-like pixels in the top of the frame: bright and unsaturated (overcast) or
    blue, AND smooth. Pale concrete and white car roofs seen from above are bright too, but
    full of edges (63 % "sky" on the top-down drone clip without the smoothness test)."""
    band = frame[: max(1, int(top * frame.shape[0]))]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    overcast = (v > 150) & (s < 45)
    blue = (h >= 90) & (h <= 130) & (s > 40) & (v > 110)
    gray = cv2.GaussianBlur(cv2.cvtColor(band, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    smooth = cv2.blur((grad < 12).astype(np.float32), (15, 15)) > 0.9  # no edges nearby
    return float(((overcast | blue) & smooth).mean())


# Compares median car height in the lower vs upper half of the image (NaN if too few cars).
def perspective_ratio(boxes: np.ndarray) -> float:
    """Median height of the lower-half cars over the upper-half cars (1 = no perspective)."""
    if len(boxes) < 8:
        return float("nan")
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    hgt = boxes[:, 3] - boxes[:, 1]
    lo, hi = cy >= np.median(cy), cy < np.median(cy)
    if lo.sum() < 3 or hi.sum() < 3:
        return float("nan")
    return float(np.median(hgt[lo]) / max(np.median(hgt[hi]), 1e-6))


# Classifies the view as "oblique" or "top_down" from the sky and perspective cues, with a reason.
def decide(sky: float, ratio: float, n_cars: int) -> Tuple[str, str]:
    """(view, reason) from the two cues."""
    if sky >= SKY_FRACTION:
        return "oblique", f"sky at the top of the image ({sky:.0%})"
    if np.isfinite(ratio) and ratio >= PERSPECTIVE_RATIO:
        return "oblique", f"near cars {ratio:.1f}x taller than far ones"
    if np.isfinite(ratio):
        return "top_down", f"no sky, cars the same size across the image ({ratio:.1f}x)"
    return "top_down", f"no sky and only {n_cars} cars seen at an angle (top-down cars look unlike COCO cars)"


# Runs YOLO on one frame and returns the guessed camera view and the reason for it.
def guess_view(frame: np.ndarray, model: str = "yolov8n-seg.pt", conf: float = 0.25) -> Dict:
    """{'view': 'oblique' | 'top_down', 'reason': str} for one frame (pipeline size, BGR)."""
    from src.detection.model_cache import get_yolo
    from src.detection.tracker import VehicleTracker

    yolo = get_yolo(model, "detect")
    classes = list(VehicleTracker.vehicle_classes(yolo.names))
    r = yolo(frame, imgsz=1280, conf=conf, classes=classes, verbose=False)[0]
    boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
    view, reason = decide(sky_fraction(frame), perspective_ratio(boxes), len(boxes))
    return {"view": view, "reason": reason}


# Reads a video's first frame, resizes it to 1280 px wide, and guesses its camera view.
def guess_view_of_video(path: str, **kw) -> Dict:
    cap = cv2.VideoCapture(path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"cannot read video {path}")
    return guess_view(cv2.resize(frame, (1280, int(round(frame.shape[0] * 1280 / frame.shape[1])))), **kw)
