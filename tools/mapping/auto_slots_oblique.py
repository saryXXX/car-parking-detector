"""
Extend a slot map for an oblique (pole / building) camera with one slot per parked car.

Every tracked car whose ground point stays still (in the GMC-stabilised frame) for at least
--min-still frames is parked; its slot is the ground band of its segmentation mask (the
bottom of the silhouette, where the wheels touch the bay), mapped back to frame 0. Slots
that land on an existing (hand-traced) slot are skipped, so traced bays keep priority and
still provide the empty spaces.

    python tools/mapping/auto_slots_oblique.py --video 14292633_3840_2160_30fps.mp4 \
        --base configs/commercial_parking_zones.json --out configs/commercial_parking_zones.json

Writes a preview image next to --out. Only finds spaces that hold a car at some point in the
clip; trace empty rows by hand (or with paint lines) if they matter.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.detection.motion_compensator import CameraMotionCompensator  # noqa: E402
from src.detection.tracker import VehicleTracker  # noqa: E402

W, H = 1280, 720


# Rasterises a car's mask and returns the convex hull of its bottom band (where wheels meet the bay), or None.
def ground_band_polygon(mask_xy: np.ndarray, band_frac: float) -> np.ndarray | None:
    """Convex hull of the lowest `band_frac` of the mask in every column (frame coords)."""
    pts = np.asarray(mask_xy, dtype=np.float32)
    if len(pts) < 3:
        return None
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [(pts - [x0, y0]).astype(np.int32)], 1)
    cols = m.any(0)
    if not cols.any():
        return None
    lowest = h - 1 - np.argmax(m[::-1], axis=0)
    band = max(2, int(band_frac * h))
    keep = m.astype(bool) & (np.arange(h)[:, None] >= lowest - band) & cols
    ys, xs = np.nonzero(keep)
    if len(xs) < 10:
        return None
    hull = cv2.convexHull(np.stack([xs + x0, ys + y0], 1).astype(np.int32))
    hull = cv2.approxPolyDP(hull, 1.5, True).reshape(-1, 2)
    return hull.astype(np.float32) if len(hull) >= 3 else None


# Maps a polygon seen in frame k back into frame-0 coordinates with the inverse camera homography.
def to_frame0(poly: np.ndarray, H_0_to_k: np.ndarray) -> np.ndarray:
    Hinv = np.linalg.inv(H_0_to_k.astype(np.float64))
    return cv2.perspectiveTransform(poly.reshape(-1, 1, 2).astype(np.float64), Hinv).reshape(-1, 2)


# Returns how much two convex polygons overlap, as intersection area over the smaller polygon's area.
def poly_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection area / area of the smaller polygon."""
    inter, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    small = min(cv2.contourArea(a.astype(np.float32)), cv2.contourArea(b.astype(np.float32)))
    return inter / small if small > 0 else 0.0


# Flags each observation of a track whose ground point barely moved (camera-compensated) over the last frames.
def still_flags(o: list, lag: int, tol_frac: float, min_lag: int = 5, smooth: int = 9) -> np.ndarray:
    """Per observation: did the car's ground point stay put over the last ~`lag` frames?

    Compared locally in image space: the point seen `lag` frames earlier is carried to the
    current frame by the camera motion (H_k @ H_{k-lag}^-1), which avoids extrapolating far
    outside frame 0. Short tracks (cars leaving the view) fall back to the longest lag
    >= min_lag they have. Boxes cut by the frame border never count.

    The tolerance is loose on purpose: the bottom-centre of a box is not a fixed ground point
    for a nearby 3D car -- it slides by up to ~0.2 car heights over half a second as the
    viewing angle changes -- while a car creeping through the aisle moves >= ~0.3. A rolling
    median keeps one jittery frame from splitting a parked run."""
    by_frame = {ob["frame"]: ob for ob in o}
    res = np.full(len(o), np.nan)
    for k, ob in enumerate(o):
        if ob["border"]:
            continue
        prev = next((by_frame[ob["frame"] - L] for L in range(lag, min_lag - 1, -1)
                     if ob["frame"] - L in by_frame and not by_frame[ob["frame"] - L]["border"]), None)
        if prev is None:
            continue
        M = ob["H"].astype(np.float64) @ np.linalg.inv(prev["H"].astype(np.float64))
        p = cv2.perspectiveTransform(prev["g"].reshape(1, 1, 2), M).reshape(2)
        res[k] = np.hypot(*(p - ob["g"])) / ob["h"]
    half = smooth // 2
    with np.errstate(all="ignore"):
        med = np.array([np.nanmedian(res[max(0, k - half):k + half + 1])
                        if not np.isnan(res[k]) else np.nan for k in range(len(o))])
    return np.nan_to_num(med, nan=np.inf) < tol_frac


# Returns (start, end) indices of the longest run of True flags, i.e. the longest parked stretch.
def longest_run(flags: np.ndarray) -> tuple[int, int]:
    best, start = (0, 0), None
    for k, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = k
        elif not f and start is not None:
            if k - start > best[1] - best[0]:
                best = (start, k)
            start = None
    return best


# Removes new slots much larger than their nearest neighbours (roofs, buses mistaken for parked cars).
def drop_oversized(polys: list, others: list, k: int = 8, max_ratio: float = 2.5) -> list:
    """Drop slots far bigger than the slots around them (sqrt of area > max_ratio x the median
    of the k nearest): a roof structure or a bus taken for a parked car."""
    every = [np.asarray(p, np.float32) for p in polys + others]
    if len(every) <= k:
        return polys
    c = np.array([p.mean(0) for p in every])
    size = np.array([np.sqrt(max(cv2.contourArea(p), 1e-6)) for p in every])
    out = []
    for i, p in enumerate(polys):
        d = np.linalg.norm(c - c[i], axis=1)
        d[i] = np.inf
        near = np.argsort(d)[:k]
        if size[i] <= max_ratio * np.median(size[near]):
            out.append(p)
    return out


# Averages undirected angles (modulo pi) via doubled-angle sin/cos, used for row direction.
def _axial_mean(angles: np.ndarray) -> float:
    """Mean of undirected directions (radians, modulo pi)."""
    return 0.5 * np.arctan2(np.sin(2 * angles).mean(), np.cos(2 * angles).mean())


# Finds evenly spaced gaps between slots of the same row and returns new empty-bay polygons for them.
def fill_row_gaps(polys: list, max_fill: int = 4, cone_deg: float = 12.0, k_dir: int = 4,
                  snap: float = 0.3, skip=None) -> list:
    """Empty bays between parked cars of the same row.

    Parked cars sit in straight rows (straight in the image too: perspective keeps lines) at a
    regular spacing. Per slot: the row direction is the axial mean of the nearest-neighbour
    directions of its `k_dir` nearest slots (one empty bay next to it cannot turn the row), the
    pitch is its nearest-neighbour distance. Looking along the row both ways, the first slot
    within `cone_deg` at a distance D of 1.6-(max_fill+1.4) pitches leaves round(D/p)-1 empty
    bays -- only if D/p is within `snap` of a whole number (bays are evenly spaced, a cross
    aisle is not). New slots copy the neighbours' shape, sized by interpolation.
    skip(centre) -> True drops a new slot (e.g. on grass). Returns the new polygons."""
    if len(polys) < 3:
        return []
    polys = [np.asarray(p, np.float32) for p in polys]
    c = np.array([p.mean(0) for p in polys])
    d = np.linalg.norm(c[:, None] - c[None], axis=2)
    np.fill_diagonal(d, np.inf)
    nn = d.argmin(1)
    pitch = d[np.arange(len(c)), nn]
    nn_ang = np.arctan2(*(c[nn] - c)[:, ::-1].T)
    order = np.argsort(d, axis=1)[:, :k_dir]
    row_ang = np.array([_axial_mean(np.append(nn_ang[order[i]], nn_ang[i])) for i in range(len(c))])
    cos_cone = np.cos(np.radians(cone_deg))

    new, done = [], set()
    for i in range(len(c)):
        u = np.array([np.cos(row_ang[i]), np.sin(row_ang[i])])
        for sgn in (1.0, -1.0):
            v = c - c[i]
            along = (v @ u) * sgn
            with np.errstate(invalid="ignore", divide="ignore"):
                cosang = along / np.linalg.norm(v, axis=1)
            cone = (along > 0) & (cosang >= cos_cone)
            cone[i] = False
            if not cone.any():
                continue
            k = int(np.where(cone, d[i], np.inf).argmin())
            if (min(i, k), max(i, k)) in done:
                continue
            uk = np.array([np.cos(row_ang[k]), np.sin(row_ang[k])])
            if abs((c[k] - c[i]) @ uk) < cos_cone * d[i, k]:
                continue  # k's own row runs another way: i and k are not in the same row
            p = 0.5 * (pitch[i] + pitch[k])
            if abs(pitch[i] - pitch[k]) > 0.5 * p:
                continue  # different spacing: not the same row
            ratio = d[i, k] / p
            n = int(round(ratio)) - 1
            if ratio < 1.6 or n < 1 or n > max_fill or abs(ratio - round(ratio)) > snap:
                continue
            done.add((min(i, k), max(i, k)))
            for m in range(1, n + 1):
                t = m / (n + 1)
                src = polys[i] if t <= 0.5 else polys[k]
                sc = (1 - t) * np.sqrt(cv2.contourArea(polys[i])) + t * np.sqrt(cv2.contourArea(polys[k]))
                base_sz = max(np.sqrt(cv2.contourArea(src)), 1e-6)
                centre = (1 - t) * c[i] + t * c[k]
                poly = (src - src.mean(0)) * (sc / base_sz) + centre
                if skip is not None and skip(centre):
                    continue
                if any(poly_overlap(poly, q) > 0.1 for q in polys + new):
                    continue
                new.append(poly.astype(np.float32))
    return new


# Tracks the video, turns still cars, painted bays and row gaps into slots, writes config + preview, returns stats.
def build(video: str, out: str, base: str | None = None, model: str = "yolov8n-seg.pt",
          conf: float = 0.25, min_still: int = 15, min_height: float | None = None, band: float = 0.3,
          max_dwell: int = 15, imgsz: int = 1280, far_band="auto", stride: int = 1,
          ground_gmc: bool = False, fill_gaps: bool = True, painted: bool = True,
          paint_every_s: float = 2.0, progress=None) -> dict:
    """Build the slot map; returns a summary dict. far_band: "auto" (estimated from frame 0 on a
    larger-than-720p source), None / "off", or (top, bottom) fractions of the frame height.
    The band is saved in the config so the dashboard tracks with the same 4K tiles.
    stride: analyse every n-th frame (min_still counts analysed frames); 2 halves the time.
    painted: trace bays from the painted lines every `paint_every_s` seconds (a moving camera
    brings new rows into view), mapped back to frame 0.
    progress(done_frames, total_frames) is called while the video is read."""
    base = json.loads(Path(base).read_text()) if base else {"slots": []}
    if isinstance(base, list):
        base = {"slots": base}
    base["slots"] = [s for s in base["slots"] if s.get("zone") != "ZONE_P"]  # re-runs replace old output
    # Driving lanes, plus hand-marked "no_slot_zones" (roads, kiosks the detector takes for cars).
    lanes = [np.array(z["polygon"], np.float32) for z in base.get("lane_zones", []) + base.get("no_slot_zones", [])]
    base_polys = [np.array(s["polygon"], np.float32) for s in base["slots"]]

    tracker = VehicleTracker(model_name=model, conf_threshold=conf, imgsz=imgsz)
    gmc = CameraMotionCompensator(max_features=500)
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    paint_every = max(1, int(round(paint_every_s * (cap.get(cv2.CAP_PROP_FPS) or 25))))
    obs = defaultdict(list)  # id -> [(ground point f0, band polygon f0, touches_border, frame)]
    frame0, idx = None, 0
    lined = []  # bays traced from the painted lines, in frame-0 coords (empty ones included)
    lined_rows = []  # the same bays, grouped by row
    if far_band == "off":
        far_band = None
    raw = -1
    while True:
        ok = cap.grab()
        if not ok:
            break
        raw += 1
        if raw % stride:
            continue
        ok, full = cap.retrieve()
        if not ok:
            break
        if progress:
            progress(raw + 1, total)
        frame = cv2.resize(full, (W, H))
        if frame0 is None:
            frame0 = frame.copy()
            if far_band == "auto":
                far_band = tracker.estimate_far_band(frame, full)
                print(f"[INFO] far band (4K tiles): {far_band or 'not needed'}")
            if far_band:
                tracker = VehicleTracker(model_name=model, conf_threshold=conf, imgsz=imgsz,
                                         far_band=tuple(far_band))
        if min_height is None:
            min_height = 8.0 if far_band else 16.0  # tiles find far cars 8-15 px tall
        if far_band:  # the tiled band follows the camera (drones tilt the lot out of a fixed band)
            from src.analytics.pipeline import FramePipeline
            tracker.far_band = FramePipeline.band_in_view(far_band, gmc.accumulated_H, H, W) or tracker.far_band
        tracks = tracker.track(frame, full_frame=full if far_band else None)
        gmc.update(frame, [v["bbox"] for v in tracks] if ground_gmc else None)
        Hk = gmc.accumulated_H
        if painted and raw % paint_every < stride:
            from tools.mapping.painted_bays import painted_rows
            added = 0
            for row in painted_rows(full, out_width=W):
                new_row = []
                for b in row:
                    b0 = to_frame0(b, Hk).astype(np.float32)
                    if not any(poly_overlap(b0, p) > 0.1 for p in base_polys + lined + new_row):
                        new_row.append(b0)
                if new_row:
                    lined_rows.append(new_row)
                    lined += new_row
                    added += len(new_row)
            print(f"[INFO] frame {raw}: {added} new bays from painted lines ({len(lined)} total)")
        for v in tracks:
            x1, y1, x2, y2 = v["bbox"]
            if y2 - y1 < min_height or v.get("mask") is None:
                continue
            if (x2 - x1) > 3.5 * (y2 - y1):  # far too long for a car seen at an angle (hedges, kerbs)
                continue
            gband = ground_band_polygon(np.array(v["mask"]), band)
            if gband is None:
                continue
            border = x1 < 3 or y1 < 3 or x2 > W - 3 or y2 > H - 3
            obs[v["id"]].append({"frame": idx, "g": np.array([(x1 + x2) / 2, y2]), "H": Hk.copy(),
                                 "band": gband, "border": border, "h": y2 - y1})
        idx += 1
    cap.release()
    if frame0 is None:
        raise ValueError(f"cannot read video {video}")
    print(f"[INFO] {idx} frames, {len(obs)} tracks")

    if lined_rows:  # drop painted rows no car came near (rooftop units, fences)
        from tools.mapping.painted_bays import rows_near_cars
        pts, ids = [], []
        for tid, o in obs.items():
            for ob in o[::3]:
                pts.append(to_frame0(ob["g"].reshape(1, 2), ob["H"])[0])
                ids.append(tid)
        keep = rows_near_cars(lined_rows, np.array(pts).reshape(-1, 2), np.array(ids))
        lined = [b for row, k in zip(lined_rows, keep) if k for b in row]
        print(f"[INFO] painted rows kept near cars: {sum(keep)}/{len(keep)} ({len(lined)} bays)")

    cands = []
    # Thresholds are in video frames; with a stride they cover the same time span.
    min_obs, lag = max(5, min_still // stride), max(5, 15 // stride)
    for tid, o in obs.items():
        if len(o) < min_obs:
            continue
        i, j = longest_run(still_flags(o, lag=lag, tol_frac=0.25))
        if j - i < min_obs:
            continue
        ob = o[(i + j) // 2]  # mid-window frame, never border-cut (still frames exclude those)
        cands.append((j - i, to_frame0(ob["band"], ob["H"])))
    print(f"[INFO] parked cars: {len(cands)}")

    # Longest-observed first; drop cars waiting in a driving lane and anything landing on a
    # base slot or an already-kept slot (partial overlap would make the car "straddle" both).
    kept = []
    for _, poly in sorted(cands, key=lambda c: -c[0]):
        c = tuple(float(v) for v in poly.mean(0))
        if any(cv2.pointPolygonTest(z, c, False) >= 0 for z in lanes):
            continue
        if any(poly_overlap(poly, p) > 0.1 for p in base_polys + lined + kept):
            continue
        kept.append(poly)
    kept = drop_oversized(kept, base_polys + lined)
    print(f"[INFO] new slots: {len(kept)} (on top of {len(base_polys)} existing, {len(lined)} painted)")

    empty = []
    if fill_gaps:
        from tools.mapping.auto_slots_from_detections import vegetation_mask
        veg = vegetation_mask(frame0)

        # True if a point is outside the frame or on vegetation, so no empty bay is added there.
        def on_grass(pt):
            x, y = int(round(pt[0])), int(round(pt[1]))
            return not (0 <= x < W and 0 <= y < H) or bool(veg[y, x])
        # Rows of car slots only (painted bays have their own geometry); new bays must not
        # land on a painted one either.
        empty = [p for p in fill_row_gaps(base_polys + kept, skip=on_grass)
                 if not any(poly_overlap(p, q) > 0.1 for q in lined)]
        print(f"[INFO] empty bays between parked cars: {len(empty)}")

    slots = [dict(s) for s in base["slots"]]
    lined.sort(key=lambda p: (round(p[:, 1].max() / 60), p[:, 0].mean()))
    for n, poly in enumerate(lined, 1):
        slots.append({"name": f"Slot_L{n}", "zone": "ZONE_P",
                      "polygon": np.round(poly).astype(int).tolist(), "max_dwell_minutes": max_dwell})
    kept.sort(key=lambda p: (round(p[:, 1].max() / 60), p[:, 0].mean()))  # rough row-major order
    for n, poly in enumerate(kept, 1):
        slots.append({"name": f"Slot_P{n}", "zone": "ZONE_P",
                      "polygon": np.round(poly).astype(int).tolist(), "max_dwell_minutes": max_dwell})
    empty.sort(key=lambda p: (round(p[:, 1].max() / 60), p[:, 0].mean()))
    for n, poly in enumerate(empty, 1):
        slots.append({"name": f"Slot_E{n}", "zone": "ZONE_P",
                      "polygon": np.round(poly).astype(int).tolist(), "max_dwell_minutes": max_dwell})
    for i, s in enumerate(slots, 1):
        s["id"] = i
    cfg = dict(base)
    cfg["slots"] = [{"id": s["id"], **{k: v for k, v in s.items() if k != "id"}} for s in slots]
    cfg["camera"] = "oblique"
    if far_band:
        cfg["far_band"] = list(far_band)
    else:
        cfg.pop("far_band", None)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    prev = frame0.copy()
    # Painted-line bays green, parked-car slots orange, gap-filled empty bays cyan, others white.
    colours = {"Slot_L": (0, 255, 0), "Slot_P": (0, 200, 255), "Slot_E": (255, 255, 0)}
    for s in cfg["slots"]:
        col = colours.get(str(s.get("name", ""))[:6], (255, 255, 255))
        cv2.polylines(prev, [np.array(s["polygon"], np.int32)], True, col, 1)
    prev_path = Path(out).with_suffix(".preview.jpg")
    cv2.imwrite(str(prev_path), prev)
    print(f"[DONE] {out}  ({len(cfg['slots'])} slots, preview: {prev_path})")
    return {"slots": len(cfg["slots"]), "new": len(kept), "painted": len(lined), "empty": len(empty),
            "frames": idx, "far_band": far_band, "preview": str(prev_path)}


# CLI entry point: parses arguments (incl. far band) and runs build() for an oblique-camera video.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--base", help="Existing config whose slots keep priority")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="yolov8n-seg.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--min-still", type=int, default=15, help="Frames a car must stay still")
    ap.add_argument("--min-height", type=float, default=None,
                    help="Ignore cars smaller than this (px; default 16, or 8 with 4K tiles)")
    ap.add_argument("--band", type=float, default=0.3, help="Ground band, fraction of mask height")
    ap.add_argument("--max-dwell", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=1280, help="YOLO input size (far rows need 1280)")
    ap.add_argument("--far-band", default="auto",
                    help='"auto" (from frame 0), "off", or "top,bottom" fractions of the frame height')
    ap.add_argument("--stride", type=int, default=1, help="Analyse every n-th frame (2 = twice as fast)")
    ap.add_argument("--ground-gmc", action="store_true",
                    help="Camera motion from features around the cars only (flying drones)")
    ap.add_argument("--no-fill-gaps", action="store_true", help="Do not add empty bays between parked cars")
    ap.add_argument("--no-painted", action="store_true", help="Do not trace bays from painted lines")
    args = ap.parse_args()
    fb = args.far_band if args.far_band in ("auto", "off") else tuple(float(v) for v in args.far_band.split(","))
    build(args.video, args.out, base=args.base, model=args.model, conf=args.conf, min_still=args.min_still,
          min_height=args.min_height, band=args.band, max_dwell=args.max_dwell, imgsz=args.imgsz, far_band=fb,
          stride=args.stride, ground_gmc=args.ground_gmc, fill_gaps=not args.no_fill_gaps,
          painted=not args.no_painted)


if __name__ == "__main__":
    main()
