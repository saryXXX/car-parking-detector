"""
YOLOv8 + ByteTrack Vehicle Tracking Pipeline
Extracts persistent vehicle track IDs, bounding boxes, and ground contact points.

When given a YOLO segmentation checkpoint (e.g. yolov8n-seg.pt), also extracts each
vehicle's pixel mask polygon -- this lets SpatialEngine compute true footprint overlap
against a slot polygon instead of approximating from the bounding box, which matters
most on oblique/angled cameras where a car's bbox includes empty background corners
that don't belong to the vehicle at all.

Far-band tiling (`far_band`, oblique cameras): the pipeline works on 1280x720 frames, where
cars in the far rows of a wide view are ~20x15 px and the detector misses them (measured on
the commercial lot: 92 of 115 missed occupied slots had no detection at all). Given the
original high-resolution frame, the same model also runs on native-resolution tiles across a
horizontal band of the image; small cars found there that the full-frame pass missed are
added, and all detections go through one ByteTrack so every car keeps a single ID.
"""

from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np


# Traces each segmentation mask's contour from a device-side crop; returns one polygon per mask.
def mask_polygons(masks) -> List[np.ndarray]:
    """Same output as Ultralytics' `masks.xy`, without its two big costs.

    `masks.xy` copies the whole (N, H, W) mask stack to the CPU (~66 MB for 70 cars at
    imgsz 1280) and traces contours on N full-size images. Here each mask's extent is found
    on the device, only that crop (+1 px of zeros) is copied, and it is traced with an offset.
    Contour tracing is translation-invariant, so the points are identical.
    """
    from ultralytics.data.converter import merge_multi_segment
    from ultralytics.utils import ops

    data = masks.data
    if data.shape[0] == 0:
        return []
    H, W = data.shape[1:]
    nz = data > 0
    rows = nz.any(dim=2).cpu().numpy()  # (N, H): small transfers
    cols = nz.any(dim=1).cpu().numpy()  # (N, W)
    import torch

    boxes = []
    for i in range(data.shape[0]):
        ys, xs = np.flatnonzero(rows[i]), np.flatnonzero(cols[i])
        if not len(ys):
            boxes.append(None)
            continue
        boxes.append((max(0, ys[0] - 1), min(H, ys[-1] + 2), max(0, xs[0] - 1), min(W, xs[-1] + 2)))
    # All crops gathered on the device and copied in ONE transfer (one small copy per mask
    # forces a device sync each time, ~70 per frame).
    pieces = [nz[i, y0:y1, x0:x1].reshape(-1) for i, b in enumerate(boxes) if b for y0, y1, x0, x1 in [b]]
    flat = torch.cat(pieces).byte().cpu().numpy() if pieces else np.zeros(0, np.uint8)

    out, pos = [], 0
    for b in boxes:
        if b is None:
            out.append(np.zeros((0, 2), np.float32))
            continue
        y0, y1, x0, x1 = b
        n = (y1 - y0) * (x1 - x0)
        crop = flat[pos:pos + n].reshape(y1 - y0, x1 - x0)
        pos += n
        c = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(int(x0), int(y0)))[0]
        if not c:
            seg = np.zeros((0, 2))
        elif len(c) > 1:  # masks2segments(strategy="all"): merge every contour
            seg = np.concatenate(merge_multi_segment([x.reshape(-1, 2) for x in c]))
        else:
            seg = c[0].reshape(-1, 2)
        out.append(ops.scale_coords((H, W), seg.astype("float32"), masks.orig_shape, normalize=False))
    return out


class VehicleTracker:
    # COCO dataset default fallback class indices for road vehicles
    DEFAULT_VEHICLE_CLASSES = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck"
    }

    # Stores model/tracker settings and the aerial and far-band tiling options; models load lazily.
    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        tracker_type: str = "bytetrack.yaml",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.5,
        aerial: bool = False,
        fps: float = 30.0,
        imgsz: int = 640,
        far_band: Optional[Sequence[float]] = None,
        tile_px: int = 640,
        max_far_px: float = 90.0,
    ):
        self.model_name = model_name
        # Inference size. 640 on a 1280 frame halves every car; far rows of a wide oblique
        # view (30-40 px cars) then drop below what the detector can see.
        self.imgsz = imgsz
        self.tracker_type = tracker_type
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.model = None
        self.active_vehicle_classes = {}
        # Aerial mode: tiled detection (src/detection/aerial_detector.py) + standalone ByteTrack.
        # Needed for top-down drone footage, where full-frame YOLO finds almost no cars.
        self.aerial = aerial
        self.fps = fps
        self._aerial_detector = None
        self._byte_tracker = None
        # Far-band tiling: (top, bottom) of the band as fractions of the frame height,
        # native-resolution tile size, and the largest car (long side, pipeline pixels) a
        # tile may add -- anything bigger is the full-frame pass's job.
        self.far_band: Optional[Tuple[float, float]] = tuple(far_band) if far_band else None
        self.tile_px = tile_px
        self.max_far_px = max_far_px
        self._tile_model = None
        self._tile_classes: Dict[int, str] = {}

    # Creates the tiled aerial detector and a standalone ByteTrack tuned for low-score top-down cars.
    def _load_aerial(self):
        if self._aerial_detector is None:
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.utils import IterableSimpleNamespace, YAML
            from ultralytics.utils.checks import check_yaml
            from src.detection.aerial_detector import AerialVehicleDetector

            print(f"[INFO] Mode aerien (tuiles) : {self.model_name}")
            self._aerial_detector = AerialVehicleDetector(self.model_name)
            cfg = IterableSimpleNamespace(**YAML.load(check_yaml(self.tracker_type)))
            cfg.track_buffer = max(cfg.track_buffer, int(self.fps * 2))  # frames: keep IDs through ~2 s of misses
            # Tiled COCO detections of top-down cars score low (0.05-0.4); default 0.25 gates
            # would never start a track for most of them.
            if not self._aerial_detector.aerial_trained:
                cfg.track_high_thresh, cfg.track_low_thresh, cfg.new_track_thresh = 0.1, 0.05, 0.1
            cfg.fuse_score = False  # IoU*score would sink low-score parked cars below the match gate
            self._byte_tracker = BYTETracker(cfg)

    # Detects cars with the aerial tiled detector and tracks them with ByteTrack; returns track dicts.
    def _track_aerial(self, frame: np.ndarray) -> List[Dict]:
        from ultralytics.engine.results import Boxes

        self._load_aerial()
        boxes, scores = self._aerial_detector(frame)
        data = np.zeros((len(boxes), 6), np.float32)
        if len(boxes):
            data[:, :4], data[:, 4] = boxes, scores
        tracks = self._byte_tracker.update(Boxes(data, frame.shape[:2]), frame)
        return [
            {"id": int(t[4]), "bbox": tuple(map(float, t[:4])), "conf": float(t[5]),
             "cls_name": "car", "mask": None}
            for t in tracks
        ]

    # Loads the cached "track" YOLO model on first use and resolves which classes are vehicles.
    def load_model(self):
        """Lazy load of the YOLO model and dynamic vehicle class detection."""
        if self.model is None:
            from src.detection.model_cache import get_yolo
            print(f"[INFO] Chargement du modele YOLO : {self.model_name}...")
            # Cached per process: weights are loaded (and the GPU warmed up) once, not per run.
            self.model = get_yolo(self.model_name, "track")
            
            # Résolution dynamique intelligente des classes selon le modèle chargé.
            # Vehicle classes only -- "occupied_slot"/"occupied" are slot-state labels from
            # specialized classifiers (see src/slots/slot_classifier.py), not individual vehicles.
            # Treating them as trackable vehicles produced giant per-row boxes that spanned
            # multiple slot polygons at once, which looked like (but wasn't) straddle-parking.
            self.active_vehicle_classes = self.vehicle_classes(self.model.names)
            print(f"[INFO] Modele YOLO charge. Classes actives suivies : {self.active_vehicle_classes}")

    # Returns {class id: name} for vehicle labels in a model, or all classes if none match.
    @staticmethod
    def vehicle_classes(names: Dict) -> Dict[int, str]:
        """Class ids of road vehicles in a model's label map (all classes for a custom model
        without any vehicle label)."""
        target_keywords = {"car", "motorcycle", "bus", "truck", "van", "vehicle", "automobile"}
        found = {}
        for cid, cname in names.items():
            name_clean = str(cname).lower().strip()
            tokens = name_clean.replace("-", " ").replace("_", " ").split()
            if any(kw in tokens for kw in target_keywords) or name_clean in target_keywords:
                found[int(cid)] = str(cname)
        # Modèle custom : on suit toutes les classes disponibles
        return found or {int(k): str(v) for k, v in names.items()}

    # ------------------------------------------------------------------ far-band tiling
    # Loads the "detect" YOLO model, its vehicle classes and our own ByteTrack for far-band tiling.
    def _load_tiled(self):
        if self._tile_model is None:
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.utils import IterableSimpleNamespace, YAML
            from ultralytics.utils.checks import check_yaml
            from src.detection.model_cache import get_yolo

            print(f"[INFO] Detection plein cadre + tuiles haute resolution (bande {self.far_band}) : {self.model_name}")
            # "detect" role: plain predictions, tracked by our own ByteTrack below with the
            # same settings model.track() uses.
            self._tile_model = get_yolo(self.model_name, "detect")
            self._tile_classes = self.vehicle_classes(self._tile_model.names)
            self.active_vehicle_classes = self._tile_classes
            cfg = IterableSimpleNamespace(**YAML.load(check_yaml(self.tracker_type)))
            self._byte_tracker = BYTETracker(cfg)  # same construction as model.track()

    # Converts one YOLO result to boxes, scores, classes and mask polygons in pipeline pixels.
    @staticmethod
    def _result_arrays(r, offset=(0.0, 0.0), scale: float = 1.0):
        """(boxes xyxy, conf, cls, mask polygons) of one Ultralytics result, mapped to
        pipeline pixels: (p + offset) * scale."""
        n = len(r.boxes)
        if not n:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32), []
        ox, oy = offset
        boxes = (r.boxes.xyxy.cpu().numpy() + [ox, oy, ox, oy]) * scale
        masks = [None] * n
        if getattr(r, "masks", None) is not None:
            full_frame = offset == (0.0, 0.0) and scale == 1.0
            polys = mask_polygons(r.masks) if full_frame else r.masks.xy
            masks = [((np.asarray(p) + [ox, oy]) * scale) if len(p) >= 3 else None for p in polys]
        return (boxes.astype(np.float32), r.boxes.conf.cpu().numpy().astype(np.float32),
                r.boxes.cls.cpu().numpy().astype(np.float32), masks)

    # Returns top-left corners of overlapping native-resolution tiles that cover the far band.
    def far_tiles(self, full_shape) -> List[Tuple[int, int]]:
        """Top-left corners of the native-resolution tiles covering the far band."""
        H, W = full_shape[:2]
        t = min(self.tile_px, H, W)
        step = max(1, int(t * 0.8))  # 20 % overlap: a car cut by one tile is whole in the next
        y0 = min(max(0, int(self.far_band[0] * H)), H - t)
        y1 = min(H, max(y0 + t, int(self.far_band[1] * H)))
        ys = sorted(set(list(range(y0, max(y0 + 1, y1 - t), step)) + [y1 - t]))
        xs = sorted(set(list(range(0, max(1, W - t), step)) + [W - t]))
        return [(x, y) for y in ys for x in xs]

    # Runs YOLO on far-band tiles, drops edge-cut and oversized cars, NMS-merges them in pipeline pixels.
    def _detect_far(self, full: np.ndarray, scale: float, common: Dict):
        """Small cars on native-resolution far-band tiles, in pipeline pixels."""
        import torch
        import torchvision

        H, W = full.shape[:2]
        t = min(self.tile_px, H, W)
        corners = self.far_tiles(full.shape)
        results = self._tile_model([full[y:y + t, x:x + t] for x, y in corners], imgsz=t, **common)
        tb, ts, tc, tm = [], [], [], []
        edge = 2.0
        for (x, y), r in zip(corners, results):
            b, sc, c, m = self._result_arrays(r, offset=(x, y), scale=scale)
            if not len(b):
                continue
            # Drop cars cut by a tile edge (unless it is the frame edge): the overlapping
            # tile, or the full-frame pass, sees them whole.
            nb = b / scale
            cut = (((nb[:, 0] <= x + edge) & (x > 0)) | ((nb[:, 2] >= x + t - edge) & (x + t < W)) |
                   ((nb[:, 1] <= y + edge) & (y > 0)) | ((nb[:, 3] >= y + t - edge) & (y + t < H)))
            small = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) <= self.max_far_px
            keep = ~cut & small
            tb.append(b[keep])
            ts.append(sc[keep])
            tc.append(c[keep])
            tm.extend(mm for mm, k in zip(m, keep) if k)
        if not tb or not sum(len(b) for b in tb):
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32), []
        tb, ts, tc = np.concatenate(tb), np.concatenate(ts), np.concatenate(tc)
        k = torchvision.ops.nms(torch.from_numpy(tb), torch.from_numpy(ts), 0.5).numpy()  # tile overlaps
        return tb[k], ts[k], tc[k], [tm[i] for i in k]

    # Returns a boolean mask of tile boxes that don't overlap any full-frame detection.
    @staticmethod
    def new_far_detections(tb: np.ndarray, fb: np.ndarray) -> np.ndarray:
        """Mask of tile boxes NOT already found by the full-frame pass (IoU > 0.3, or the
        tile box centre lies inside a full-frame box)."""
        if not len(tb) or not len(fb):
            return np.ones(len(tb), bool)
        ix1 = np.maximum(tb[:, None, 0], fb[None, :, 0])
        iy1 = np.maximum(tb[:, None, 1], fb[None, :, 1])
        ix2 = np.minimum(tb[:, None, 2], fb[None, :, 2])
        iy2 = np.minimum(tb[:, None, 3], fb[None, :, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        iou = inter / (area(tb)[:, None] + area(fb)[None, :] - inter + 1e-9)
        cx, cy = (tb[:, 0] + tb[:, 2]) / 2, (tb[:, 1] + tb[:, 3]) / 2
        inside = ((cx[:, None] >= fb[None, :, 0]) & (cx[:, None] <= fb[None, :, 2]) &
                  (cy[:, None] >= fb[None, :, 1]) & (cy[:, None] <= fb[None, :, 3]))
        return ~((iou > 0.3) | inside).any(axis=1)

    # Tiles the whole native frame once and returns the (top, bottom) band where tiles add cars, or None.
    def estimate_far_band(self, frame: np.ndarray, full: np.ndarray, min_new: int = 8,
                          pad: float = 0.03) -> Optional[Tuple[float, float]]:
        """Pick the far band for a new camera from one frame: tile the WHOLE native frame and
        keep the rows where tiles find cars the pipeline-size pass misses. None when the
        source is not larger than the pipeline frame or tiles add fewer than `min_new` cars."""
        if full is None or full.shape[1] <= frame.shape[1]:
            return None
        saved, self.far_band = self.far_band, (0.0, 1.0)
        try:
            self._load_tiled()
            common = dict(conf=self.conf_threshold, iou=self.iou_threshold,
                          classes=list(self._tile_classes), verbose=False)
            fb = self._result_arrays(self._tile_model(frame, imgsz=self.imgsz, **common)[0])[0]
            tb = self._detect_far(full, frame.shape[1] / full.shape[1], common)[0]
        finally:
            self.far_band = saved
        tb = tb[self.new_far_detections(tb, fb)]
        if len(tb) < min_new:
            return None
        h = frame.shape[0]
        lo, hi = np.percentile(tb[:, 1], 5) / h, np.percentile(tb[:, 3], 95) / h
        return (round(max(0.0, float(lo) - pad), 3), round(min(1.0, float(hi) + pad), 3))

    # Merges full-frame and new far-band tile detections, tracks them with one ByteTrack, returns tracks.
    def _track_tiled(self, frame: np.ndarray, full: np.ndarray) -> List[Dict]:
        from ultralytics.engine.results import Boxes

        self._load_tiled()
        common = dict(conf=self.conf_threshold, iou=self.iou_threshold, classes=list(self._tile_classes),
                      verbose=False)
        fb, fs, fc, fm = self._result_arrays(self._tile_model(frame, imgsz=self.imgsz, **common)[0])
        tb, ts, tc, tm = self._detect_far(full, frame.shape[1] / full.shape[1], common)
        new = self.new_far_detections(tb, fb)
        tb, ts, tc, tm = tb[new], ts[new], tc[new], [m for m, k in zip(tm, new) if k]

        boxes = np.concatenate([fb, tb])
        data = np.zeros((len(boxes), 6), np.float32)
        if len(boxes):
            data[:, :4], data[:, 4], data[:, 5] = boxes, np.concatenate([fs, ts]), np.concatenate([fc, tc])
        masks = list(fm) + list(tm)
        tracks = self._byte_tracker.update(Boxes(data, frame.shape[:2]), frame)
        out = []
        for row in tracks:  # x1, y1, x2, y2, id, score, cls, detection index
            idx = int(row[-1])
            mask = masks[idx] if 0 <= idx < len(masks) else None
            out.append({"id": int(row[4]), "bbox": tuple(map(float, row[:4])), "conf": float(row[5]),
                        "cls_name": self._tile_classes.get(int(row[6]), "vehicle"),
                        "mask": mask.tolist() if mask is not None and len(mask) >= 3 else None,
                        "far_tile": idx >= len(fb)})
        return out

    # ------------------------------------------------------------------ ghost tracks
    GHOST_MAX_AGE_S = 0.5     # a track younger than this ...
    GHOST_CONTAINMENT = 0.6   # ... with this share of its box inside an established track is a ghost

    # Returns the fraction of the inner box's area that lies inside the outer box.
    @staticmethod
    def containment(inner: Sequence[float], outer: Sequence[float]) -> float:
        """Share of box `inner` lying inside box `outer`."""
        iw = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
        ih = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
        area = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
        return iw * ih / area

    # Ages tracks and drops young tracks mostly contained in an established one (partial-car ghosts).
    def _drop_ghosts(self, tracks: List[Dict]) -> List[Dict]:
        """Hide brand-new tracks sitting inside an established one.

        A second, partial detection over a parked car (roof, half the body) starts a new
        track that lives 1-3 frames. Measured on both demo videos: every parked bay whose
        car "changed ID" kept its real ID throughout; these ghosts briefly took the bay
        over, and a ghost overlapping its own car also looks like a collision. A real car
        arriving behind a parked one is only held back until it is GHOST_MAX_AGE_S old."""
        ages = getattr(self, "_track_age", None)
        if ages is None:
            ages = self._track_age = {}
        for t in tracks:
            ages[t["id"]] = ages.get(t["id"], 0) + 1
        young = max(2, int(round(self.GHOST_MAX_AGE_S * self.fps)))
        established = [t for t in tracks if ages[t["id"]] >= young]
        kept = [t for t in tracks if ages[t["id"]] >= young or not any(
            self.containment(t["bbox"], o["bbox"]) >= self.GHOST_CONTAINMENT for o in established)]
        if len(ages) > 5000:  # long live streams: forget tracks no longer present
            live = {t["id"] for t in tracks}
            self._track_age = {k: v for k, v in ages.items() if k in live}
        return kept

    # Public entry point: tracks vehicles in a frame and filters out ghost tracks.
    def track(self, frame: np.ndarray, full_frame: Optional[np.ndarray] = None) -> List[Dict]:
        """Tracked vehicles in this frame (see _track_raw), without ghost tracks."""
        return self._drop_ghosts(self._track_raw(frame, full_frame))

    # Routes to aerial, far-band tiled, or plain YOLO model.track() tracking; returns vehicle dicts.
    def _track_raw(self, frame: np.ndarray, full_frame: Optional[np.ndarray] = None) -> List[Dict]:
        """
        Runs YOLO + ByteTrack on a single video frame.
        
        Returns:
            List of detected vehicles:
            [
                {
                    "id": int,
                    "bbox": (x1, y1, x2, y2),
                    "conf": float,
                    "cls_name": str
                },
                ...
            ]
        """
        if self.aerial:
            return self._track_aerial(frame)
        # Far-band tiling only pays off when the original frame is larger than the pipeline's.
        if self.far_band and full_frame is not None and full_frame.shape[1] > frame.shape[1]:
            return self._track_tiled(frame, full_frame)
        self.load_model()

        # Classes ciblées
        classes_filter = list(self.active_vehicle_classes.keys()) if self.active_vehicle_classes else None

        # Run tracking inference
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_type,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=classes_filter,
            imgsz=self.imgsz,
            verbose=False
        )

        tracked_vehicles = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            masks = getattr(results[0], "masks", None)
            mask_polys = mask_polygons(masks) if masks is not None else None  # one (N,2) array per detection, original-frame coords

            if boxes is not None and boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
                xyxy_coords = boxes.xyxy.cpu().tolist()
                confs = boxes.conf.cpu().tolist()
                cls_indices = boxes.cls.int().cpu().tolist()

                for i, (tid, bbox, conf, cls_idx) in enumerate(zip(track_ids, xyxy_coords, confs, cls_indices)):
                    cls_name = self.active_vehicle_classes.get(cls_idx, "vehicle")
                    entry = {
                        "id": int(tid),
                        "bbox": tuple(map(float, bbox)),
                        "conf": float(conf),
                        "cls_name": cls_name,
                        "mask": None,
                    }
                    if mask_polys is not None and i < len(mask_polys) and len(mask_polys[i]) >= 3:
                        entry["mask"] = mask_polys[i].tolist()
                    tracked_vehicles.append(entry)

        return tracked_vehicles

