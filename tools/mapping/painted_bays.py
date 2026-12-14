"""
Parking bays from the painted lines, so EMPTY bays are mapped too.

The auto slot maps start from parked cars, so a bay that stays empty all clip long has no slot.
Painted lots show their bays directly: each row is a "ladder" of short white separator lines,
parallel, of similar length and evenly spaced. A bay is the quad between two neighbouring
separators.

  1. paint mask: bright, unsaturated pixels brighter than their surroundings (top-hat)
  2. line segments (OpenCV LSD) on the native-resolution frame
  3. ladders: segments linked to side-by-side neighbours (similar angle and length, midpoints
     0.2-1.3 lengths apart across the line direction); groups of >= `min_rungs`
  4. bays between consecutive rungs; a gap of ~2 spacings (line hidden under a car) gives 2

Building edges and road markings rarely form an even ladder, which is what filters them out.
"""

from typing import List, Optional

import cv2
import numpy as np


# Masks bright, unsaturated paint with a top-hat filter and returns LSD line segments (x1, y1, x2, y2).
def paint_segments(frame: np.ndarray, tophat_px: int = 15, min_contrast: int = 40,
                   max_sat: int = 60) -> np.ndarray:
    """Line segments (x1, y1, x2, y2) of white paint in the frame's own pixels."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1]
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (tophat_px, tophat_px)))
    paint = ((th > min_contrast) & (sat < max_sat)).astype(np.uint8) * 255
    lines = cv2.createLineSegmentDetector().detect(paint)[0]
    return np.zeros((0, 4), np.float32) if lines is None else lines.reshape(-1, 4).astype(np.float32)


# Groups indices 0..n-1 into connected components given linked pairs; returns the list of groups.
def _union_find(n: int, pairs) -> List[List[int]]:
    parent = list(range(n))

    # Returns the root of a's component, halving the path as it walks up.
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


# Merges the two edge segments LSD finds for one painted line into a single centre-line segment.
def merge_twins(seg: np.ndarray, angle_tol_deg: float = 8.0) -> np.ndarray:
    """LSD traces BOTH edges of a painted line: merge parallel segments lying side by side
    closer than 15 % of their length into their centre line."""
    if len(seg) < 2:
        return seg
    L = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    mid = (seg[:, :2] + seg[:, 2:]) / 2
    ang = np.arctan2(seg[:, 3] - seg[:, 1], seg[:, 2] - seg[:, 0])
    u = np.stack([np.cos(ang), np.sin(ang)], 1)
    dang = np.abs(((ang[:, None] - ang[None]) + np.pi / 2) % np.pi - np.pi / 2)
    dv = mid[None] - mid[:, None]
    along = np.abs((dv * u[:, None]).sum(2))
    across = np.sqrt(np.maximum((dv ** 2).sum(2) - along ** 2, 0))
    Lm = np.minimum(L[:, None], L[None])
    twin = (dang < np.radians(angle_tol_deg)) & (across < 0.15 * Lm) & (along < 0.35 * Lm)
    np.fill_diagonal(twin, False)
    out = []
    for g in _union_find(len(seg), zip(*np.nonzero(np.triu(twin)))):
        s = seg[g].copy()
        flip = ((s[:, 2:] - s[:, :2]) @ (s[0, 2:] - s[0, :2])) < 0
        s[flip] = s[flip][:, [2, 3, 0, 1]]
        out.append(s.mean(0))
    return np.array(out, np.float32)


# Links parallel, similar-length, side-by-side separators into ladders; returns one ordered rung array per row.
def ladders(seg: np.ndarray, min_len: float, max_len: float, angle_tol_deg: float = 8.0,
            min_rungs: int = 4, max_skew: float = 1.2) -> List[np.ndarray]:
    """Groups of separator segments (each group = one row of bays), rungs in row order."""
    L = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    seg = merge_twins(seg[(L >= min_len) & (L <= max_len)])
    if len(seg) < min_rungs:
        return []
    L = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    mid = (seg[:, :2] + seg[:, 2:]) / 2
    ang = np.arctan2(seg[:, 3] - seg[:, 1], seg[:, 2] - seg[:, 0])
    u = np.stack([np.cos(ang), np.sin(ang)], 1)  # along each segment
    dang = np.abs(((ang[:, None] - ang[None]) + np.pi / 2) % np.pi - np.pi / 2)
    ratio = L[:, None] / L[None]
    dv = mid[None] - mid[:, None]                 # i -> j
    dist = np.linalg.norm(dv, axis=2)
    along = np.abs((dv * u[:, None]).sum(2))      # displacement along segment i
    across = np.sqrt(np.maximum(dist ** 2 - along ** 2, 0))
    Lm = np.minimum(L[:, None], L[None])
    ok = ((dang < np.radians(angle_tol_deg)) & (ratio > 0.6) & (ratio < 1 / 0.6) &
          (across > 0.15 * Lm) & (across < 1.3 * Lm) & (along < max_skew * Lm))
    np.fill_diagonal(ok, False)
    # Keep only each segment's nearest side neighbours (one per side): stops two rows that
    # face each other from merging through the long rungs.
    pairs = set()
    for i in range(len(seg)):
        js = np.where(ok[i])[0]
        if not len(js):
            continue
        perp = np.array([-u[i, 1], u[i, 0]])
        side = dv[i, js] @ perp
        for sel in (side > 0, side < 0):
            if sel.any():
                j = js[sel][dist[i, js[sel]].argmin()]
                pairs.add((min(i, j), max(i, j)))
    out = []
    for g in _union_find(len(seg), pairs):
        for row in straight_rows(mid, L, np.array(g), min_rungs):
            s, m = seg[row], mid[row]
            axis = np.linalg.svd(m - m.mean(0))[2][0]  # row direction
            out.append(s[np.argsort((m - m.mean(0)) @ axis)])
    return out


# Splits a linked rung group into collinear rows by repeated RANSAC line fits over the rung midpoints.
def straight_rows(mid: np.ndarray, L: np.ndarray, idx: np.ndarray, min_rungs: int,
                  tol: float = 0.2) -> List[np.ndarray]:
    """Split a linked group into rows whose rung midpoints lie on one straight line (a row of
    bays stays straight under perspective). Two facing rows, or a row and a stray line, can be
    linked when rungs are allowed to be skewed (rows seen at an angle); fitting lines one at a
    time (RANSAC over midpoint pairs, inliers within `tol` rung lengths) separates them."""
    rows, left = [], idx.copy()
    while len(left) >= min_rungs:
        m = mid[left]
        tol_px = tol * np.median(L[left])
        best = None
        n = len(left)
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n)] if n <= 40 else \
            [tuple(np.random.default_rng(len(rows)).choice(n, 2, replace=False)) for _ in range(800)]
        for a, b in pairs:
            d = m[b] - m[a]
            nd = np.hypot(*d)
            if nd < 1e-6:
                continue
            res = np.abs((m - m[a]) @ np.array([-d[1], d[0]]) / nd)
            inl = res < tol_px
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < min_rungs:
            break
        rows += _split_gaps(left[best], mid, L)
        left = left[~best]
    return [r for r in rows if len(r) >= min_rungs]


# Orders a row's rungs along its axis and cuts it wherever a gap exceeds max_gap rung lengths (an aisle).
def _split_gaps(row: np.ndarray, mid: np.ndarray, L: np.ndarray, max_gap: float = 4.0) -> List[np.ndarray]:
    """Cut the row where a gap is wider than `max_gap` rung lengths (two separate rows can be
    collinear across an aisle)."""
    m = mid[row]
    axis = np.linalg.svd(m - m.mean(0))[2][0]
    order = np.argsort((m - m.mean(0)) @ axis)
    row, m = row[order], m[order]
    gaps = np.linalg.norm(np.diff(m, axis=0), axis=1)
    cuts = np.where(gaps > max_gap * np.median(L[row]))[0]
    return np.split(row, cuts + 1)


# Turns a ladder into bay quads between consecutive rungs, splitting double gaps (hidden lines) into 2-3 bays.
def bays_from_ladder(rungs: np.ndarray, max_split: int = 3, spacing_cv: float = 0.45) -> List[np.ndarray]:
    """Quads between consecutive rungs. Rung endpoints are put in a common order first."""
    if len(rungs) < 2:
        return []
    d0 = rungs[0, 2:] - rungs[0, :2]
    r = rungs.copy()
    flip = ((r[:, 2:] - r[:, :2]) @ d0) < 0
    r[flip] = r[flip][:, [2, 3, 0, 1]]
    mid = (r[:, :2] + r[:, 2:]) / 2
    gaps = np.linalg.norm(np.diff(mid, axis=0), axis=1)
    if not len(gaps):
        return []
    # Typical spacing: robust low median (gaps over hidden lines are multiples of it).
    base = np.median(gaps[gaps <= 1.5 * np.median(gaps)]) if (gaps <= 1.5 * np.median(gaps)).any() else np.median(gaps)
    single = gaps[(gaps > 0.6 * base) & (gaps < 1.4 * base)]
    if len(single) < 2 or single.std() / single.mean() > spacing_cv:
        return []
    out = []
    for k, g in enumerate(gaps):
        n = int(round(g / base))
        if n < 1 or n > max_split or abs(g / base - n) > 0.35:
            continue
        a1, a2, b1, b2 = r[k, :2], r[k, 2:], r[k + 1, :2], r[k + 1, 2:]
        for m in range(n):
            t0, t1 = m / n, (m + 1) / n
            p1, p2 = a1 + (b1 - a1) * t0, a2 + (b2 - a2) * t0
            q1, q2 = a1 + (b1 - a1) * t1, a2 + (b2 - a2) * t1
            quad = np.array([p1, p2, q2, q1], np.float32)
            if cv2.isContourConvex(quad.reshape(-1, 1, 2)):  # crossed rungs give a bow-tie
                out.append(quad)
    return out


# Returns every painted bay quad in the frame as one flat list (painted_rows flattened).
def painted_bays(frame: np.ndarray, out_width: int = 1280, **kw) -> List[np.ndarray]:
    """Bay quads in `out_width` pixel coordinates (the pipeline frame), all rows together."""
    return [b for row in painted_rows(frame, out_width, **kw) for b in row]


# Full pipeline: paint segments -> ladders -> bay quads on asphalt, returned per row in out_width coordinates.
def painted_rows(frame: np.ndarray, out_width: int = 1280, min_len_frac: float = 0.006,
                 max_len_frac: float = 0.08, region: Optional[np.ndarray] = None,
                 max_skew: float = 1.2) -> List[List[np.ndarray]]:
    """Rows of bay quads in `out_width` pixel coordinates (the pipeline frame).

    Separator length limits are fractions of the frame width (resolution independent).
    max_skew: how far (in line lengths) the next separator may sit along the line direction;
    rows seen at an angle run diagonally to their separators, up to ~1 line length per bay.
    region: optional boolean mask (frame pixels) where bays may lie, e.g. below the horizon."""
    W = frame.shape[1]
    seg = paint_segments(frame)
    if region is not None and len(seg):
        mid = ((seg[:, :2] + seg[:, 2:]) / 2).astype(int)
        h, w = region.shape
        inside = region[np.clip(mid[:, 1], 0, h - 1), np.clip(mid[:, 0], 0, w - 1)]
        seg = seg[inside]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    s = out_width / W
    rows = []
    for lad in ladders(seg, min_len_frac * W, max_len_frac * W, max_skew=max_skew):
        row = bays_from_ladder(lad)
        if row and on_asphalt(gray, row):
            rows.append([b * s for b in row])
    return rows


# Returns a keep flag per row: True if enough distinct car tracks came close to its bays.
def rows_near_cars(rows: List[List[np.ndarray]], car_points: np.ndarray, car_ids: np.ndarray,
                   min_cars: int = 3, reach: float = 1.0) -> List[bool]:
    """Keep a row only where cars were seen: at least `min_cars` different tracks put a ground
    point within `reach` bay lengths of one of its bays. Rows of rooftop units, solar panels
    or fences look like painted ladders but no car ever drives or parks next to them."""
    keep = []
    for row in rows:
        ids = set()
        for b in row:
            if not len(car_points):
                break
            sides = np.linalg.norm(np.diff(np.vstack([b, b[:1]]), axis=0), axis=1)
            r = reach * sides.max()
            near = np.linalg.norm(car_points - b.mean(0), axis=1) < r + sides.max() / 2
            ids.update(car_ids[near].tolist())
            if len(ids) >= min_cars:
                break
        keep.append(len(ids) >= min_cars)
    return keep


# True if the median brightness inside the row's bays is dark enough to be asphalt (not a roof or pavement).
def on_asphalt(gray: np.ndarray, row: List[np.ndarray], max_median: int = 165) -> bool:
    """A row of bays lies on asphalt (dark grey), not on a light roof or a pavement: the
    median brightness of its bays (paint and parked cars included) stays low."""
    meds = []
    for b in row:
        m = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(m, [b.astype(np.int32)], 1)
        px = gray[m.astype(bool)]
        if len(px):
            meds.append(np.median(px))
    return bool(meds) and float(np.median(meds)) <= max_median
