"""
Evaluation metrics: slot occupancy (binary classification) and multi-object tracking.

Pure functions with no model or video dependency, so they are unit-tested directly
(tests/test_metrics.py) and shared by tools/evaluation/eval_occupancy.py and tools/evaluation/eval_tracking.py.

Tracking metrics follow the standard definitions:
  * CLEAR-MOT (Bernardin & Stiefelhagen, 2008): per frame, GT-prediction pairs matched in
    the previous frame are kept while their IoU stays above the threshold; the remaining
    objects are matched by Hungarian assignment on IoU. An ID switch is counted when a GT
    object is matched to a different prediction than the last time it was matched.
        MOTA = 1 - (FN + FP + IDSW) / num_gt
        MOTP = mean IoU of matched pairs (higher is better)
  * IDF1 (Ristani et al., 2016): one global one-to-one assignment between GT identities and
    predicted identities that maximises the number of frames where the two agree (IoU >=
    threshold).  IDF1 = 2 * IDTP / (num_gt + num_pred).
HOTA is not computed here; tools/evaluation/eval_tracking.py writes MOTChallenge-format files that
TrackEval (https://github.com/JonathonLuiten/TrackEval) reads directly if you need it.
"""

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

Box = Tuple[float, float, float, float]  # x1, y1, x2, y2


# --------------------------------------------------------------------------- occupancy

# Scores slot occupancy predictions against ground truth: confusion counts, accuracy, P/R/F1.
def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Confusion counts plus accuracy / precision / recall / F1, with "occupied" = positive."""
    t = np.asarray(y_true, dtype=bool)
    p = np.asarray(y_pred, dtype=bool)
    if t.shape != p.shape:
        raise ValueError(f"y_true and y_pred differ in length: {t.shape} vs {p.shape}")
    tp, tn = int((t & p).sum()), int((~t & ~p).sum())
    fp, fn = int((~t & p).sum()), int((t & ~p).sum())
    n = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": (tp + tn) / n if n else 0.0,
            "precision": precision, "recall": recall, "f1": f1}


# Compares per-frame occupied-slot counts to ground truth; returns mean/max absolute error and bias.
def count_errors(gt_counts: Sequence[int], pred_counts: Sequence[int]) -> Dict[str, float]:
    """Error on the number the dashboard shows: occupied slots per frame."""
    g = np.asarray(gt_counts, dtype=float)
    p = np.asarray(pred_counts, dtype=float)
    if not len(g):
        return {"mae": 0.0, "max_abs": 0.0, "bias": 0.0}
    d = p - g
    return {"mae": float(np.abs(d).mean()), "max_abs": float(np.abs(d).max()), "bias": float(d.mean())}


# --------------------------------------------------------------------------- tracking

# Computes the intersection-over-union of every box in one list against every box in another.
def iou_matrix(a: Sequence[Box], b: Sequence[Box]) -> np.ndarray:
    """Pairwise IoU between two lists of x1y1x2y2 boxes, shape (len(a), len(b))."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    A = np.asarray(a, dtype=float)[:, None, :]
    B = np.asarray(b, dtype=float)[None, :, :]
    iw = np.clip(np.minimum(A[..., 2], B[..., 2]) - np.maximum(A[..., 0], B[..., 0]), 0, None)
    ih = np.clip(np.minimum(A[..., 3], B[..., 3]) - np.maximum(A[..., 1], B[..., 1]), 0, None)
    inter = iw * ih
    area_a = (A[..., 2] - A[..., 0]) * (A[..., 3] - A[..., 1])
    area_b = (B[..., 2] - B[..., 0]) * (B[..., 3] - B[..., 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


# frame -> list of (track_id, box)
Tracks = Dict[int, List[Tuple[int, Box]]]


# Evaluates tracker output against GT tracks; returns MOTA, MOTP, IDF1, ID switches and P/R.
def mot_metrics(gt: Tracks, pred: Tracks, iou_threshold: float = 0.5,
                frames: Optional[Iterable[int]] = None) -> Dict[str, float]:
    """CLEAR-MOT + IDF1 over `frames` (default: every frame present in gt or pred)."""
    frames = sorted(set(gt) | set(pred)) if frames is None else sorted(frames)

    tp = fp = fn = idsw = 0
    iou_sum = 0.0
    last_match: Dict[int, int] = {}  # gt id -> pred id it was last matched to
    prev_pairs: Dict[int, int] = {}  # gt id -> pred id matched in the previous frame
    agree = defaultdict(int)          # (gt id, pred id) -> frames with IoU >= threshold
    gt_count: Dict[int, int] = defaultdict(int)
    pred_count: Dict[int, int] = defaultdict(int)
    num_gt = num_pred = 0

    for f in frames:
        g = gt.get(f, [])
        p = pred.get(f, [])
        num_gt += len(g)
        num_pred += len(p)
        g_ids = [i for i, _ in g]
        p_ids = [i for i, _ in p]
        for i in g_ids:
            gt_count[i] += 1
        for i in p_ids:
            pred_count[i] += 1
        iou = iou_matrix([b for _, b in g], [b for _, b in p])

        for gi, pi in zip(*np.nonzero(iou >= iou_threshold)):
            agree[(g_ids[gi], p_ids[pi])] += 1

        # 1) keep last frame's pairs that are still valid
        matched_g, matched_p, pairs = set(), set(), {}
        g_idx = {gid: k for k, gid in enumerate(g_ids)}
        p_idx = {pid: k for k, pid in enumerate(p_ids)}
        for gid, pid in prev_pairs.items():
            if gid in g_idx and pid in p_idx and iou[g_idx[gid], p_idx[pid]] >= iou_threshold:
                pairs[gid] = pid
                matched_g.add(g_idx[gid])
                matched_p.add(p_idx[pid])

        # 2) Hungarian on what is left
        rest_g = [k for k in range(len(g_ids)) if k not in matched_g]
        rest_p = [k for k in range(len(p_ids)) if k not in matched_p]
        if rest_g and rest_p:
            sub = iou[np.ix_(rest_g, rest_p)]
            rows, cols = linear_sum_assignment(-sub)
            for r, c in zip(rows, cols):
                if sub[r, c] >= iou_threshold:
                    pairs[g_ids[rest_g[r]]] = p_ids[rest_p[c]]

        for gid, pid in pairs.items():
            if gid in last_match and last_match[gid] != pid:
                idsw += 1
            last_match[gid] = pid
            iou_sum += iou[g_idx[gid], p_idx[pid]]
        tp += len(pairs)
        fn += len(g_ids) - len(pairs)
        fp += len(p_ids) - len(pairs)
        prev_pairs = pairs

    # IDF1: global identity assignment maximising agreeing frames.
    gt_list, pred_list = sorted(gt_count), sorted(pred_count)
    idtp = 0
    if gt_list and pred_list:
        gi = {g: k for k, g in enumerate(gt_list)}
        pi = {p: k for k, p in enumerate(pred_list)}
        m = np.zeros((len(gt_list), len(pred_list)))
        for (g, p), n in agree.items():
            m[gi[g], pi[p]] = n
        rows, cols = linear_sum_assignment(-m)
        idtp = int(m[rows, cols].sum())
    idf1 = 2 * idtp / (num_gt + num_pred) if num_gt + num_pred else 0.0

    return {
        "frames": len(frames), "num_gt": num_gt, "num_pred": num_pred,
        "gt_ids": len(gt_list), "pred_ids": len(pred_list),
        "tp": tp, "fp": fp, "fn": fn, "idsw": idsw,
        "mota": 1 - (fn + fp + idsw) / num_gt if num_gt else 0.0,
        "motp": iou_sum / tp if tp else 0.0,
        "idf1": idf1,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


# --------------------------------------------------------------------------- MOT files

# Loads a MOTChallenge text file into per-frame lists of (track id, corner box), skipping ignore rows.
def read_mot(path: str, scale: float = 1.0) -> Tracks:
    """Read a MOTChallenge file (frame,id,x,y,w,h,conf,...; frame is 1-based) into
    {0-based frame: [(id, x1y1x2y2)]}. Rows with conf == 0 are "ignore" rows in MOT GT
    and are skipped. `scale` multiplies every coordinate (e.g. 4K labels -> 720p)."""
    out: Tracks = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame, tid = int(float(parts[0])), int(float(parts[1]))
            x, y, w, h = (float(v) * scale for v in parts[2:6])
            if len(parts) > 6 and float(parts[6]) == 0:
                continue
            out[frame - 1].append((tid, (x, y, x + w, y + h)))
    return dict(out)


# Saves per-frame tracks as a MOTChallenge text file that CVAT and TrackEval can read.
def write_mot(path: str, tracks: Tracks, scale: float = 1.0) -> None:
    """Inverse of read_mot. Writes conf=1 and -1 for the 3D columns (MOT 1.1, what CVAT imports)."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        for frame in sorted(tracks):
            for tid, (x1, y1, x2, y2) in tracks[frame]:
                x, y, w, h = (v * scale for v in (x1, y1, x2 - x1, y2 - y1))
                f.write(f"{frame + 1},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1\n")
