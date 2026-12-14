import pytest

from src.analytics.metrics import binary_metrics, count_errors, iou_matrix, mot_metrics, read_mot, write_mot


def box(x, y, w=10, h=10):
    return (x, y, x + w, y + h)


# ----------------------------------------------------------------- occupancy

def test_binary_metrics_counts_and_scores():
    m = binary_metrics([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (2, 1, 1, 1)
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)


def test_binary_metrics_handles_no_positives():
    m = binary_metrics([0, 0], [0, 0])
    assert m["accuracy"] == 1.0 and m["precision"] == 0.0 and m["f1"] == 0.0


def test_binary_metrics_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        binary_metrics([1, 0], [1])


def test_count_errors_sign_means_overcount():
    e = count_errors([10, 10], [12, 9])
    assert e["mae"] == pytest.approx(1.5)
    assert e["bias"] == pytest.approx(0.5)
    assert e["max_abs"] == 2


# ----------------------------------------------------------------- IoU

def test_iou_matrix_values():
    iou = iou_matrix([box(0, 0), box(100, 100)], [box(0, 0), box(5, 0)])
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(50 / 150)  # half overlap
    assert iou[1, 0] == 0.0
    assert iou_matrix([], [box(0, 0)]).shape == (0, 1)


# ----------------------------------------------------------------- MOT

def straight_track(tid, n, x0=0, y=0, step=2):
    return {f: (tid, box(x0 + step * f, y)) for f in range(n)}


def as_tracks(*tracks):
    out = {}
    for t in tracks:
        for f, item in t.items():
            out.setdefault(f, []).append(item)
    return out


def test_perfect_tracking_scores_one():
    gt = as_tracks(straight_track(1, 10), straight_track(2, 10, y=50))
    pred = as_tracks(straight_track(7, 10), straight_track(8, 10, y=50))  # ids may differ
    m = mot_metrics(gt, pred)
    assert m["mota"] == pytest.approx(1.0)
    assert m["idf1"] == pytest.approx(1.0)
    assert m["motp"] == pytest.approx(1.0)
    assert m["idsw"] == m["fp"] == m["fn"] == 0


def test_id_switch_is_counted_once_and_lowers_idf1():
    gt = as_tracks(straight_track(1, 10))
    # Same box, but the tracker changes its id halfway.
    pred = {f: [(5 if f < 5 else 6, b)] for f, (_, b) in straight_track(1, 10).items()}
    m = mot_metrics(gt, pred)
    assert m["idsw"] == 1
    assert m["mota"] == pytest.approx(1 - 1 / 10)
    assert m["idf1"] == pytest.approx(2 * 5 / 20)  # best single identity covers 5 of 10 frames


def test_misses_and_false_alarms():
    gt = as_tracks(straight_track(1, 10))
    pred = {f: [(1, b)] for f, (_, b) in straight_track(1, 10).items() if f < 6}  # lost after frame 5
    pred[0].append((9, box(500, 500)))                                       # one ghost box
    m = mot_metrics(gt, pred)
    assert m["fn"] == 4 and m["fp"] == 1 and m["idsw"] == 0
    assert m["mota"] == pytest.approx(1 - 5 / 10)


def test_low_iou_does_not_match():
    gt = {0: [(1, box(0, 0))]}
    pred = {0: [(1, box(8, 8))]}  # IoU 4/196
    m = mot_metrics(gt, pred, iou_threshold=0.5)
    assert m["tp"] == 0 and m["fn"] == 1 and m["fp"] == 1


def test_empty_gt_frames_in_range_count_false_positives():
    m = mot_metrics({0: [(1, box(0, 0))]}, {0: [(1, box(0, 0))], 1: [(1, box(0, 0))]}, frames=range(2))
    assert m["fp"] == 1 and m["frames"] == 2


def test_mot_file_round_trip_with_scale(tmp_path):
    tracks = {0: [(3, (10.0, 20.0, 50.0, 60.0))], 4: [(3, (12.0, 20.0, 52.0, 60.0))]}
    path = tmp_path / "t.txt"
    write_mot(str(path), tracks, scale=3.0)  # e.g. 720p -> 4K
    first = path.read_text().splitlines()[0].split(",")
    assert first[:6] == ["1", "3", "30.00", "60.00", "120.00", "120.00"]  # 1-based frame, x,y,w,h
    back = read_mot(str(path), scale=1 / 3.0)
    assert set(back) == {0, 4}
    assert back[4][0][0] == 3
    assert back[4][0][1] == pytest.approx(tracks[4][0][1])


def test_read_mot_skips_ignore_rows(tmp_path):
    path = tmp_path / "gt.txt"
    path.write_text("1,1,0,0,10,10,1,-1,-1,-1\n1,2,50,50,10,10,0,-1,-1,-1\n")
    assert [tid for tid, _ in read_mot(str(path))[0]] == [1]
