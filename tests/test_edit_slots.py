"""tools/mapping/edit_slots.py without a window: coordinate mapping, ids, saving."""

import json

import cv2
import numpy as np
import pytest

from tools.mapping.edit_slots import SlotEditor, new_slot, to_frame, to_frame0

# Camera panned 100 px left and zoomed 10 % since frame 0.
H = np.array([[1.1, 0, -100], [0, 1.1, 20], [0, 0, 1]], dtype=np.float64)


def test_click_round_trips_through_frame0():
    clicks = [(300, 200), (400, 200), (400, 300), (300, 300)]
    p0 = to_frame0(clicks, H)
    np.testing.assert_allclose(p0[0], [(300 + 100) / 1.1, (200 - 20) / 1.1])
    np.testing.assert_allclose(to_frame(p0, H), clicks, atol=1e-6)


def test_new_ids_never_reuse_deleted_ones():
    slots = [{"id": 1, "name": "Slot_A1"}, {"id": 7, "name": "Slot_M1"}]
    s = new_slot(slots, [[0, 0], [1, 0], [1, 1], [0, 1]], 15)
    assert s["id"] == 8 and s["name"] == "Slot_M2"


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({
        "slots": [{"id": 1, "name": "Slot_A1", "polygon": [[0, 0], [50, 0], [50, 50], [0, 50]]}],
        "lane_zones": [{"id": 1, "name": "lane", "polygon": [[0, 0], [9, 0], [9, 9]]}],
        "no_slot_zones": [{"name": "kiosk", "polygon": [[5, 5], [6, 5], [6, 6]]}],
    }))
    return path


def editor(config):
    frame = cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))[1]
    return SlotEditor(config, [frame, frame], [np.eye(3), H])


def test_add_delete_undo_and_save_keeps_other_keys(config):
    ed = editor(config)
    ed.idx = 1  # draw on the panned frame
    for x, y in [(300, 200), (400, 200), (400, 300), (300, 300)]:
        ed.on_mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
    assert [s["id"] for s in ed.slots] == [1, 2]
    np.testing.assert_allclose(to_frame(ed.slots[1]["polygon"], H), [(300, 200), (400, 200), (400, 300), (300, 300)],
                               atol=1.0)  # stored in frame-0 coords, rounded to whole pixels

    ed.on_mouse(cv2.EVENT_RBUTTONDOWN, *to_frame([[25, 25]], H)[0].astype(int), 0, None)  # delete slot 1
    assert [s["id"] for s in ed.slots] == [2]
    ed.undo()
    assert [s["id"] for s in ed.slots] == [1, 2]
    ed.draw()  # renders without error

    ed.save()
    saved = json.loads(config.read_text())
    assert [s["id"] for s in saved["slots"]] == [1, 2]
    assert saved["lane_zones"][0]["name"] == "lane" and saved["no_slot_zones"][0]["name"] == "kiosk"
    assert json.loads(config.with_suffix(".backup.json").read_text())["slots"][0]["id"] == 1


def test_flat_list_config_stays_a_list(tmp_path):
    path = tmp_path / "flat.json"
    path.write_text(json.dumps([{"id": 1, "name": "S1", "polygon": [[0, 0], [5, 0], [5, 5]]}]))
    ed = editor(path)
    for x, y in [(10, 10), (20, 10), (20, 20), (10, 20)]:
        ed.on_mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
    ed.save()
    assert isinstance(json.loads(path.read_text()), list)
