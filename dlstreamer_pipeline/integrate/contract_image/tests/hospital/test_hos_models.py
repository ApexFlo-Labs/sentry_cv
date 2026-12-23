"""Pose/staff pre- and post-processing outside the models (V9-hos design 5.2, 8b)."""
import time

import cv2
import numpy as np
import pytest

import hos_models as hm


def test_letterbox_roundtrip():
    img = np.zeros((100, 300, 3), np.uint8)
    out, scale, px, py = hm.letterbox(img, 512)
    assert out.shape == (512, 512, 3) and out.dtype == np.uint8
    assert scale == pytest.approx(512 / 300)
    assert out[0, 0].tolist() == [114, 114, 114]
    lx, ly = 150 * scale + px, 50 * scale + py
    assert abs(lx - 256) <= 1 and abs(ly - 256) <= 1
    xyxy, kp = hm.to_frame(np.array([lx, ly, lx, ly]), np.array([[lx, ly, 1.0]] * 17), (0, 0), scale, px, py)
    assert np.allclose(xyxy[:2], [150, 50], atol=0.5) and np.allclose(kp[5, :2], [150, 50], atol=0.5)
    xyxy, _ = hm.to_frame(np.array([lx, ly, lx, ly]), np.zeros((17, 3)), (40, 20), scale, px, py)
    assert np.allclose(xyxy[:2], [190, 70], atol=0.5)


def anchor(out, i, cx, cy, w, h, score, kps=()):
    out[0, 0:4, i] = (cx, cy, w, h)
    out[0, 4, i] = score
    for k, (x, y, v) in kps:
        out[0, 5 + 3 * k:8 + 3 * k, i] = (x, y, v)


def test_decode_single_anchor():
    out = np.zeros((1, 56, 5376), np.float32)
    anchor(out, 10, 256, 256, 100, 200, 0.9, [(5, (230, 180, 0.9))])
    cands = hm.decode_pose(out)
    assert len(cands) == 1
    xyxy, score, kp = cands[0]
    assert np.allclose(xyxy, [206, 156, 306, 356]) and score == pytest.approx(0.9)
    assert kp.shape == (17, 3) and np.allclose(kp[5], [230, 180, 0.9])
    assert len(hm.decode_pose(out[0])) == 1


def test_decode_nms_drops_overlap():
    out = np.zeros((1, 56, 5376), np.float32)
    anchor(out, 1, 256, 256, 100, 200, 0.9)
    anchor(out, 2, 258, 257, 100, 200, 0.8)
    assert len(hm.decode_pose(out)) == 1
    out = np.zeros((1, 56, 5376), np.float32)
    anchor(out, 1, 100, 256, 100, 200, 0.9)
    anchor(out, 2, 170, 256, 100, 200, 0.8)  # IoU about 0.18
    assert len(hm.decode_pose(out)) == 2


def test_decode_filters_low_score():
    out = np.zeros((1, 56, 5376), np.float32)
    anchor(out, 1, 256, 256, 100, 200, 0.3)
    assert hm.decode_pose(out) == []


def kpts(shoulder, hip):
    k = np.zeros((17, 3), np.float32)
    k[5] = (*shoulder, 0.9)
    k[6] = (shoulder[0] + 2, shoulder[1], 0.9)
    k[11] = (*hip, 0.9)
    k[12] = (hip[0] + 2, hip[1], 0.9)
    return k


def test_torso_fallen_matches_sample():
    fallen, deg = hm.torso_fallen(kpts((100, 200), (200, 210)))
    assert fallen is True and deg < 45
    fallen, deg = hm.torso_fallen(kpts((100, 100), (102, 200)))
    assert fallen is False and deg > 45
    k = kpts((100, 100), (102, 200))
    k[11, 2] = k[12, 2] = 0.1
    assert hm.torso_fallen(k) == (None, 90.0)


def test_lower_body_points():
    k = np.zeros((17, 3), np.float32)
    k[11] = (10, 20, 0.9)
    k[16] = (30, 40, 0.5)
    k[15] = (50, 60, 0.1)
    assert hm.lower_body(k) == [(10.0, 20.0), (30.0, 40.0)]


def test_pad_box_clipped():
    assert hm.pad_box((10, 10, 110, 210), 1920, 1080) == (0, 0, 120, 230)
    assert hm.pad_box((1900, 1000, 1920, 1080), 1920, 1080)[2:] == (1920, 1080)


def test_staff_tensor_matches_reference_preprocessing():
    rng = np.random.default_rng(1)
    crop = rng.integers(0, 256, (180, 70, 3), dtype=np.uint8)
    ours = hm.staff_tensor(hm.staff_input(crop))
    rgb = cv2.cvtColor(cv2.resize(crop, (224, 224)), cv2.COLOR_BGR2RGB)
    px = rgb.astype(np.float32) / 255.0
    px = (px - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    ref = px.transpose(2, 0, 1)[None]
    assert ours.shape == (1, 3, 224, 224) and ours.dtype == np.float32
    assert np.abs(ours - ref).max() < 1e-6


def test_pose_tensor():
    u8 = np.full((512, 512, 3), 255, np.uint8)
    t = hm.pose_tensor(u8)
    assert t.shape == (1, 3, 512, 512) and t.dtype == np.float32 and t.max() == pytest.approx(1.0)


def test_staff_prob_softmax_class1():
    assert hm.staff_prob(np.array([[0.0, 0.0]])) == pytest.approx(0.5)
    assert hm.staff_prob(np.array([[0.0, 10.0]])) > 0.99


def test_best_match():
    cands = [(np.array([0, 0, 50, 100.0]), 0.9, None), (np.array([200, 0, 250, 100.0]), 0.8, None)]
    assert hm.best_match(cands, (195, 0, 250, 100))[1] == 0.8
    assert hm.best_match(cands, (500, 500, 550, 600)) is None


class FakeQueue:
    def __init__(self, ready):
        self.ready, self.started = ready, []

    def is_ready(self):
        return self.ready

    def start_async(self, inputs, userdata):
        self.started.append(userdata)


def test_full_queue_replies_skip_without_waiting():
    import threading
    q, replies = FakeQueue(False), []
    t0 = time.monotonic()
    assert hm.submit_or_skip(q, threading.Lock(), np.zeros(1), ("cam", 7), lambda rid, data: replies.append((rid, data))) is False
    assert time.monotonic() - t0 < 0.01
    assert replies == [(7, None)] and q.started == []
    q = FakeQueue(True)
    assert hm.submit_or_skip(q, threading.Lock(), np.zeros(1), ("cam", 8), lambda *a: replies.append(a)) is True
    assert q.started == [("cam", 8)] and len(replies) == 1


def test_cpu_device_refused(monkeypatch):
    monkeypatch.delenv("FALL_POSE_DEVICE", raising=False)
    monkeypatch.delenv("STAFF_DEVICE", raising=False)
    assert hm.check_devices("NPU") == ("NPU", "NPU")
    monkeypatch.setenv("STAFF_DEVICE", "GPU.0")
    assert hm.check_devices("NPU") == ("NPU", "GPU.0")
    monkeypatch.setenv("FALL_POSE_DEVICE", "CPU")
    with pytest.raises(ValueError):
        hm.check_devices("NPU")
    monkeypatch.setenv("FALL_POSE_DEVICE", "GPU")
    monkeypatch.setenv("FIRE_DEVICE", "cpu")  # any *_DEVICE switch set to CPU is refused in the hospital build
    with pytest.raises(ValueError):
        hm.check_devices("NPU")
    monkeypatch.delenv("FIRE_DEVICE")
    monkeypatch.delenv("FALL_POSE_DEVICE")
    monkeypatch.delenv("STAFF_DEVICE")
    with pytest.raises(ValueError):
        hm.check_devices("CPU")


def test_server_sends_small_pose_rows():
    """Contract run 2026-12-23: the raw pose output is 1.2 MB per reply; the server sends only the kept rows."""
    out = np.zeros((1, 56, 5376), np.float32)
    out[0, 0:5, 3] = (256, 256, 100, 400, 0.9)
    out[0, 0:5, 7] = (258, 256, 100, 400, 0.8)   # overlaps the first: dropped by NMS
    out[0, 0:5, 9] = (50, 60, 40, 80, 0.6)
    out[0, 5:56, 3] = np.arange(51)
    rows = hm.pose_rows(out)
    assert rows.shape == (2, 56) and rows.dtype == np.float32 and rows.nbytes < 1000
    assert hm.SERVER_OUTPUT["fall_pose"] is hm.pose_rows
    got, want = hm.rows_to_cands(rows), hm.decode_pose(out)
    assert len(got) == len(want) == 2
    for (b1, s1, k1), (b2, s2, k2) in zip(got, want):
        assert np.allclose(b1, b2) and s1 == s2 and np.allclose(k1, k2)
    assert hm.pose_rows(np.zeros((1, 56, 5376), np.float32)).shape == (0, 56)
    logits = np.array([[0.1, 2.0]], np.float32)
    assert hm.SERVER_OUTPUT["staff"](logits) is logits


def test_skip_reply_to_a_closed_line_never_raises():
    """Final review C2: a skip reply to a camera line closed by renewal must not end the model server."""
    class Busy:
        def is_ready(self):
            return False

    def reply(rid, data):
        raise BrokenPipeError("line closed")

    import contextlib
    assert hm.submit_or_skip(Busy(), contextlib.nullcontext(), None, ("cam", 7), reply) is False


def test_best_match_takes_a_skeleton_that_covers_a_partial_box():
    """Real fall clip (fall-04): the detector boxed only the legs of a lying man. A wide pose crop finds his whole
    body; its box has low IoU with the legs box but covers it, so it is the match."""
    legs = (873, 760, 1149, 1077)
    body = ((300, 700, 1180, 1080), 0.8, np.zeros(51))
    other = ((1300, 300, 1500, 900), 0.9, np.zeros(51))
    assert hm.best_match([other, body], legs) is body
    assert hm.best_match([other], legs) is None
