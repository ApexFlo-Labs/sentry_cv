"""Enrollment face models on the host (GPU + NPU). Skipped with a message if openvino, a device or a fixture is missing."""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

ov = pytest.importorskip("openvino", reason="openvino not installed")

HERE = Path(__file__).resolve()
REPO = HERE.parents[5]  # .../option-a
FIX = Path("/home/admin1/Documents/face-enrollment-2026-12-10/fixtures")
SCRFD = REPO / "models/traffic-v11/face/openvino/scrfd_500m.onnx"
ADA = REPO / "models/traffic-v11/face/openvino/adaface_ir101_int8.xml"
WHENET = REPO / "dlstreamer_pipeline/integrate/models/whenet_fp16.xml"

# Timestamps measured with this module (see fixtures/README.md).
TURN_DETECT_T = 43.0    # exactly one face, width 169 px
TURN_SIDE_T = 43.0      # face points toward the right edge of the image
FRONT = ("turn.mkv", 39.0)  # largest face near frontal; a small background face is also present

from enrollment.faces import EnrollmentModels  # noqa: E402


def _devices():
    return ov.Core().available_devices


@pytest.fixture(scope="module")
def models():
    devs = _devices()
    for d, name in (("GPU", "GPU"), ("NPU", "NPU")):
        if d not in devs:
            pytest.skip(f"{name} not available on this host: {devs}")
    for p in (SCRFD, ADA, WHENET):
        if not p.exists():
            pytest.skip(f"model missing: {p}")
    return EnrollmentModels(SCRFD, WHENET, ADA, "GPU", "NPU", "GPU")


def frame_at(name, t):
    p = FIX / name
    if not p.exists():
        pytest.skip(f"fixture missing: {p}")
    cap = cv2.VideoCapture(str(p))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, f = cap.read()
    cap.release()
    assert ok, f"cannot read {name} at {t}s"
    return f


def best(models, bgr):
    faces = models.detect(bgr)
    assert faces, "no face"
    return max(faces, key=lambda f: f.box[2] - f.box[0])


def test_refuses_cpu():
    for kw in ({"scrfd_device": "CPU"}, {"pose_device": "CPU"}, {"embed_device": "CPU"}):
        with pytest.raises(ValueError):
            EnrollmentModels(SCRFD, WHENET, ADA, **kw)


@pytest.mark.parametrize("dev", ["AUTO", "AUTO:GPU,CPU", "HETERO:GPU,CPU", "MULTI:CPU,GPU", "BATCH:CPU(4)", "cpu", ""])
def test_refuses_composite_devices(dev, monkeypatch):
    monkeypatch.setenv("ENROLL_EMBED_DEVICE", "GPU")
    from enrollment.faces import _device
    with pytest.raises(ValueError):
        _device(dev, "ENROLL_X_DEVICE", "GPU") if dev else _device(" ", "ENROLL_X_DEVICE", "GPU")


@pytest.mark.parametrize("dev", ["GPU", "GPU.0", "NPU", "npu.1"])
def test_accepts_plain_devices(dev):
    from enrollment.faces import _device
    assert _device(dev, "ENROLL_X_DEVICE", "GPU") == dev


def test_refuses_cpu_env(monkeypatch):
    monkeypatch.setenv("ENROLL_EMBED_DEVICE", "CPU")
    with pytest.raises(ValueError):
        EnrollmentModels(SCRFD, WHENET, ADA)


def test_detects_face_on_fixture(models):
    faces = models.detect(frame_at("turn.mkv", TURN_DETECT_T))
    assert len(faces) == 1
    f = faces[0]
    assert f.box[2] - f.box[0] >= 112
    assert f.landmarks.shape == (5, 2) and f.track_key == -1


def test_embedding_shape_norm(models):
    bgr = frame_at("turn.mkv", TURN_DETECT_T)
    chip = models.chip(bgr, best(models, bgr))
    assert chip.shape == (112, 112, 3) and chip.dtype == np.uint8
    e, ada_norm = models.embed(chip)
    assert e.shape == (512,)
    assert abs(float(np.linalg.norm(e)) - 1.0) < 1e-3
    assert ada_norm > 0
    mc = models.mirror_cos(chip)
    assert -1.0 <= mc <= 1.0


def test_embed_mirror_matches_separate_calls(models):
    bgr = frame_at("turn.mkv", TURN_DETECT_T)
    chip = models.chip(bgr, best(models, bgr))
    e, n, mc = models.embed_mirror(chip)
    e2, n2 = models.embed(chip)
    assert e.dtype == np.float32 and float(e @ e2) > 0.9999 and abs(n - n2) < 1e-3
    assert abs(mc - models.mirror_cos(chip)) < 1e-4


def test_pose_front_vs_side(models):
    fb = frame_at(FRONT[0], FRONT[1])
    _, yaw_f, _ = models.pose(fb, best(models, fb).box)
    sb = frame_at("turn.mkv", TURN_SIDE_T)
    _, yaw_s, _ = models.pose(sb, best(models, sb).box)
    assert abs(yaw_f) < 15, yaw_f
    assert yaw_s > 40, yaw_s


def test_chip_matches_live_alignment(models):
    import face_gate
    bgr = frame_at("turn.mkv", TURN_DETECT_T)
    f = best(models, bgr)
    chip = models.chip(bgr, f)
    H, W = bgr.shape[:2]
    bounds = (0, 0, W, H)
    ref = face_gate.aligned_face(bgr, bounds, f.landmarks, bounds)
    assert int(np.abs(chip.astype(int) - ref.astype(int)).max()) == 0


def test_wide_crop_rule(models):
    bgr = frame_at("turn.mkv", TURN_DETECT_T)
    f = best(models, bgr)
    jpg = models.wide_crop(bgr, f.box)
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    x1, y1, x2, y2 = [int(round(v)) for v in f.box]
    side = min(bgr.shape[1], bgr.shape[0], max(2, 2 * max(x2 - x1, y2 - y1)))
    assert img.shape[:2] == (side, side)
