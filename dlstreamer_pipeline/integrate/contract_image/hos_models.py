"""Pose (YOLO11n-pose) and staff (MobileNetV3) pre- and post-processing for the hospital build (V9-hos design 5.2).

The models stay plain files: the letterbox, normalisation, box/keypoint decoding, NMS and mapping back to frame pixels
are here. Camera side (event process): pad_box, letterbox, staff_input, decode_pose, to_frame, best_match,
torso_fallen, lower_body. Model-server side: pose_tensor, staff_tensor, submit_or_skip (never waits for a busy model).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_ANKLE, R_ANKLE = 5, 6, 11, 12, 15, 16
KP_CONF = 0.30          # pose_backend.py POSE_KP_CONF
FALL_TORSO_DEG = 45.0   # pose_backend.py FALL_TORSO_DEG (torso angle from horizontal; 90 = upright)
FALL_BODY_WH = 1.0      # pose_backend.py FALL_BODY_WH
POSE_SIZE, STAFF_SIZE = 512, 224
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def pad_box(box, width, height, frac=0.10):
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    px, py = (x2 - x1) * frac, (y2 - y1) * frac
    return (int(max(0, round(x1 - px))), int(max(0, round(y1 - py))),
            int(min(width, round(x2 + px))), int(min(height, round(y2 + py))))


def letterbox(bgr, size=POSE_SIZE):
    """As Ultralytics LetterBox(auto=False, center=True): keep aspect, pad 114, RGB uint8 HWC."""
    h, w = bgr.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return np.ascontiguousarray(img[:, :, ::-1]), scale, left, top


def pose_tensor(u8_rgb):
    return np.ascontiguousarray(u8_rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)


def _iou_one(box, boxes):
    ix = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = ix * iy
    union = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def pose_rows(out, conf=0.35, iou=0.7):
    """Model server: [1,56,N] or [56,N] (cx, cy, w, h, score, 17 x (x, y, visibility)) -> float32 (K, 56) rows kept
    after the score filter and greedy NMS (as Ultralytics non_max_suppression for one class), box as x1, y1, x2, y2
    in letterbox pixels. A raw output is 1.2 MB; K rows are a few hundred bytes (contract run 2026-12-23)."""
    a = np.asarray(out, dtype=np.float32)
    a = a[0] if a.ndim == 3 else a
    keep = a[4] >= conf
    if not keep.any():
        return np.zeros((0, 56), np.float32)
    sel = a[:, keep].T.copy()
    wh = sel[:, 2:4] / 2
    sel[:, 0:4] = np.concatenate([sel[:, 0:2] - wh, sel[:, 0:2] + wh], axis=1)
    order = np.argsort(-sel[:, 4], kind="stable")
    kept = []
    while order.size:
        i = order[0]
        kept.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        order = rest[_iou_one(sel[i, 0:4], sel[rest, 0:4]) <= iou]
    return np.ascontiguousarray(sel[kept], dtype=np.float32)


def rows_to_cands(rows):
    """Worker: pose_rows output -> [(xyxy, score, kpts(17,3))] in letterbox pixels."""
    rows = np.asarray(rows, dtype=np.float32).reshape(-1, 56)
    return [(r[0:4].copy(), float(r[4]), r[5:56].reshape(17, 3).copy()) for r in rows]


def decode_pose(out, conf=0.35, iou=0.7):
    """Raw output -> candidates (pose_rows + rows_to_cands; used by the parity check)."""
    return rows_to_cands(pose_rows(out, conf, iou))


def to_frame(xyxy, kpts, origin, scale, pad_x, pad_y):
    ox, oy = origin
    b = np.asarray(xyxy, dtype=np.float32).copy()
    b[[0, 2]] = (b[[0, 2]] - pad_x) / scale + ox
    b[[1, 3]] = (b[[1, 3]] - pad_y) / scale + oy
    k = np.asarray(kpts, dtype=np.float32).copy()
    k[:, 0] = (k[:, 0] - pad_x) / scale + ox
    k[:, 1] = (k[:, 1] - pad_y) / scale + oy
    return b, k


def best_match(cands, tracked_box, min_iou=0.3, min_cover=0.7):
    """The skeleton of the tracked person: best IoU >= min_iou; else (the detector boxed only part of the body, e.g.
    the legs of a lying person - fall-04 clip) the skeleton whose box covers >= min_cover of the tracked box."""
    if not cands:
        return None
    tb = np.asarray(tracked_box, dtype=np.float32)
    scores = [float(_iou_one(tb, np.asarray(c[0], dtype=np.float32)[None])[0]) for c in cands]
    i = int(np.argmax(scores))
    if scores[i] >= min_iou:
        return cands[i]
    area = max(1e-6, float((tb[2] - tb[0]) * (tb[3] - tb[1])))

    def cover(c):
        b = c[0]
        w = max(0.0, min(tb[2], b[2]) - max(tb[0], b[0]))
        h = max(0.0, min(tb[3], b[3]) - max(tb[1], b[1]))
        return w * h / area
    covers = [cover(c) for c in cands]
    j = int(np.argmax(covers))
    return cands[j] if covers[j] >= min_cover else None


def torso_fallen(kpts):
    """pose_backend.torso_fallen: (fallen, torso degrees from horizontal); fallen None if shoulders or hips unseen."""
    k = np.asarray(kpts, dtype=np.float32).reshape(-1, 3)
    if k.shape[0] < 13:
        return None, 90.0

    def joint(index):
        return k[index] if k[index, 2] >= KP_CONF else None

    shoulders = [p for p in (joint(L_SHOULDER), joint(R_SHOULDER)) if p is not None]
    hips = [p for p in (joint(L_HIP), joint(R_HIP)) if p is not None]
    if not shoulders or not hips:
        return None, 90.0
    mid_shoulder = np.mean([p[:2] for p in shoulders], axis=0)
    mid_hip = np.mean([p[:2] for p in hips], axis=0)
    dx = abs(float(mid_shoulder[0] - mid_hip[0]))
    dy = abs(float(mid_shoulder[1] - mid_hip[1]))
    torso_deg = math.degrees(math.atan2(dy, dx + 1e-6))
    confident = k[k[:, 2] >= KP_CONF]
    horizontal_body = True
    if confident.shape[0] >= 4:
        extent_w = float(confident[:, 0].max() - confident[:, 0].min())
        extent_h = float(confident[:, 1].max() - confident[:, 1].min())
        horizontal_body = extent_h <= extent_w * FALL_BODY_WH
    return bool(torso_deg < FALL_TORSO_DEG and horizontal_body), torso_deg


def lower_body(kpts):
    k = np.asarray(kpts, dtype=np.float32).reshape(-1, 3)
    return [(float(k[i, 0]), float(k[i, 1])) for i in (L_HIP, R_HIP, L_ANKLE, R_ANKLE) if k[i, 2] >= KP_CONF]


def staff_input(bgr):
    """Camera side, as predict_openvino.py: plain resize to 224, BGR -> RGB, uint8 (sent to the model server)."""
    return np.ascontiguousarray(cv2.cvtColor(cv2.resize(bgr, (STAFF_SIZE, STAFF_SIZE)), cv2.COLOR_BGR2RGB))


def staff_tensor(u8):
    px = (u8.astype(np.float32) / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(px.transpose(2, 0, 1)[None])


def staff_prob(logits):
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    e = np.exp(x - x.max())
    return float(e[1] / e.sum())  # classes: 0 = non_staff, 1 = staff


def submit_or_skip(queue, lock, tensor, userdata, reply):
    """Model server: start the request only if a slot is free; else reply (rid, None) at once. Never blocks."""
    with lock:
        if queue.is_ready():
            queue.start_async({0: tensor}, userdata)
            return True
    try:  # final review C2: the camera's line may have just been closed by renewal; a lost skip reply is harmless
        reply(userdata[1], None)
    except (OSError, ValueError, KeyError):
        pass
    return False


KINDS = ("fall_pose", "staff")  # model-server kinds ("pose" is already WHENet head pose)
SERVER_INPUT = {"fall_pose": pose_tensor, "staff": staff_tensor}
SERVER_OUTPUT = {"fall_pose": pose_rows, "staff": lambda logits: logits}  # what the server replies with


def check_devices(server_device):
    """Model server start: (fall_pose device, staff device). FALL_POSE_DEVICE / STAFF_DEVICE, default the server's.
    GPU or NPU only; the hospital build also refuses any *_DEVICE switch set to CPU (no model on the CPU, ever)."""
    import os
    cpu = sorted(k for k, v in os.environ.items() if k.endswith("_DEVICE") and v.strip().upper().split(".")[0] == "CPU")
    if cpu:
        raise ValueError(f"hospital build: CPU inference refused ({', '.join(cpu)})")
    devices = (os.getenv("FALL_POSE_DEVICE") or server_device, os.getenv("STAFF_DEVICE") or server_device)
    for kind, dev in zip(KINDS, devices):
        if str(dev).strip().upper().split(".")[0] not in ("GPU", "NPU"):
            raise ValueError(f"hospital build: {kind} needs a GPU or NPU device, got {dev!r}")
    return devices
