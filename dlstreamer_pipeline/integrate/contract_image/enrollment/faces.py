"""Enrollment's own SCRFD / WHENet / AdaFace instances (separate from the live pipeline's).

Inference only on GPU or NPU: every device comes from an environment variable (or argument) and CPU raises.
Pure alignment helpers come from face_gate (identical face chips as the live clear-face gate).
"""
import os
import re

import cv2
import numpy as np
import openvino as ov

import face_gate
from enrollment.session import FaceObs

PROFILE = "adaface-ir101-v18.1"
NMS_IOU = 0.4
MIN_SCORE = 0.5
JPEG_QUALITY = 88  # v8_events.py:389 _evidence


_DEVICE_RE = re.compile(r"^(GPU|NPU)(\.\d+)?$", re.I)


def _device(arg, env, default):
    d = (arg or os.getenv(env, default)).strip()
    if not _DEVICE_RE.match(d):
        raise ValueError(f"{env}: only plain GPU[.n] or NPU[.n] allowed, never CPU/AUTO/HETERO/MULTI (got {d!r})")
    return d


def _nms(boxes, scores, thr):
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        ov_ = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = order[np.where(ov_ <= thr)[0] + 1]
    return keep


class EnrollmentModels:
    def __init__(self, scrfd_path, whenet_path, adaface_path, scrfd_device=None, pose_device=None,
                 embed_device=None):
        self.scrfd_device = _device(scrfd_device, "ENROLL_SCRFD_DEVICE", "GPU")
        self.pose_device = _device(pose_device, "ENROLL_POSE_DEVICE", "NPU")
        self.embed_device = _device(embed_device, "ENROLL_EMBED_DEVICE", "GPU")
        self.size = int(os.getenv("ENROLL_SCRFD_INPUT", "640"))
        core = ov.Core()
        det = core.read_model(str(scrfd_path))
        det.reshape({det.input(0): [1, 3, self.size, self.size]})
        self._det = core.compile_model(det, self.scrfd_device, {"PERFORMANCE_HINT": "LATENCY"})
        self._det_out = list(self._det.outputs)
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if self.pose_device.startswith("NPU"):
            cfg["INFERENCE_PRECISION_HINT"] = "f16"
        self._pose = core.compile_model(str(whenet_path), self.pose_device, cfg)
        ada = core.read_model(str(adaface_path))
        # AdaFace quality norm: node /m/ReduceL2 (before the final Divide), read as an extra output, file unchanged.
        nodes = [o for o in ada.get_ops() if o.get_friendly_name() == "/m/ReduceL2"]
        self._has_norm = bool(nodes)
        if nodes:
            ada.add_outputs([nodes[0].output(0)])
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if self.embed_device.startswith("NPU"):
            cfg["INFERENCE_PRECISION_HINT"] = "f16"
        self._ada = core.compile_model(ada, self.embed_device, cfg)

    # SCRFD (decode copied from v8code/detectors/backends/openvino_face.py:_detect, size generalised)
    def detect(self, bgr):
        S = self.size
        h, w = bgr.shape[:2]
        scale = min(S / h, S / w)
        rw, rh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        canvas = np.zeros((S, S, 3), np.uint8)
        canvas[:rh, :rw] = cv2.resize(bgr, (rw, rh))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (S, S), (127.5, 127.5, 127.5), swapRB=True)
        res = self._det([blob])
        outs = [np.asarray(res[o]) for o in self._det_out]
        sc_all, bx_all, lm_all = [], [], []
        for lvl, stride in enumerate((8, 16, 32)):
            scores = outs[lvl].reshape(-1)
            dist = outs[lvl + 3].reshape(-1, 4) * stride
            ld = outs[lvl + 6].reshape(-1, 10) * stride
            g = S // stride
            gy, gx = np.mgrid[0:g, 0:g]
            c = np.repeat(np.stack([gx, gy], -1).astype(np.float32).reshape(-1, 2) * stride, 2, axis=0)
            sel = np.where(scores >= MIN_SCORE)[0]
            if sel.size == 0:
                continue
            boxes = np.stack([c[:, 0] - dist[:, 0], c[:, 1] - dist[:, 1],
                              c[:, 0] + dist[:, 2], c[:, 1] + dist[:, 3]], 1)
            lm = np.empty((c.shape[0], 5, 2), np.float32)
            for k in range(5):
                lm[:, k, 0] = c[:, 0] + ld[:, 2 * k]
                lm[:, k, 1] = c[:, 1] + ld[:, 2 * k + 1]
            sc_all.append(scores[sel])
            bx_all.append(boxes[sel] / scale)
            lm_all.append(lm[sel] / scale)
        if not sc_all:
            return []
        scores, boxes, lms = np.concatenate(sc_all), np.vstack(bx_all), np.vstack(lm_all)
        out = []
        for i in _nms(boxes, scores, NMS_IOU):
            b = boxes[i]
            box = (float(np.clip(b[0], 0, w)), float(np.clip(b[1], 0, h)),
                   float(np.clip(b[2], 0, w)), float(np.clip(b[3], 0, h)))
            out.append(FaceObs(box=box, score=float(scores[i]), landmarks=lms[i].astype(np.float32),
                               track_key=-1))
        return out

    # WHENet: face_gate.WhenetPose preprocessing (224x224 bilinear, RGB 0..255), output order yaw, roll, pitch
    def pose(self, bgr, box):
        crop = face_gate.whenet_crop(bgr, box)
        if crop is None or crop.size == 0:
            raise ValueError("empty head-pose crop")
        rgb = cv2.cvtColor(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        out = np.asarray(self._pose([rgb.transpose(2, 0, 1)[None].astype(np.float32)])[0]).reshape(-1)
        yaw, roll, pitch = float(out[0]), float(out[1]), float(out[2])
        if not all(np.isfinite([yaw, roll, pitch])):
            raise ValueError("head pose not finite")
        # Raw WHENet yaw is negative for a face pointing right in the camera view.
        return pitch, -yaw, roll

    def chip(self, bgr, face):
        """112x112 aligned face, same call as the live clear-face gate (whole frame as crop and person bound)."""
        h, w = bgr.shape[:2]
        return face_gate.aligned_face(bgr, (0, 0, w, h), face.landmarks, (0, 0, w, h))

    def _run_ada(self, img):
        t = ((img / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)
        res = self._ada([t])
        e = np.asarray(res[self._ada.outputs[0]], dtype=np.float64).reshape(-1)
        n = float(np.linalg.norm(e))
        if self._has_norm:
            n = float(np.asarray(res[self._ada.outputs[1]]).reshape(-1)[0])
        return e / max(1e-12, float(np.linalg.norm(e))), n

    def embed(self, chip):
        e, n = self._run_ada(chip)
        return e.astype(np.float32), n

    def embed_mirror(self, chip):
        """(embedding, ada_norm, mirror_cos) with two AdaFace runs: the chip's vector is reused for the mirror check."""
        e, n = self._run_ada(chip)
        m, _ = self._run_ada(chip[:, ::-1].copy())
        return e.astype(np.float32), n, float(e @ m)

    def mirror_cos(self, chip):
        a, _ = self._run_ada(chip)
        b, _ = self._run_ada(chip[:, ::-1].copy())
        return float(a @ b)

    @staticmethod
    def wide_bounds(shape, box):
        """Square crop of side 2 x the longer face-box side (<= frame short side), centred, shifted inside the
        frame. Copied from v8code/pipeline/v8_events.py:_face_bounds (lines ~1191-1197)."""
        height, width = shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        side = min(width, height, max(2, 2 * max(x2 - x1, y2 - y1)))
        left = max(0, min(width - side, int(round((x1 + x2) / 2 - side / 2))))
        top = max(0, min(height - side, int(round((y1 + y2) / 2 - side / 2))))
        return left, top, left + side, top + side

    def wide_crop(self, bgr, box):
        l, t, r, b = self.wide_bounds(bgr.shape, box)
        ok, enc = cv2.imencode(".jpg", bgr[t:b, l:r], [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return enc.tobytes()
