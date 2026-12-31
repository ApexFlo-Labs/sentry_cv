"""Crossing-triggered face samples for camera .88's polygon trial."""
from dataclasses import dataclass

import cv2
import numpy as np


CAMERA_ID = "cam_7f26ffd7ee97462b97ee5019a78bbbc8"
TEMPLATE = np.float32([[38.2946, 51.6963], [73.5318, 51.5014],
                       [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]])


@dataclass
class Sample:
    bbox: tuple
    quality: float
    embedding: np.ndarray


class ZoneFace320:
    uses_review_thresholds = True

    def __init__(self, model_path, embed, pose):
        self.pose = pose
        self.embed = embed
        self.model_path = str(model_path)
        self.net = None

    def _detect(self, crop):
        if self.net is None:
            import openvino as ov
            core = ov.Core()
            model = core.read_model(self.model_path)
            model.reshape([1, 3, 320, 320])
            self.net = core.compile_model(model, "CPU", {"INFERENCE_NUM_THREADS": 1, "NUM_STREAMS": 1})
        h, w = crop.shape[:2]
        scale = 320 / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        canvas = np.zeros((320, 320, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(crop, (nw, nh))
        raw = self.net([cv2.dnn.blobFromImage(canvas, 1/128., mean=(127.5,)*3, swapRB=True)])
        for level, stride in enumerate((8, 16, 32)):
            scores = raw[self.net.outputs[level]].reshape(-1)
            indices = np.flatnonzero(scores >= .25)
            if not len(indices):
                continue
            cells = indices // 2
            centers = np.stack((cells % (320//stride), cells // (320//stride)), axis=1)*stride
            delta = raw[self.net.outputs[level+3]].reshape(-1, 4)[indices]*stride
            keypoints = raw[self.net.outputs[level+6]].reshape(-1, 5, 2)[indices]*stride
            boxes = (np.tile(centers, (1, 2)) + delta * [-1,-1,1,1]) / scale
            landmarks = (keypoints + centers[:, None, :]) / scale
            for k, i in enumerate(indices):
                box = np.clip(boxes[k], [0,0,0,0], [w,h,w,h])
                if min(box[2:] - box[:2]) >= 12 and np.isfinite(landmarks[k]).all():
                    yield float(scores[i]), box, landmarks[k].astype(np.float32)

    @staticmethod
    def _fits(point, face_width, person):
        x, y = point
        l, t, r, b = person
        return l <= x <= r and t <= y <= t + .58*(b-t) and face_width <= .9*(r-l)

    def assess(self, crop, bounds, other_people, minimum_width, minimum_score):
        from face_gate import whenet_crop
        h, w = crop.shape[:2]
        origin = np.array(bounds[:2])
        candidates = []
        reason = "No face detected in the tracked person's photo."
        if min(h,w) < 2:
            return None, reason
        for region in (crop, crop[:h//2]):
            for score, box, lm in self._detect(region):
                width = box[2]-box[0]
                center = (box[:2]+box[2:])/2 + origin
                if not self._fits(center,width,bounds) or any(self._fits(center,width,p) for p in other_people):
                    reason = "Face could not be assigned uniquely to this person."
                    continue
                candidates.append((score,box,lm))
        if not candidates:
            return None, reason
        # Only consider candidates passing both gates before choosing the best detection.
        valid = [c for c in candidates if c[0]>=minimum_score and c[1][2]-c[1][0]>=minimum_width]
        score, box, landmarks = max(valid or candidates, key=lambda c:c[0])
        width = box[2]-box[0]
        if width < minimum_width:
            return None, f"Face width {width:.1f} px is below {minimum_width:g} px."
        if score < minimum_score:
            return None, f"Detector score {score:.3f} is below {minimum_score:g}."
        try:
            _, yaw, _ = self.pose.estimate(whenet_crop(crop,box))
        except (ValueError, RuntimeError, cv2.error):
            return None, "Head direction could not be measured."
        if not np.isfinite(yaw):
            return None, "Head direction could not be measured."
        if abs(yaw) > 60:
            return None, f"Head turned {abs(yaw):.1f}°; limit is 60°."
        affine, _ = cv2.estimateAffinePartial2D(landmarks,TEMPLATE,method=cv2.LMEDS)
        if affine is None or not np.isfinite(affine).all():
            return None, "Facial landmarks could not be aligned."
        chip = cv2.warpAffine(crop,affine,(112,112))
        try:
            vector = np.asarray(self.embed(chip),np.float32).reshape(-1)
        except Exception:
            return None, "Embedding model failed to produce a vector."
        if vector.shape != (512,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector),1.,atol=.001):
            return None, "Embedding model returned an unusable vector."
        absolute = tuple(int(x) for x in np.rint(box + np.tile(origin,2)))
        return Sample(absolute,score,vector), f"Qualified (head turn {abs(yaw):.1f}°)."

    def read(self, crop, bounds, other_people, minimum_width, minimum_score):
        return self.assess(crop,bounds,other_people,minimum_width,minimum_score)[0]
