"""Angle slots, quality gates and no-repeat selection for face enrollment.

Pure Python + numpy. No model code, no imports from the live pipeline.
"""
import os
from collections import deque
from dataclasses import dataclass, field

import numpy as np

# Pose values use the camera view. EnrollmentModels converts WHENet's raw yaw.
LEFT_YAW_SIGN = -1   # left = negative camera-view yaw
UP_PITCH_SIGN = 1    # up = positive pitch

MIN_FINISH_CROPS = 6


@dataclass(frozen=True)
class SlotRule:
    yaw: tuple
    pitch: tuple
    keep: int
    mirror_check: bool


def _rng(lo, hi, sign):
    a, b = sign * lo, sign * hi
    return (min(a, b), max(a, b))


SLOTS = {
    "front": SlotRule((-10.0, 10.0), (-10.0, 10.0), 3, True),
    "left_30": SlotRule(_rng(20, 40, LEFT_YAW_SIGN), (-15.0, 15.0), 1, True),
    "right_30": SlotRule(_rng(20, 40, -LEFT_YAW_SIGN), (-15.0, 15.0), 1, True),
    "left_60": SlotRule(_rng(45, 75, LEFT_YAW_SIGN), (-15.0, 15.0), 1, False),
    "right_60": SlotRule(_rng(45, 75, -LEFT_YAW_SIGN), (-15.0, 15.0), 1, False),
    "up": SlotRule((-15.0, 15.0), _rng(15, 30, UP_PITCH_SIGN), 1, True),
    "down": SlotRule((-15.0, 15.0), _rng(15, 30, -UP_PITCH_SIGN), 1, True),
}


def slot_for(yaw, pitch):
    """Slot whose yaw/pitch box contains the pose, or None."""
    for name, r in SLOTS.items():
        if r.yaw[0] <= yaw <= r.yaw[1] and r.pitch[0] <= pitch <= r.pitch[1]:
            return name
    return None


def _env(name, default):
    v = os.environ.get(name)
    return default if v in (None, "") else float(v)


@dataclass
class Gates:
    min_face_px: float = 112.0
    min_det_score: float = 0.6
    max_roll: float = 25.0
    min_sharpness: float = 60.0
    min_mirror_cos: float = 0.5
    dup_cosine: float = 0.95

    @classmethod
    def from_env(cls):
        d = cls()
        return cls(
            min_face_px=_env("ENROLL_MIN_FACE_PX", d.min_face_px),
            min_det_score=_env("ENROLL_MIN_DET_SCORE", d.min_det_score),
            max_roll=_env("ENROLL_MAX_ROLL", d.max_roll),
            min_sharpness=_env("ENROLL_MIN_SHARPNESS", d.min_sharpness),
            min_mirror_cos=_env("ENROLL_MIN_MIRROR_COS", d.min_mirror_cos),
            dup_cosine=_env("ENROLL_DUP_COSINE", d.dup_cosine),
        )


def passes_gates(face_width, det_score, roll, sharpness, mirror_cos, slot, cfg):
    """None when all gates pass, else the guidance reason."""
    if face_width < cfg.min_face_px:
        return "too_far"
    if det_score < cfg.min_det_score:
        return "not_a_clear_face"
    if abs(roll) > cfg.max_roll:
        return "tilted"
    if sharpness < cfg.min_sharpness:
        return "blurry"
    if SLOTS[slot].mirror_check and (mirror_cos is None or mirror_cos < cfg.min_mirror_cos):
        return "not_a_clear_face"
    return None


def score_for(mirror_cos, det_score, ada_norm, sharpness, slot):
    m = det_score if not SLOTS[slot].mirror_check else (mirror_cos or 0.0)
    return (0.35 * m + 0.25 * det_score
            + 0.25 * min(1.0, ada_norm / 25.0) + 0.15 * min(1.0, sharpness / 300.0))


@dataclass
class Candidate:
    candidate_id: str
    slot: str
    crop_jpeg: bytes
    chip: np.ndarray
    embedding: np.ndarray
    yaw: float
    pitch: float
    roll: float
    quality: dict = field(default_factory=dict)
    score: float = 0.0
    frame_pts: int = 0
    bbox_norm: "tuple | None" = None  # wide-crop box (x1, y1, x2, y2) in 0..1 of the source frame; required for the package
    captured_at: "float | None" = None  # epoch seconds of the frame the crop came from


def _cos(a, b):
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b)) / d if d > 0 else 0.0


class SlotBoard:
    def __init__(self, cfg=None):
        self.cfg = cfg or Gates()
        self._offered = {}                      # slot -> Candidate
        self._approved = {s: [] for s in SLOTS}  # slot -> [Candidate]
        self._rejected = {s: deque(maxlen=32) for s in SLOTS}

    def _full(self, slot):
        return len(self._approved[slot]) >= SLOTS[slot].keep

    def _duplicate(self, candidate):
        return any(candidate.frame_pts == approved.frame_pts or candidate.crop_jpeg == approved.crop_jpeg
                   or _cos(candidate.embedding, approved.embedding) >= self.cfg.dup_cosine
                   for approved in self.approved())

    def offer(self, c):
        if c.slot not in SLOTS or self._full(c.slot) or self._duplicate(c):
            return False
        if any(_cos(c.embedding, e) >= self.cfg.dup_cosine for e in self._rejected[c.slot]):
            return False
        cur = self._offered.get(c.slot)
        if cur is not None and c.score <= cur.score:
            return False
        self._offered[c.slot] = c
        return True

    def approve(self, candidate_id):
        if any(c.candidate_id == candidate_id for c in self.approved()):
            return "already_approved"
        candidate = next((c for c in self._offered.values() if c.candidate_id == candidate_id), None)
        if candidate is None:
            return "unknown_candidate"
        if self._full(candidate.slot):
            return "slot_full"
        if self._duplicate(candidate):
            del self._offered[candidate.slot]
            return "duplicate_crop"
        del self._offered[candidate.slot]
        self._approved[candidate.slot].append(candidate)
        return None

    def reject(self, candidate_id):
        for candidate in self.approved():
            if candidate.candidate_id == candidate_id:
                self._approved[candidate.slot] = [c for c in self._approved[candidate.slot] if c is not candidate]
                self._rejected[candidate.slot].append(candidate.embedding)
                return None
        for slot, candidate in self._offered.items():
            if candidate.candidate_id == candidate_id:
                del self._offered[slot]
                self._rejected[slot].append(candidate.embedding)
                return None
        return "unknown_candidate"

    def candidates(self):
        return self.approved() + list(self._offered.values())

    def live_state(self):
        return [{
            "slot": slot, "capacity": SLOTS[slot].keep,
            "candidates": [{"candidate_id": c.candidate_id, "state": "approved"} for c in self._approved[slot]]
            + ([{"candidate_id": self._offered[slot].candidate_id, "state": "offered"}]
               if slot in self._offered else []),
        } for slot in SLOTS]

    def state(self):
        out = []
        for s in SLOTS:
            o = self._offered.get(s)
            if self._full(s):
                e = {"slot": s, "state": "full"}
            elif o is not None:
                e = {"slot": s, "state": "offered", "candidate_id": o.candidate_id}
            elif self._approved[s]:
                e = {"slot": s, "state": "approved"}
            else:
                e = {"slot": s, "state": "empty"}
            out.append(e)
        return out

    def approved(self):
        return [c for s in SLOTS for c in self._approved[s]]

    def finish_error(self):
        if len(self.approved()) < MIN_FINISH_CROPS:
            return "insufficient_approved_crops"
        if not self._approved["front"]:
            return "front_required"
        return None

    def can_finish(self):
        return self.finish_error() is None

    def next_missing(self):
        for s in SLOTS:
            if not self._approved[s]:
                return s
        return None
