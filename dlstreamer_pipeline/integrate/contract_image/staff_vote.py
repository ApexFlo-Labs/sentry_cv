"""Per-track staff decision (V9-hos design 5.3, HOSPITAL_CV.md).

Up to first_n crops per person, at least first_gap_s apart and only from crops at least min_px tall; `unknown` until
decide_after crops; then mean staff probability >= threshold means staff. One re-check crop every recheck_s; the role
changes only after flip_after re-checks in a row disagree. A skipped model request (None) counts for nothing.
"""
from __future__ import annotations


class StaffVote:
    def __init__(self, min_px=80, first_n=5, first_gap_s=1.0, decide_after=3, threshold=0.5, recheck_s=60.0,
                 flip_after=3):
        self.min_px, self.first_n, self.first_gap_s = min_px, first_n, first_gap_s
        self.decide_after, self.threshold, self.recheck_s, self.flip_after = decide_after, threshold, recheck_s, flip_after
        self._s: dict[str, dict] = {}

    def _state(self, subject):
        return self._s.setdefault(subject, {"probs": [], "last": None, "role": "unknown", "conf": None, "against": []})

    def want_crop(self, subject, t, box_h_px) -> bool:
        if box_h_px < self.min_px:
            return False
        st = self._state(subject)
        if st["last"] is None:
            return True
        gap = self.first_gap_s if len(st["probs"]) < self.first_n else self.recheck_s
        return t - st["last"] >= gap - 1e-9

    def _decide(self, probs):
        mean = sum(probs) / len(probs)
        return ("staff", mean) if mean >= self.threshold else ("non_staff", 1.0 - mean)

    def add(self, subject, t, prob) -> None:
        if prob is None:
            return
        st = self._state(subject)
        st["last"] = t
        prob = float(prob)
        if len(st["probs"]) < self.first_n:
            st["probs"].append(prob)
            if len(st["probs"]) >= self.decide_after:
                st["role"], st["conf"] = self._decide(st["probs"])
            return
        if (prob >= self.threshold) == (st["role"] == "staff"):
            st["against"] = []
            return
        st["against"].append(prob)
        if len(st["against"]) >= self.flip_after:
            st["role"], st["conf"] = self._decide(st["against"])
            st["against"] = []

    def role(self, subject):
        st = self._s.get(subject)
        if st is None or st["role"] == "unknown":
            return ("unknown", None)
        return (st["role"], st["conf"])

    def drop(self, subject) -> None:
        self._s.pop(subject, None)

    def clear(self) -> None:
        self._s.clear()
