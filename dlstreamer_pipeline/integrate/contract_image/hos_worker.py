"""V9-hos (design 8.2): per-camera background worker for the pose and staff model requests.

The rules thread never waits on a model: Hospital submits a HosJob (never blocks; when the bounded queue is full the
oldest job is dropped and counted), this thread crops the person from the held frame, prepares the input, asks the
shared model server on the camera's own "#hos" line, decodes, and posts a HosResult. Results of an older generation
(the use case was switched off or its zones changed meanwhile) are dropped and counted as stale.
"""
from __future__ import annotations

import collections
import threading
from dataclasses import dataclass, field

import cv2

import hos_models as hm


@dataclass
class HosJob:
    kind: str                 # "fall_pose" or "staff"
    subject: str              # V8 presence id
    pts: int                  # held frame (stream pts)
    t: float                  # observation time (arrival time of that frame)
    box: tuple                # tracked box, frame pixels
    generation: int
    frame_size: tuple         # (width, height)
    pad: float = 0.10         # 0.5 for the search around a lost fall candidate
    sweep: bool = False       # full-frame pose (hospital._sweep): the best-scoring person, no tracked box to match


@dataclass
class HosResult:
    kind: str
    subject: str
    t: float
    generation: int
    pose: object = None       # fall_rules.Pose or None (no person matched in the crop)
    staff_prob: float | None = None
    frame_box: tuple | None = None
    searched: bool = field(default=False)
    pad: float = 0.10         # crop pad of the request (hospital.WIDE_PAD: wide crop after an unknown pose)


COUNTERS = ("pose_req", "pose_skipped", "staff_req", "staff_skipped", "dropped", "stale", "crop_gone", "errors",
            "frame_reads")


class HosWorker(threading.Thread):
    def __init__(self, name, remote_factory, crop_fn, maxsize=8):
        super().__init__(name=f"hos-{name}", daemon=True)
        self.remotes = {kind: remote_factory(kind) for kind in hm.KINDS}
        self.crop_fn, self.maxsize = crop_fn, maxsize
        self.jobs = collections.deque()
        self.out = collections.deque()
        self.cv = threading.Condition()
        self.crop_lock = threading.Lock()  # final review I7: held while a crop reads the camera's frame memory
        self.generation = 0
        self.running = True
        self.counters = dict.fromkeys(COUNTERS, 0)

    def submit(self, job: HosJob) -> None:
        with self.cv:
            if len(self.jobs) >= self.maxsize:
                self.jobs.popleft()
                self.counters["dropped"] += 1
            self.jobs.append(job)
            self.cv.notify()

    def set_generation(self, generation: int) -> None:
        with self.cv:
            self.generation = generation
            stale = [j for j in self.jobs if j.generation != generation]
            self.jobs = collections.deque(j for j in self.jobs if j.generation == generation)
            self.counters["stale"] += len(stale)

    def results(self):
        got = []
        while self.out:
            r = self.out.popleft()
            if r.generation != self.generation:
                self.counters["stale"] += 1
            else:
                got.append(r)
        return got

    def stop(self, timeout: float = 2.0) -> None:
        """Stop and wait (up to timeout) for the request in progress: the caller closes the camera's frame memory
        next (contract run 2026-12-23: a crop cut from released memory)."""
        with self.cv:
            self.running = False
            self.cv.notify()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)
            with self.crop_lock:  # final review I7: a crop in progress ends before the caller unmaps frame memory
                pass              # (the model-reply wait is not waited for: it touches no frame memory)

    def run(self):
        while True:
            with self.cv:
                while self.running and not self.jobs:
                    self.cv.wait(0.5)
                if not self.running:
                    return
            try:
                crops = self._take_frame_crops()
            except Exception as exc:  # noqa: BLE001 - one failed frame read never stops the worker
                self.counters["errors"] += 1
                if self.counters["errors"] <= 5 and self.running:
                    print(f"{self.name}: frame read failed: {type(exc).__name__}: {exc}", flush=True)
                continue
            for job, crop, box in crops:
                try:
                    result = self._work(job, crop, box)
                except Exception as exc:  # noqa: BLE001 - one failed request never stops the worker
                    self.counters["errors"] += 1
                    if self.counters["errors"] <= 5 and self.running:  # after stop: the camera is going away
                        print(f"{self.name}: {job.kind} request failed: {type(exc).__name__}: {exc}", flush=True)
                    continue
                if result is not None:
                    self.out.append(result)

    def _take_frame_crops(self):
        """Takes the next job and every queued job for the same frame, reads that frame once (the area covering all
        their boxes) and cuts each job's crop from it -> [(job, crop BGR, crop box)]. Each read maps a GPU frame the
        shared detector may still be using (suspected i915 hang trigger, stall work 2026-12-23), so one per frame."""
        with self.cv:
            if not self.jobs:
                return []
            first = self.jobs.popleft()
            group = [first] + [j for j in self.jobs if j.pts == first.pts]
            self.jobs = collections.deque(j for j in self.jobs if j.pts != first.pts)
            fresh = [j for j in group if j.generation == self.generation]
            self.counters["stale"] += len(group) - len(fresh)
        boxed = []
        for job in fresh:
            width, height = job.frame_size
            x1, y1, x2, y2 = hm.pad_box(job.box, width, height, job.pad)
            x1, y1, x2, y2 = x1 - x1 % 2, y1 - y1 % 2, x2 - x2 % 2, y2 - y2 % 2  # NV12 crops: even origin and size
            if x2 - x1 < 2 or y2 - y1 < 2:
                self.counters["crop_gone"] += 1
                continue
            boxed.append((job, (x1, y1, x2, y2)))
        if not boxed:
            return []
        ux1, uy1 = min(b[0] for _, b in boxed), min(b[1] for _, b in boxed)
        ux2, uy2 = max(b[2] for _, b in boxed), max(b[3] for _, b in boxed)
        with self.crop_lock:
            if not self.running:  # stopped: no crop starts once stop() was called
                return []
            area = self.crop_fn(first.pts, ux1, uy1, ux2, uy2)
        if area is None or area.size == 0:
            self.counters["crop_gone"] += len(boxed)
            return []
        self.counters["frame_reads"] += 1
        return [(job, area[y1 - uy1:y2 - uy1, x1 - ux1:x2 - ux1], (x1, y1, x2, y2)) for job, (x1, y1, x2, y2) in boxed]

    def _work(self, job, crop, box):
        x1, y1, x2, y2 = box
        if crop.size == 0:
            self.counters["crop_gone"] += 1
            return None
        with self.cv:  # final review I6: the last admission check, after the crop (turned off meanwhile -> no request)
            if job.generation != self.generation or not self.running:
                self.counters["stale"] += 1
                return None
        if job.kind == "staff":
            self.counters["staff_req"] += 1
            logits = self.remotes["staff"](hm.staff_input(crop))
            if logits is None:
                self.counters["staff_skipped"] += 1
                return None
            return HosResult("staff", job.subject, job.t, job.generation, staff_prob=hm.staff_prob(logits))
        from fall_rules import Pose
        lb, scale, px, py = hm.letterbox(crop)
        self.counters["pose_req"] += 1
        out = self.remotes["fall_pose"](lb)
        if out is None:
            self.counters["pose_skipped"] += 1
            return None
        cands = []
        for xyxy, score, kp in hm.rows_to_cands(out):  # the server sends the kept rows (hos_models.pose_rows)
            b, k = hm.to_frame(xyxy, kp, (x1, y1), scale, px, py)
            cands.append((b, score, k))
        if job.sweep:
            match = max(cands, key=lambda c: c[1]) if cands else None
        else:
            match = hm.best_match(cands, job.box, min_iou=0.1 if job.pad > 0.2 else 0.3)
        if match is None:
            return HosResult("fall_pose", job.subject, job.t, job.generation, searched=job.pad > 0.2, pad=job.pad)
        box, _, kp = match
        fallen, deg = hm.torso_fallen(kp)
        return HosResult("fall_pose", job.subject, job.t, job.generation,
                         pose=Pose(fallen=fallen, torso_deg=float(deg), t=job.t, lower_body=hm.lower_body(kp)),
                         frame_box=tuple(float(v) for v in box), searched=job.pad > 0.2, pad=job.pad)


def remote_factory(name, requests, response):
    """Model-server proxies on the camera's "#hos" line; own request-id ranges so pose and staff never collide."""
    from model_server import Remote

    def make(kind):
        remote = Remote(kind, name + "#hos", requests, response)
        remote.rid = hm.KINDS.index(kind) << 40

        def call(tensor):
            return remote([tensor])["out"]
        return call
    return make


def nv12_crop(request_crop):
    """crop_fn from the event worker's request_crop (NV12 of only the box) -> BGR."""
    def crop(pts, x1, y1, x2, y2):
        nv = request_crop(pts, x1, y1, x2, y2)
        return None if nv is None else cv2.cvtColor(nv, cv2.COLOR_YUV2BGR_NV12)
    return crop
