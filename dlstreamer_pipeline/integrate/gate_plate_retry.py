"""One optional saved-image plate search per gate passage, off the frame thread."""
from concurrent.futures import Future
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
import logging
import os
import sys

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CapturedPlateRetry:
    def __init__(self, here):
        self.group = Path(here).parent / "group_ingest"
        self.models = None
        self.pending = SimpleQueue()
        self.worker = None
        self.closed = False
        self.jobs = {}

    def submit(self, photo):
        if self.closed or len(self.jobs) >= 4:
            return False
        if self.worker is None:
            worker = Thread(target=self._run, name="plate-photo", daemon=True)
            try:
                worker.start()
            except RuntimeError:
                logger.exception("Could not start optional plate worker")
                return False
            self.worker = worker
        job = Future()
        self.jobs[job] = photo
        self.pending.put((job, photo))
        return True

    def _run(self):
        # This thread owns only the optional models. The camera thread owns
        # delivery and applies completed results while the camera is active.
        while True:
            task = self.pending.get()
            if task is None:
                return
            job, photo = task
            if job.set_running_or_notify_cancel():
                try:
                    job.set_result(self._read(photo))
                except Exception as exc:
                    job.set_exception(exc)
            del task, job, photo

    def completed(self):
        for job, photo in list(self.jobs.items()):
            if job.done():
                del self.jobs[job]
                try:
                    result = job.result()
                except Exception:
                    logger.exception("Optional plate retry failed for frame %s", photo["frame_id"])
                    continue
                if result is not None:
                    yield photo, result

    def close(self):
        # A running OpenVINO call cannot be cancelled. Its private result can
        # finish independently while the camera closes its delivery client.
        self.closed = True
        for job in self.jobs:
            job.cancel()
        while True:
            try:
                self.pending.get_nowait()
            except Empty:
                break
        self.pending.put(None)
        self.jobs.clear()

    def _read(self, photo):
        crop = cv2.imdecode(np.frombuffer(photo["crop"], np.uint8), cv2.IMREAD_COLOR)
        if crop is None or min(crop.shape[:2]) < 5:
            return None
        if self.models is None:
            if str(self.group) not in sys.path:
                sys.path.append(str(self.group))
            from edge_app.secondary import PlateModels
            models = self.group / "secmodels/traffic-v11/openvino"
            self.models = PlateModels({"plate_model": str(models / "license_plate.xml"),
                                      "ocr_model": str(models / "ocr.xml"),
                                      "plate_device": "NPU", "ocr_device": "NPU",
                                      "cache_dir": os.getenv("OV_CACHE_DIR", "/tmp/sentinel/ov_cache")})
        # One new search on the saved photo. Local contrast can expose characters
        # or plate edges lost when the first pass resized the live vehicle crop.
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        ox, oy = photo["bounds"][:2]
        possible = []
        minimum = photo.get("detector_minimum")
        for plate in self.models.detect_plate(enhanced):
            if minimum is not None and plate["confidence"] < minimum:
                continue
            x1, y1, x2, y2 = plate["bbox"]
            w, h = x2-x1, y2-y1
            if w < 16 or h < 5 or not .8 <= w/h <= 12:
                continue
            cx, cy = ox+(x1+x2)/2, oy+(y1+y2)/2
            if any(l <= cx <= r and t <= cy <= b for l,t,r,b in photo["others"]):
                continue
            possible.append(plate)
        if not possible:
            return None
        x1, y1, x2, y2 = max(possible, key=lambda p: p["confidence"])["bbox"]
        # OCR sees original detail, not the contrast-adjusted detector input.
        text, confidence = self.models.read_plate(crop[y1:y2, x1:x2])
        if not text or not np.isfinite(confidence):
            return None
        return (ox+x1, oy+y1, ox+x2, oy+y2), text, confidence
