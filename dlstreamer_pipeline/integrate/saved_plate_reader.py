"""Run plate detection and OCR against one saved vehicle JPEG."""
from pathlib import Path
import os
import sys
import cv2
import numpy as np


class SavedPlateReader:
    def __init__(self, here):
        self.group = Path(here).parent / "group_ingest"
        self.models = None

    def read(self, photo):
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
        ox, oy = photo["bounds"][:2]
        possible = []
        minimum = photo.get("detector_minimum")
        self.models.plate_confidence = minimum if minimum is not None else 0.35
        detections = self.models.detect_plate(crop)
        if not detections:
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
            detections = self.models.detect_plate(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
        for plate in detections:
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
