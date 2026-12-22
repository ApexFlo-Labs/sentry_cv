"""Apply the V9 event wire format and the new face profile after the engine patches."""
import sys
from pathlib import Path

from patchlib import patch

root = Path(sys.argv[1])
events = root / "v8code/pipeline/v8_events.py"
patch(events, [
    ('        if zone_id is None:\n            crop, bounds = packet.frame, None\n',
     '        if zone_id is None:\n'
     '            materialize = getattr(self, "_scene_source_frame", None)\n'
     '            crop, bounds = (materialize(packet.frame) if materialize else packet.frame), None\n'),
    ('"schema_version": "7.0"', '"schema_version": "9.0"', 3),
    ('import uuid\n', 'import uuid\n\nfrom face_profile import FACE_PROFILES, LEGACY_PROFILE, MODEL_ID, MODEL_VERSION, PREPROCESSING, PROFILE, WEIGHT_REVISION\n'),
    ('        models = {\n', '        models = {\n            PROFILE: (MODEL_ID, MODEL_VERSION, PREPROCESSING, 512),\n'),
    ('        if quality is not None:\n            item["quality"]',
     '        if profile == PROFILE:\n            item["weight_revision"] = WEIGHT_REVISION\n        if quality is not None:\n            item["quality"]'),
    ('face is not None and "adaface-ir101-v18.1" in profiles', 'face is not None and FACE_PROFILES & profiles'),
    ('face.bbox, "adaface-ir101-v18.1", None', 'face.bbox, PROFILE if PROFILE in profiles else LEGACY_PROFILE, None'),
    ('"use_case_id": binding["use_case_id"], "quality": quality,',
     '"use_case_id": binding["use_case_id"], "quality": quality,\n            "profile_id": PROFILE if PROFILE in binding["embedding_profile_ids"] else LEGACY_PROFILE,'),
    ('kind="face", profile_id="adaface-ir101-v18.1",', 'kind="face", profile_id=candidate["profile_id"],'),
    ('candidate["vector"], "adaface-ir101-v18.1", "face",', 'candidate["vector"], candidate["profile_id"], "face",'),
])
worker = root / "event_worker_shm.py"
patch(worker, [
    ('"schema_version": "7.0"', '"schema_version": "9.0"'),
    ('import os\n', 'import os\n\nfrom face_profile import FACE_PROFILES\n'),
    ('"adaface-ir101-v18.1" in profiles', 'FACE_PROFILES & profiles'),
    ('"adaface-ir101-v18.1" in _p', 'FACE_PROFILES & set(_p)'),
    ('"adaface-ir101-v18.1" not in _p', 'not (FACE_PROFILES & set(_p))'),
])
