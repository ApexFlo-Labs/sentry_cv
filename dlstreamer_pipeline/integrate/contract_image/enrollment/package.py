"""face_enrollment package: manifest shaped like face-enrollment.example.json, and submit.

The deployment scheduler owns multipart encoding, retries and durable acknowledgements.
"""
import datetime
import hashlib
import math
import uuid
from typing import NamedTuple

from enrollment.slots import MIN_FINISH_CROPS, SLOTS
from enrollment_handoff import submit as submit_to_scheduler
from face_profile import MODEL_ID, MODEL_VERSION, PREPROCESSING, PROFILE, WEIGHT_REVISION

SLOT_ORDER = tuple(SLOTS)
QUALITY_KEYS = ("score", "mirror_cos", "detector_confidence", "sharpness", "ada_norm")


def _utc(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def package_id_for(session_id):
    return str(uuid.uuid5(uuid.UUID(session_id), "face_enrollment_package"))


def source_frame_id(session_id, frame_pts):
    return str(uuid.uuid5(uuid.UUID(session_id), f"frame:{frame_pts}"))


def _jpeg_size(data):
    """(width, height) from the JPEG SOF marker."""
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        m = data[i + 1]
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7 or m == 0xFF:
            i += 1 if m == 0xFF else 2
            continue
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    raise ValueError("not a JPEG with a frame header")


def build_package(session, camera_id, deployment_id, config_revision, approved, *,
                  started_at, ended_at):
    """Session has no wall-clock times, so started_at/ended_at are epoch seconds passed in.
    Each crop's evidence / embedding uses the crop's own captured_at (ended_at only if it has none).
    Each needs bbox_norm."""
    sid = session.session_id
    ns = uuid.UUID(sid)
    observation_id = str(uuid.uuid5(ns, "observation"))
    captured = _utc(ended_at)
    evidence, embeddings, parts = [], [], {}
    counts = {slot: 0 for slot in SLOTS}
    candidate_ids, frames, photos = set(), set(), set()
    for n, c in enumerate(approved):
        image_hash = hashlib.sha256(c.crop_jpeg).hexdigest()
        if c.candidate_id in candidate_ids or c.frame_pts in frames or image_hash in photos:
            raise ValueError("duplicate enrollment crop")
        candidate_ids.add(c.candidate_id)
        frames.add(c.frame_pts)
        photos.add(image_hash)
        counts[c.slot] += 1
        if counts[c.slot] > SLOTS[c.slot].keep:
            raise ValueError("enrollment pose slot is full")
        vector = [float(x) for x in c.embedding]
        if len(vector) != 512 or not all(math.isfinite(x) for x in vector) or abs(math.hypot(*vector) - 1) > .001:
            raise ValueError("invalid enrollment vector")
        eid = str(uuid.uuid5(ns, f"evidence:{c.candidate_id}"))
        frame_id = source_frame_id(sid, c.frame_pts)
        crop_at = _utc(ended_at if c.captured_at is None else c.captured_at)
        width, height = _jpeg_size(c.crop_jpeg)
        if c.bbox_norm is None:
            raise ValueError("candidate has no bbox_norm: face_crop evidence needs source_bbox_normalized")
        x1, y1, x2, y2 = (float(v) for v in c.bbox_norm)
        quality = {k: float(c.quality[k]) for k in QUALITY_KEYS if k in c.quality}
        name = f"evidence_{n}"
        parts[name] = bytes(c.crop_jpeg)
        evidence.append({"metadata": {
            "schema_version": "9.0", "evidence_id": eid, "observation_id": observation_id,
            "evidence_type": "face_crop", "captured_at": crop_at, "source_frame_id": frame_id,
            "source_bbox_normalized": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}, "content_type": "image/jpeg",
            "width": width, "height": height, "size_bytes": len(c.crop_jpeg),
            "sha256": "sha256:" + image_hash, "candidate_id": c.candidate_id,
            "slot": c.slot, "yaw": float(c.yaw), "pitch": float(c.pitch), "roll": float(c.roll),
            "quality": quality}, "part_name": name})
        embeddings.append({
            "schema_version": "9.0", "embedding_id": str(uuid.uuid5(ns, f"embedding:{c.candidate_id}")),
            "observation_id": observation_id, "evidence_id": eid, "profile_id": PROFILE,
            "kind": "face", "vector": vector,
            "quality": float(c.score), "captured_at": crop_at, "source_frame_id": frame_id,
            "model_id": MODEL_ID, "model_version": MODEL_VERSION, "weight_revision": WEIGHT_REVISION,
            "preprocessing_id": PREPROCESSING, "normalization": "l2",
            "enrollment_session_id": sid})
    if len(approved) < MIN_FINISH_CROPS or not counts["front"]:
        raise ValueError("enrollment requires six approved crops including a front crop")
    slots = [s for s in SLOT_ORDER if counts[s]]
    manifest = {
        "protocol_version": "9.0", "package_id": package_id_for(sid),
        "deployment_id": deployment_id,
        "observation": {
            "schema_version": "9.0", "observation_id": observation_id,
            "deployment_id": deployment_id, "camera_id": camera_id,
            "config_revision": config_revision, "stream_session_id": None, "use_case_id": None,
            "event_type": "face_enrollment", "observed_at": captured,
            "started_at": _utc(started_at), "ended_at": captured,
            "enrollment": {"session_id": sid, "slots": slots, "crop_count": len(approved)},
            "evidence_ids": [e["metadata"]["evidence_id"] for e in evidence],
            "embedding_ids": [e["embedding_id"] for e in embeddings]},
        "evidence": evidence, "embeddings": embeddings}
    return manifest, parts


class SubmitResult(NamedTuple):
    status: int
    ok: bool
    reason: str


def submit(manifest, parts):
    result = submit_to_scheduler(manifest, parts)
    return SubmitResult(result["status"], result["ok"], result["reason"])
