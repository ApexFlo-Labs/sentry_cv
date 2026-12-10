"""face_enrollment package: manifest shaped like face-enrollment.example.json, and submit.

Independent of the live pipeline (no import of it); the multipart encoding is a copy of the
live client's.
"""
import datetime
import hashlib
import http.client
import json
import time
import uuid
from typing import NamedTuple


from enrollment.live import _UnixConn

PROFILE = "adaface-ir101-v18.1"
RETRY_DELAYS = (0.25, 0.5, 1.0, 2.0, 4.0)
MAX_ATTEMPTS = 6
REQUEST_TIMEOUT = 30.0
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
RETRYABLE = (429, 503)
SLOT_ORDER = ("front", "left_30", "right_30", "left_60", "right_60", "up", "down")
QUALITY_KEYS = ("score", "mirror_cos", "detector_confidence", "sharpness", "ada_norm")


def canonical_json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def _utc(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def package_id_for(session_id):
    return str(uuid.uuid5(uuid.UUID(session_id), "face_enrollment_package"))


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
    for n, c in enumerate(approved):
        eid = str(uuid.uuid5(ns, f"evidence:{c.candidate_id}"))
        frame_id = f"{camera_id}:enroll:{sid}:{c.frame_pts}"[:200]
        crop_at = _utc(ended_at if c.captured_at is None else c.captured_at)
        width, height = _jpeg_size(c.crop_jpeg)
        if c.bbox_norm is None:
            raise ValueError("candidate has no bbox_norm: face_crop evidence needs source_bbox_normalized")
        x1, y1, x2, y2 = (float(v) for v in c.bbox_norm)
        quality = {k: float(c.quality[k]) for k in QUALITY_KEYS if k in c.quality}
        name = f"evidence_{n}"
        parts[name] = bytes(c.crop_jpeg)
        evidence.append({"metadata": {
            "schema_version": "7.0", "evidence_id": eid, "observation_id": observation_id,
            "evidence_type": "face_crop", "captured_at": crop_at, "source_frame_id": frame_id,
            "source_bbox_normalized": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}, "content_type": "image/jpeg",
            "width": width, "height": height, "size_bytes": len(c.crop_jpeg),
            "sha256": "sha256:" + hashlib.sha256(c.crop_jpeg).hexdigest(),
            "slot": c.slot, "yaw": float(c.yaw), "pitch": float(c.pitch), "roll": float(c.roll),
            "quality": quality}, "part_name": name})
        embeddings.append({
            "schema_version": "7.0", "embedding_id": str(uuid.uuid5(ns, f"embedding:{c.candidate_id}")),
            "observation_id": observation_id, "evidence_id": eid, "profile_id": PROFILE,
            "kind": "face", "vector": [float(x) for x in c.embedding],
            "quality": float(c.score), "captured_at": crop_at, "source_frame_id": frame_id,
            "model_id": "adaface-ir101", "model_version": "v18.1",
            "preprocessing_id": "adaface-112-aligned", "normalization": "l2",
            "enrollment_session_id": sid})
    slots = [s for s in SLOT_ORDER if any(c.slot == s for c in approved)]
    manifest = {
        "protocol_version": "1.0", "package_id": package_id_for(sid),
        "deployment_id": deployment_id,
        "observation": {
            "schema_version": "7.0", "observation_id": observation_id,
            "deployment_id": deployment_id, "camera_id": camera_id,
            "config_revision": config_revision, "stream_session_id": None, "use_case_id": None,
            "event_type": "face_enrollment", "observed_at": captured,
            "started_at": _utc(started_at), "ended_at": captured,
            "enrollment": {"session_id": sid, "slots": slots, "crop_count": len(approved)},
            "evidence_ids": [e["metadata"]["evidence_id"] for e in evidence],
            "embedding_ids": [e["embedding_id"] for e in embeddings]},
        "evidence": evidence, "embeddings": embeddings}
    return manifest, parts


def _multipart(manifest, parts):
    boundary = "sentry-enroll-" + manifest["package_id"].replace("-", "")
    chunks = [f"--{boundary}\r\nContent-Disposition: form-data; name=\"manifest\"\r\n"
              "Content-Type: application/json\r\n\r\n".encode("ascii"),
              canonical_json_bytes(manifest), b"\r\n"]
    for name, body in parts.items():
        chunks.extend([f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; "
                       f"filename=\"{name}.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n".encode("ascii"),
                       body, b"\r\n"])
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class SubmitResult(NamedTuple):
    status: int   # last HTTP status, 0 if never answered
    ok: bool      # package durably stored (201) or already stored (200), ack verified
    reason: str   # stored|duplicate|conflict|invalid|not_retryable|bad_ack|exhausted


def _check_ack(payload, manifest, expected):
    """Copy of the live client's acknowledgement check."""
    if not isinstance(payload, dict) or payload.get("status") != expected:
        return False
    if payload.get("package_id") != manifest["package_id"]:
        return False
    if payload.get("deployment_id") != manifest["deployment_id"]:
        return False
    want = [("observation", manifest["observation"]["observation_id"]),
            *(("evidence", e["metadata"]["evidence_id"]) for e in manifest["evidence"]),
            *(("embedding", e["embedding_id"]) for e in manifest["embeddings"])]
    rows = payload.get("sequences") or []
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        return False
    got = [(r.get("object_type"), r.get("object_id")) for r in rows]
    seqs = [r.get("sequence") for r in rows]
    if got != want or not seqs or not all(isinstance(q, int) and not isinstance(q, bool) for q in seqs):
        return False
    return seqs == list(range(seqs[0], seqs[0] + len(seqs)))


def submit(socket_path, manifest, parts, sleep=time.sleep) -> SubmitResult:
    """POST /v1/packages.
    200 duplicate / 201 durable: ok only if the acknowledgement matches the manifest (else bad_ack,
    not retried). 409 conflict and other 4xx (invalid) are final. 429/503 retry only when the
    error body says retryable: true; an unparseable body counts as not retryable and stops.
    Timeouts and connection errors retry. Delays 0.25..4 s, at most 6 attempts, then exhausted."""
    body, ctype = _multipart(manifest, parts)
    status = 0
    for attempt in range(MAX_ATTEMPTS):
        if attempt:
            sleep(RETRY_DELAYS[attempt - 1])
        conn = _UnixConn(socket_path, REQUEST_TIMEOUT)
        try:
            conn.request("POST", "/v1/packages", body=body, headers={
                "Content-Type": ctype, "Content-Length": str(len(body))})
            resp = conn.getresponse()
            data = resp.read(MAX_RESPONSE_BYTES + 1)
            status = resp.status
        except (OSError, http.client.HTTPException):
            status = 0
            continue
        finally:
            conn.close()
        try:
            payload = json.loads(data) if len(data) <= MAX_RESPONSE_BYTES else None
        except ValueError:
            payload = None
        if status in (200, 201):
            expected = "duplicate" if status == 200 else "durable"
            if _check_ack(payload, manifest, expected):
                return SubmitResult(status, True, "duplicate" if status == 200 else "stored")
            return SubmitResult(status, False, "bad_ack")
        error = payload.get("error") if isinstance(payload, dict) else None
        retryable = isinstance(error, dict) and error.get("retryable") is True
        if status in RETRYABLE and retryable:
            continue
        if status in RETRYABLE:
            return SubmitResult(status, False, "not_retryable")
        return SubmitResult(status, False, "conflict" if status == 409 else "invalid")
    return SubmitResult(status, False, "exhausted")
