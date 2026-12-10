"""Face enrollment draft extension: schemas, example package, live-lane messages."""
import copy
import hashlib
import json
import math
import sys
import uuid
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker, ValidationError

HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parents[1]
SCHEMAS = CONTRACT / "runtime" / "image_schema"
sys.path.insert(0, str(HERE))
from enrollment_store import EnrollmentStore  # noqa: E402

SESSION = "11111111-1111-4111-8111-111111111111"


def load(name):
    return json.loads((SCHEMAS / name).read_text())


def validator(name):
    return Draft202012Validator(load(name), format_checker=FormatChecker())


def example():
    return load("face-enrollment.example.json")


def example_parts(manifest):
    # The example's evidence bytes are generated here so size and digest match.
    parts = {}
    for item in manifest["evidence"]:
        body = (item["part_name"] * 50).encode()
        item["metadata"]["size_bytes"] = len(body)
        item["metadata"]["sha256"] = "sha256:" + hashlib.sha256(body).hexdigest()
        parts[item["part_name"]] = body
    return parts


def new_store(tmp_path):
    return EnrollmentStore(SCHEMAS, tmp_path / "log.jsonl", tmp_path / "status.json", None, 0, 0)


def test_desired_state_accepts_enrollment_block():
    state = json.loads((CONTRACT / "tests/desired_state_2cam_SA.json").read_text())
    check = validator("desired-state.schema.json")
    check.validate(state)
    state["cameras"][0]["enrollment"] = {"session_id": SESSION, "expires_at": "2026-12-10T10:30:00Z"}
    check.validate(state)


def test_desired_state_rejects_bad_block():
    state = json.loads((CONTRACT / "tests/desired_state_2cam_SA.json").read_text())
    check = validator("desired-state.schema.json")
    for bad in ({"session_id": SESSION},
                {"expires_at": "2026-12-10T10:30:00Z"},
                {"session_id": SESSION, "expires_at": "2026-12-10T10:30:00Z", "name": "x"},
                {"session_id": "not-a-uuid", "expires_at": "2026-12-10T10:30:00Z"},
                {"session_id": SESSION, "expires_at": "2026-12-10T10:30:00+05:30"}):
        broken = copy.deepcopy(state)
        broken["cameras"][0]["enrollment"] = bad
        with pytest.raises(ValidationError):
            check.validate(broken)


def test_example_package_valid(tmp_path):
    manifest = example()
    parts = example_parts(manifest)
    status, body = new_store(tmp_path).accept(manifest, parts)
    assert status in (200, 201), body
    observation = manifest["observation"]
    assert observation["event_type"] == "face_enrollment"
    assert "presence_id" not in observation
    assert observation["enrollment"]["crop_count"] == len(manifest["evidence"]) == len(manifest["embeddings"])
    assert all("presence_id" not in e and "use_case_id" not in e for e in manifest["embeddings"])


def normal_person_package():
    """A fully valid person_feature_sample package (one face crop, one adaface embedding)."""
    obs, ev, emb, pres = ("c0000000-0000-4000-8000-000000000001", "c0000000-0000-4000-8000-000000000002",
                          "c0000000-0000-4000-8000-000000000003", "c0000000-0000-4000-8000-000000000004")
    vector = [0.0] * 512
    vector[0] = 1.0
    return {
        "protocol_version": "1.0", "package_id": "c0000000-0000-4000-8000-000000000005",
        "deployment_id": "north-yard",
        "observation": {
            "schema_version": "7.0", "observation_id": obs, "deployment_id": "north-yard",
            "camera_id": "cam-01", "config_revision": 3,
            "stream_session_id": "c0000000-0000-4000-8000-000000000006", "use_case_id": "identity-1",
            "event_type": "person_feature_sample", "observed_at": "2026-12-10T10:00:00Z",
            "source_frame_id": "cam-01:10", "presence_id": pres, "track_id": "7", "kind": "face",
            "profile_id": "adaface-ir101-v18.1", "quality": 0.9, "sample_reason": "first_qualified",
            "evidence_ids": [ev], "embedding_ids": [emb]},
        "evidence": [{"metadata": {
            "schema_version": "7.0", "evidence_id": ev, "observation_id": obs, "evidence_type": "face_crop",
            "captured_at": "2026-12-10T10:00:00Z", "source_frame_id": "cam-01:10",
            "source_bbox_normalized": {"x1": .4, "y1": .2, "x2": .5, "y2": .4}, "content_type": "image/jpeg",
            "width": 224, "height": 256, "size_bytes": 1, "sha256": "sha256:" + "0" * 64},
            "part_name": "evidence_0"}],
        "embeddings": [{
            "schema_version": "7.0", "embedding_id": emb, "observation_id": obs, "use_case_id": "identity-1",
            "evidence_id": ev, "profile_id": "adaface-ir101-v18.1", "kind": "face", "vector": vector,
            "quality": 0.9, "captured_at": "2026-12-10T10:00:00Z", "source_frame_id": "cam-01:10",
            "presence_id": pres, "model_id": "adaface-ir101", "model_version": "v18.1",
            "preprocessing_id": "adaface-112-aligned", "normalization": "l2"}]}


def _errors(manifest, tmp_path):
    return list(new_store(tmp_path).validator.iter_errors(manifest))


@pytest.mark.parametrize("field", ["presence_id", "use_case_id"])
def test_enrollment_embedding_without_presence_only_for_enrollment(tmp_path, field):
    # A fully valid non-enrollment package passes the package schema and the Store path.
    normal = normal_person_package()
    assert _errors(normal, tmp_path) == []
    body = b"x"
    normal["evidence"][0]["metadata"]["size_bytes"] = 1
    normal["evidence"][0]["metadata"]["sha256"] = "sha256:" + hashlib.sha256(body).hexdigest()
    assert new_store(tmp_path).accept(copy.deepcopy(normal), {"evidence_0": body})[0] == 201
    # Delete only that one field from the one embedding: refused, at that embedding.
    del normal["embeddings"][0][field]
    errors = _errors(normal, tmp_path)
    assert errors and all(list(e.path) == ["embeddings", 0] and field in e.message for e in errors)
    with pytest.raises(ValidationError):
        new_store(tmp_path).accept(normal, {"evidence_0": body})
    # The embedding schema alone refuses it too.
    with pytest.raises(ValidationError):
        validator("embedding.schema.json").validate(normal["embeddings"][0])
    # Enrollment form: session id instead; presence_id is refused there.
    enrolled = example()["embeddings"][0]
    validator("embedding.schema.json").validate(enrolled)
    with pytest.raises(ValidationError):
        validator("embedding.schema.json").validate(dict(enrolled, presence_id=str(uuid.uuid4())))


def test_enrollment_store_duplicate_and_conflict(tmp_path):
    ok = example()
    store = new_store(tmp_path)
    assert store.accept(ok, example_parts(ok))[0] == 201
    assert store.accept(ok, example_parts(ok))[0] == 200
    ok["observation"]["enrollment"]["slots"] = ["front"]
    assert store.accept(ok, example_parts(ok))[0] == 409


def test_live_messages():
    check = validator("enrollment-live.schema.json")
    cid = "22222222-2222-4222-8222-222222222222"
    base = {"session_id": SESSION}
    messages = [
        {"type": "enrollment_preview", **base, "camera_id": "cam-07", "seq": 1,
         "captured_at": "2026-12-10T10:00:00Z", "jpeg": "/9j/4AAQ"},
        {"type": "enrollment_status", **base, "camera_id": "cam-07", "seq": 1, "state": "capturing",
         "guidance": "turn_more", "face_box": {"x1": .2, "y1": .2, "x2": .5, "y2": .6},
         "slots": [{"slot": "front", "state": "offered", "candidate_id": cid}, {"slot": "left_30", "state": "empty"}]},
        {"type": "enrollment_candidate", **base, "candidate_id": cid, "slot": "front", "crop_jpeg": "/9j/4AAQ",
         "yaw": 2.0, "pitch": -1.0, "roll": 0.5,
         "quality": {"score": .8, "mirror_cos": .9, "detector_confidence": .95, "sharpness": 120.0, "ada_norm": 21.0}},
        {"type": "enrollment_command_result", **base, "command_id": "c1", "ok": False, "reason": "unknown_candidate"},
        {"type": "approve", **base, "candidate_id": cid, "command_id": "c1"},
        {"type": "reject", **base, "candidate_id": cid, "command_id": "c2"},
        {"type": "finish", **base, "command_id": "c3"},
        {"type": "cancel", **base, "command_id": "c4"},
    ]
    assert {m["type"] for m in messages} == set(
        "enrollment_preview enrollment_status enrollment_candidate enrollment_command_result "
        "approve reject finish cancel".split())
    for message in messages:
        check.validate(message)
        extra = dict(message, surprise=1)
        with pytest.raises(ValidationError):
            check.validate(extra)
    with pytest.raises(ValidationError):
        check.validate({"type": "bogus", **base})


def test_camera_health_enrolling():
    event = next(e for e in load("observation-examples.json") if e["event_type"] == "camera_health")
    event = copy.deepcopy(event)
    event.update({"state": "enrolling", "reason": "enrollment_session"})
    validator("observation.schema.json").validate(event)
    # enrolling only with its own reason
    event["reason"] = "none"
    with pytest.raises(ValidationError):
        validator("observation.schema.json").validate(event)


def test_normal_package_uses_unchanged_store_path(tmp_path):
    pkg = json.loads((SCHEMAS / "delivery-agent-package.example.json").read_text())
    manifest, body = pkg["manifest"], b"x" * 182400
    item = manifest["evidence"][0]["metadata"]
    item["sha256"] = "sha256:" + hashlib.sha256(body).hexdigest()
    status, _ = new_store(tmp_path).accept(manifest, {"evidence_0": body})
    assert status == 201
