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


def test_enrollment_embedding_without_presence_only_for_enrollment(tmp_path):
    manifest = example()
    parts = example_parts(manifest)
    # Same embeddings, but under a person_feature_sample observation: invalid.
    obs = manifest["observation"]
    obs["event_type"] = "person_feature_sample"
    obs.pop("enrollment")
    obs.update({"presence_id": str(uuid.uuid4()), "track_id": "7", "kind": "face",
                "profile_id": "adaface-ir101-v18.1", "quality": 0.9,
                "sample_reason": "first_qualified", "use_case_id": "identity-1"})
    with pytest.raises(Exception):
        new_store(tmp_path).accept(manifest, parts)
    # Duplicate and conflict behave as in Store.
    ok = example()
    store = new_store(tmp_path)
    assert store.accept(ok, example_parts(ok))[0] == 201
    assert store.accept(ok, example_parts(ok))[0] == 200
    ok["observation"]["enrollment"]["slots"] = ["front"]
    assert store.accept(ok, example_parts(ok))[0] == 409
    # Normal embedding with presence_id and use_case_id still validates alone.
    normal = copy.deepcopy(example()["embeddings"][0])
    normal["presence_id"] = str(uuid.uuid4())
    normal["use_case_id"] = "identity-1"
    validator("embedding.schema.json").validate(normal)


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
