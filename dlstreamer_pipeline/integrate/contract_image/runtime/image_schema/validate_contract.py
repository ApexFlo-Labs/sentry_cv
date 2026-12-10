"""Validate the self-contained Sentry V8 CV/delivery-agent contract."""

import copy
import hashlib
import json
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator, FormatChecker


ROOT = Path(__file__).resolve().parent
FORMATS = FormatChecker()


def read_json(name):
    return json.loads((ROOT / name).read_text())


def check(schema, instance):
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema, format_checker=FORMATS).validate(instance)


contract = yaml.safe_load((ROOT / "sentry-v8-contract.yaml").read_text())
release = yaml.safe_load((ROOT / "release.yaml").read_text())
schemas = {path.name: read_json(path.name) for path in ROOT.glob("*.schema.json")}

assert contract["name"] == "sentry-v8"
assert contract["schemaVersion"] == "8.0"
assert contract["wireSchemaVersion"] == "7.0"
assert contract["compatibility"]["controlPlaneIngestChanged"] is False
assert contract["imageRegistration"]["contractVersion"] == "8.0"
assert all((ROOT / filename).is_file() for filename in contract["schemas"].values())

desired = read_json("desired-state.example.json")
check(schemas["desired-state.schema.json"], desired)
assert desired["contract"] == "sentry-v8"
assert desired["schema_version"] == "8.0"
assert desired["edge_id"] == desired["deployment_id"]
desired_without_fps = copy.deepcopy(desired)
desired_without_fps["cameras"][0].pop("fps")
check(schemas["desired-state.schema.json"], desired_without_fps)
assert schemas["desired-state.schema.json"]["$defs"]["camera"]["properties"]["fps"]["default"] == 8
configured_fps = contract["retention"]["physicalBox"]["configuredFPS"]
assert configured_fps["defaultPerCamera"] == 8
assert configured_fps["aggregateFormula"] == "sum_of_effective_camera_fps"
assert configured_fps["fixedAggregateMaximum"] is None

events = read_json("observation-examples.json")
for event in events:
    check(schemas["observation.schema.json"], event)
check(schemas["evidence.schema.json"], read_json("evidence.example.json"))
check(schemas["multi-box-delivery.schema.json"], read_json("multi-box-delivery.example.json"))

example = read_json("delivery-agent-package.example.json")
manifest_schema = copy.deepcopy(schemas["delivery-agent-package.schema.json"])
manifest_schema["properties"]["observation"] = {"type": "object"}
manifest_schema["properties"]["evidence"]["items"]["properties"]["metadata"] = {"type": "object"}
manifest_schema["properties"]["embeddings"]["items"] = {"type": "object"}
check(manifest_schema, example["manifest"])
check(schemas["delivery-agent-acknowledgement.schema.json"], example["durable_acknowledgement"])
check(schemas["delivery-agent-status.schema.json"], {
    "deployment_id": "north-yard", "outbox_used_bytes": 1024,
    "outbox_max_bytes": 2147483648, "states": {
        "pending": 2, "acked": 0, "dead_letter": 0, "skip_pending": 0,
        "skipped": 0, "resolved_by_remote_receipt": 0,
    },
    "pending_record_count": 2, "pending_package_count": 1,
    "oldest_pending_sequence": 44, "oldest_pending_age_seconds": 1.5,
    "highest_contiguous_sequence": 43, "highest_received_sequence": 43,
    "last_durable_package_at": 1790848802.0, "last_upload_at": None,
    "connection_state": "offline", "last_error_code": "ConnectError:offline",
    "stream_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb", "delivery_paused": False,
})
for status, code, retryable in (
    (409, "package_id_conflict", False),
    (429, "outbox_full", True),
    (503, "durability_unavailable", True),
):
    check(schemas["delivery-agent-error.schema.json"], {
        "error": {"code": code, "message": f"HTTP {status}", "retryable": retryable}
    })

manifest = example["manifest"]
observation = manifest["observation"]
check(schemas["observation.schema.json"], observation)
for item in manifest["evidence"]:
    check(schemas["evidence.schema.json"], item["metadata"])
for embedding in manifest["embeddings"]:
    check(schemas["embedding.schema.json"], embedding)
assert manifest["deployment_id"] == observation["deployment_id"]
assert len({item["part_name"] for item in manifest["evidence"]}) == len(manifest["evidence"])
for item in manifest["evidence"]:
    metadata = item["metadata"]
    assert metadata["observation_id"] == observation["observation_id"]
    assert metadata["evidence_id"] in observation.get("evidence_ids", [])
for embedding in manifest["embeddings"]:
    assert embedding["observation_id"] == observation["observation_id"]

ack = example["durable_acknowledgement"]
assert ack["package_id"] == manifest["package_id"]
assert ack["deployment_id"] == manifest["deployment_id"]
assert [row["sequence"] for row in ack["sequences"]] == list(
    range(ack["sequences"][0]["sequence"], ack["sequences"][0]["sequence"] + len(ack["sequences"]))
)
expected_objects = [
    ("observation", observation["observation_id"]),
    *(("evidence", item["metadata"]["evidence_id"]) for item in manifest["evidence"]),
    *(("embedding", item["embedding_id"]) for item in manifest["embeddings"]),
]
assert [(row["object_type"], row["object_id"]) for row in ack["sequences"]] == expected_objects

# Fixed digest vector: canonical manifest, then NUL/name/NUL/raw bytes in
# manifest evidence order. Multipart boundaries never enter this calculation.
canonical = json.dumps(
    manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
).encode()
digest = hashlib.sha256(canonical)
digest.update(b"\0evidence_0\0example-evidence-bytes")
assert digest.hexdigest() == "9c9d07ab8089dfc19348dc729065040734bd1e90e56537e7f57152a72ba4041b"

handoff = (ROOT / "DELIVERY_AGENT_IMAGE_HANDOFF.md").read_text()
normalized_handoff = " ".join(handoff.split())
for phrase in (
    "must never mount", "POST /v1/packages", "one serialized SQLite writer",
    "strict sequence order", "Redis absent", "Control-plane release steps",
    "Never run the same deployment on two boxes concurrently",
    "package digest is exactly SHA-256", "mode `0660`",
    "exactly one deployment-scoped handoff scheduler",
    "Delays before attempts 2–6 are exactly 250 ms",
    "Exact queue limits, event tiers, reserved capacity, and coalescing",
    "retention clock starts at the agent's durable",
):
    assert phrase in normalized_handoff, f"missing handoff requirement: {phrase}"

handoff_contract = contract["delivery"]["cvRuntimeHandoff"]
assert handoff_contract["version"] == "1.0"
assert handoff_contract["transport"] == "HTTP_over_Unix_domain_socket"
assert handoff_contract["socket"] == {
    "env": "SENTINEL_DELIVERY_AGENT_SOCKET",
    "value": "/run/sentinel-delivery/agent.sock",
    "ownerUid": 10001,
    "ownerGid": 10001,
    "mode": "0660",
    "requestTimeoutSeconds": 30,
    "maximumRequestBytes": 67108864,
    "maximumSimultaneousHandoffs": 4,
}
assert handoff_contract["producerScheduler"] == {
    "scope": "exactly_one_shared_scheduler_per_deployment_runtime",
    "perCameraRetryQueues": "forbidden",
    "boundedMemory": True,
    "maximumInFlightHandoffs": 4,
    "priorityPolicy": {
        "authority": "CV_production_policy",
        "requiredGuarantees": [
            "optional_or_replaceable_work_must_not_starve_non_replaceable_facts",
            "coalesce_or_drop_optional_work_before_rejecting_non_replaceable_work",
            "never_cancel_an_in_flight_handoff",
            "rejected_work_is_reported_and_never_claimed_as_produced",
        ],
        "tuningNotInContract": [
            "event_tier_mapping", "queue_package_limit", "queue_byte_limit",
            "reserved_capacity", "coalescing_keys",
        ],
    },
    "queueFullAction": "reject_new_package_and_report_delivery_backpressure_without_claiming_it_was_produced",
    "retryPolicy": {
        "totalAttempts": 6,
        "delaysMilliseconds": [250, 500, 1000, 2000, 4000],
        "retryOn": [
            "network_error", "request_timeout", "HTTP_429_with_retryable_true",
            "HTTP_503_with_retryable_true",
        ],
        "retryPayload": "exact_same_package_id_manifest_and_evidence_bytes",
        "nonRetryable": [
            "HTTP_200_duplicate", "HTTP_201_durable", "HTTP_409", "other_4xx",
            "retryable_false",
        ],
        "exhaustedAction": "report_delivery_handoff_exhausted_release_memory_and_do_not_claim_produced",
    },
}
status_states = schemas["delivery-agent-status.schema.json"]["properties"]["states"]
assert set(status_states["required"]) == {
    "pending", "acked", "dead_letter", "skip_pending", "skipped",
    "resolved_by_remote_receipt",
}
assert "open_or_write_the_delivery_SQLite_database" in handoff_contract["cvRuntimeMustNot"]
assert contract["delivery"]["multiBoxProtocol"]["owner"] == "delivery_agent_sidecar"
assert contract["delivery"]["multiBoxProtocol"]["sending"]["maximumInFlightRequests"] == 1
assert contract["delivery"]["multiBoxProtocol"]["connectsToRedis"] is False
assert contract["resources"]["forbiddenCvRuntimeMounts"] == ["/state"]

expected_capabilities = {
    "hardware_profile": "intel-285h",
    "wire_schema_version": "7.0",
    "multi_box_delivery": "7.0",
    "delivery_agent_protocol": "1.0",
    "face_enrollment": "1.0",
}
assert contract["imageRegistration"]["capabilities"] == expected_capabilities
assert release["capabilities"] == expected_capabilities
assert release["contract"] == "sentry-v8"
assert release["verification"]["static_contract"] == "passed"
edge_retention = contract["retention"]["edgeOutbox"]
assert edge_retention["ageMeasuredFrom"] == "durable_outbox_created_at"
assert edge_retention["observedAtUse"] == (
    "event_timeline_and_control_plane_retention_only_never_edge_outbox_expiration"
)

# ---- scene-window extension (draft 2026-12-01): one window = its SigLIP2 vectors + ALL action scores + its clip ----
from datetime import datetime

from jsonschema import ValidationError


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def rejected(schema, instance):
    try:
        Draft202012Validator(schema, format_checker=FORMATS).validate(instance)
    except ValidationError:
        return True
    return False


sw = read_json("scene-window.example.json")
ext = contract["sceneWindows"]
action_profile = next(p for p in contract["actionProfiles"] if p["profile_id"] == "videomae-small-ssv2-v1")
assert action_profile["normalization"] == "softmax"
assert all(p["profile_id"] != "videomae-small-ssv2-v1" for p in contract["embeddingProfiles"])  # not an embedding
dims = {p["profile_id"]: p["dim"] for p in contract["embeddingProfiles"]}
ds_window = copy.deepcopy(desired)
ds_window["cameras"][0]["bindings"].append(sw["binding"])
check(schemas["desired-state.schema.json"], ds_window)  # a plain 8.0 scene_search binding
no_interval = copy.deepcopy(ds_window)
del no_interval["cameras"][0]["bindings"][-1]["sample_interval_seconds"]
check(schemas["desired-state.schema.json"], no_interval)  # the interval is optional now
extra = copy.deepcopy(ds_window)
extra["cameras"][0]["bindings"][-1]["scene_windows"] = {"window_seconds": 4}
assert rejected(schemas["desired-state.schema.json"], extra)  # windows are not described in the desired state
assert "scene_windows" not in json.dumps(schemas["desired-state.schema.json"])

obs = copy.deepcopy(sw["analysed"]["observation"])
obs["action"]["scores"] = [1.0 / action_profile["dim"]] * action_profile["dim"]  # ALL scores (softmax), label order
check(schemas["observation.schema.json"], obs)
check(schemas["observation.schema.json"], sw["skipped"])
start, end = utc(obs["window"]["started_at"]), utc(obs["window"]["ended_at"])
assert start < end
evidence_by_id = {e["evidence_id"]: e for e in sw["analysed"]["evidence"]}
assert set(evidence_by_id) == set(obs["evidence_ids"])
for e in sw["analysed"]["evidence"]:
    check(schemas["evidence.schema.json"], e)
    assert e["observation_id"] == obs["observation_id"]
clips = [e for e in sw["analysed"]["evidence"] if e["evidence_type"] == "clip"]
assert len(clips) == 1
clip = clips[0]
assert utc(clip["clip_started_at"]) <= start and utc(clip["clip_ended_at"]) >= end  # the clip covers the whole window
assert len(sw["analysed"]["evidence"]) == 1  # the window sends its clip, no extra picture
fallback = sw["clip_fallback_frame_example"]  # only when the clip cannot be made
check(schemas["evidence.schema.json"], fallback)
assert start <= utc(fallback["captured_at"]) <= end
frames = [fallback]
embeddings = copy.deepcopy(sw["analysed"]["embeddings"])
assert [e["embedding_id"] for e in embeddings] == obs["embedding_ids"]
for e in embeddings:
    n = dims[e["profile_id"]]
    e["vector"] = [(1.0 / n) ** 0.5] * n
    check(schemas["embedding.schema.json"], e)
    assert abs(sum(v * v for v in e["vector"]) - 1) < 1e-6  # the delivery agent accepts L2-normalized embeddings only
    assert e["observation_id"] == obs["observation_id"] and e["evidence_id"] in evidence_by_id
    assert start <= utc(e["captured_at"]) <= end  # every vector comes from a frame inside the window
    assert e["evidence_id"] == clip["evidence_id"]  # ... and that frame is inside the clip
    assert e["source_frame_id"] == obs["source_frame_id"]  # children share the event's frame id (agent rule)
semantic = [e for e in embeddings if e["kind"] == "semantic"]
assert len(semantic) == len(embeddings) >= 1  # vectors per window: a CV setting
a = obs["action"]
assert start <= utc(a["frames_started_at"]) < utc(a["frames_ended_at"]) <= end  # the action frames are the window's
assert abs(sum(a["scores"]) - 1) < 1e-6 and len(a["scores"]) == action_profile["dim"]  # ALL scores, never a filtered list
# what must be refused
bad = copy.deepcopy(obs); bad["action"]["scores"] = bad["action"]["scores"][:5]
assert rejected(schemas["observation.schema.json"], bad)  # top-5 only: refused
bad = copy.deepcopy(sw["skipped"]); bad["action"] = obs["action"]
assert rejected(schemas["observation.schema.json"], bad)  # no action scores on a skipped window
bad = copy.deepcopy(semantic[0]); bad["profile_id"] = "videomae-small-ssv2-v1"
assert rejected(schemas["embedding.schema.json"], bad)  # action scores are not an embedding profile
bad = copy.deepcopy(semantic[0]); bad["normalization"] = "softmax"
assert rejected(schemas["embedding.schema.json"], bad)
bad = copy.deepcopy(obs); del bad["window"]
assert rejected(schemas["observation.schema.json"], bad)  # trigger window needs its window
bad = copy.deepcopy(obs); bad["trigger"] = "interval"
assert rejected(schemas["observation.schema.json"], bad)  # a window only with trigger window
bad = copy.deepcopy(sw["skipped"]); bad["evidence_ids"] = [clip["evidence_id"]]
assert rejected(schemas["observation.schema.json"], bad)  # a skipped window carries nothing
bad = copy.deepcopy(obs); bad["embedding_ids"] = []
assert rejected(schemas["observation.schema.json"], bad)  # an analysed window carries its vectors
bad = copy.deepcopy(clip); bad["content_type"] = "image/jpeg"
assert rejected(schemas["evidence.schema.json"], bad)
bad = copy.deepcopy(frames[0]); bad["content_type"] = "video/mp4"
assert rejected(schemas["evidence.schema.json"], bad)
assert ext["skippedWindow"] == "reported_with_status_skipped_pressure_and_no_evidence_or_embeddings"
assert contract["compatibility"]["sceneWindowExtension"]["producedOnlyForSceneSearchCameras"] is True


# action labels for management: the file the contract names, 174 labels, hash as in actionProfiles
import hashlib as _h, json as _j, re as _r
_here = Path(__file__).resolve().parent
_lab = _here / "action-profiles" / "videomae-small-ssv2-v1.labels.json"
_raw = _lab.read_bytes()
_want = _r.search(r"labels-json-sha256-([0-9a-f]{64})", (_here / "sentry-v8-contract.yaml").read_text()).group(1)
assert _h.sha256(_raw).hexdigest() == _want, "action labels file does not match the contract hash"
assert sorted(map(int, _j.loads(_raw))) == list(range(174)), "action labels: keys must be 0..173"
assert (_here / "ACTION_SCORES.md").exists(), "ACTION_SCORES.md missing"

# ---- face enrollment draft extension (2026-12-10) ----
enroll = read_json("face-enrollment.example.json")
check(schemas["observation.schema.json"], enroll["observation"])
for item in enroll["evidence"]:
    check(schemas["evidence.schema.json"], item["metadata"])
for item in enroll["embeddings"]:
    check(schemas["embedding.schema.json"], item)
check(manifest_schema, enroll)
assert contract["faceEnrollment"]["package"]["event_type"] == "face_enrollment"
assert "face_enrollment_capture" in contract["boundary"]["edge"]
assert contract["imageRegistration"]["capabilities"]["face_enrollment"] == "1.0"
assert contract["schemas"]["enrollmentLive"] == "enrollment-live.schema.json"
Draft202012Validator.check_schema(schemas["enrollment-live.schema.json"])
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


normal = normal_person_package()
check(manifest_schema, normal)
check(schemas["observation.schema.json"], normal["observation"])
check(schemas["embedding.schema.json"], normal["embeddings"][0])
for field in ("presence_id", "use_case_id"):
    # embedding.schema.json alone refuses a non-enrollment embedding without the field
    bad = copy.deepcopy(normal["embeddings"][0]); del bad[field]
    assert rejected(schemas["embedding.schema.json"], bad), field
    # so does the package schema, at exactly that embedding
    bad = copy.deepcopy(normal); del bad["embeddings"][0][field]
    errors = list(Draft202012Validator(manifest_schema, format_checker=FORMATS).iter_errors(bad))
    assert errors and all(list(e.path) == ["embeddings", 0] and field in e.message for e in errors), field
# every embedding of the other profiles is also refused without them
for profile, kind, size in (("transreid-ssl-v18.1", "body", 384), ("siglip2-base-v1", "semantic", 768)):
    other = copy.deepcopy(normal["embeddings"][0])
    other.update(profile_id=profile, kind=kind, vector=[1.0] + [0.0] * (size - 1))
    if kind == "semantic":
        del other["quality"]; other["presence_id"] = None
    check(schemas["embedding.schema.json"], other)
    for field in ("presence_id", "use_case_id"):
        bad = copy.deepcopy(other); del bad[field]
        assert rejected(schemas["embedding.schema.json"], bad), (profile, field)
# an enrollment embedding is told apart by enrollment_session_id and may not carry presence_id / use_case_id
bad = copy.deepcopy(enroll["embeddings"][0]); bad["presence_id"] = normal["embeddings"][0]["presence_id"]
assert rejected(schemas["embedding.schema.json"], bad)
bad = copy.deepcopy(normal["embeddings"][0]); bad["enrollment_session_id"] = enroll["observation"]["enrollment"]["session_id"]
assert rejected(schemas["embedding.schema.json"], bad)
# an enrollment package whose embeddings lack the session id is refused
bad = copy.deepcopy(enroll); del bad["embeddings"][0]["enrollment_session_id"]
assert rejected(manifest_schema, bad)
# source_frame_id is forbidden on the enrollment observation, required elsewhere
bad = copy.deepcopy(enroll["observation"]); bad["source_frame_id"] = "cam-07:1"
assert rejected(schemas["observation.schema.json"], bad)

print(
    f"PASS: {len(schemas)} schemas, {len(events)} V7 wire examples, V8 desired state, "
    "digest/error/status contracts, bounded local handoff, and single-writer ownership; "
    "scene-window extension (analysed + skipped window, clip, 4 SigLIP2 vectors, all 174 action scores in the event with their label file, 12 refusals)"
)
