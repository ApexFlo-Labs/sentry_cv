"""V9 desired-state input and final enrollment output through CV's shared scheduler."""

import copy
import datetime
import importlib.util
import json
import socketserver
import sys
import threading
import uuid
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from enrollment import package
from enrollment.slots import Candidate
from enrollment_handoff import EnrollmentHandoffServer

CI = Path(__file__).resolve().parents[2]
SCHEMAS = CI / "runtime/image_schema_v9_hos"
sys.path.insert(0, str(CI / "../v8code"))
sys.path.insert(0, str(CI / "runtime"))
from pipeline.sentinel_v8_handoff import V8HandoffScheduler  # noqa: E402
from traffic_pilot_runtime.desired_state import DesiredStateValidator  # noqa: E402

SPEC = importlib.util.spec_from_file_location("v9_contract_tools", SCHEMAS / "contract_tools.py")
CONTRACT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONTRACT)


@pytest.fixture
def enrollment():
    desired = json.loads((SCHEMAS / "desired-state.example.json").read_text())
    camera = desired["cameras"][0]
    camera["enrollment"] = {"session_id": str(uuid.uuid4()), "expires_at": "2026-12-12T14:00:00Z"}
    desired["cameras"] = [camera]
    return desired


@pytest.fixture
def manifest(enrollment):
    camera, = enrollment["cameras"]
    session = SimpleNamespace(session_id=camera["enrollment"]["session_id"])
    captured = datetime.datetime(2026, 12, 12, 13, 59, tzinfo=datetime.timezone.utc).timestamp()
    crops = []
    for i, slot in enumerate(("front", "front", "front", "left_30", "right_30", "left_60")):
        ok, jpeg = cv2.imencode(".jpg", np.full((32, 40, 3), i * 24, np.uint8))
        assert ok
        vector = np.zeros(512, np.float32)
        vector[i] = 1
        crops.append(Candidate(
            str(uuid.uuid4()), slot, jpeg.tobytes(), None, vector, 0, 0, 0,
            {"score": .8, "mirror_cos": .9, "detector_confidence": .99, "sharpness": 90, "ada_norm": 22},
            .8, frame_pts=i, bbox_norm=(.2, .2, .6, .6), captured_at=captured + i,
        ))
    return package.build_package(session, camera["camera_id"], enrollment["deployment_id"], enrollment["revision"],
                                 crops, started_at=captured, ended_at=captured + 10)


def test_v9_enrollment_and_window_inputs_keep_their_fields(enrollment, tmp_path):
    camera, = enrollment["cameras"]
    secret = tmp_path / f"{camera['camera_id']}.url"
    secret.write_text("rtsp://test.invalid/fixture\n")
    camera["source"] = f"file:{secret}"
    binding = next(b for b in camera["bindings"] if b["app"] == "scene_windows")
    binding.pop("scene_windows", None)
    target = tmp_path / "desired.json"
    target.write_text(json.dumps(enrollment))
    validator = DesiredStateValidator(tmp_path)
    # Use the fixture's temp secret directory with the same filename policy.
    source_schema = validator.schema["$defs"]["camera"]["properties"]["source"]
    source_schema["pattern"] = r"^file:/.*\.url$"
    desired = validator.load(target)
    assert desired.contract == "sentry-v9-hos"
    assert desired.cameras[0].enrollment == camera["enrollment"]
    resolved = next(b for b in desired.cameras[0].config["v8"]["bindings"] if b["app"] == "scene_windows")
    assert resolved["scene_windows"] == {"window_seconds": 4,
                                        "semantic_samples_per_window": 4, "action_enabled": True}  # default 4 (user 2026-12-22)
    invalid = copy.deepcopy(enrollment)
    window = next(b for b in invalid["cameras"][0]["bindings"] if b["app"] == "scene_windows")
    window["scene_windows"] = {"window_seconds": 2, "start_interval_seconds": 1}
    with pytest.raises(ValueError, match="overlapping"):
        validator.validate(invalid)


def test_v9_enrollment_output_matches_management_validator(manifest, enrollment):
    data, parts = manifest
    CONTRACT.validate_enrollment_package(data, parts, enrollment)
    assert data["observation"]["stream_session_id"] is None
    assert "source_frame_id" not in data["observation"]
    assert all(item["profile_id"] == "adaface-ir101-int8-v1" for item in data["embeddings"])
    invalid = copy.deepcopy(data)
    invalid["embeddings"][0]["vector"][1] = .9
    with pytest.raises(ValueError, match="unit|norm"):
        CONTRACT.validate_enrollment_package(invalid, parts, enrollment)


def test_final_package_uses_shared_scheduler_and_waits_for_v9_ack(manifest, enrollment, tmp_path, monkeypatch):
    data, parts = manifest
    state = {"request": None}

    class FakeAgent(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            mail = BytesParser(policy=default).parsebytes(
                b"Content-Type: " + self.headers["Content-Type"].encode("ascii") + b"\r\n\r\n" + raw)
            received = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
                        for p in mail.iter_parts()}
            wire = json.loads(received.pop("manifest"))
            assert self.path == "/v9/packages"
            CONTRACT.validate_enrollment_package(wire, received, enrollment)
            state["request"] = wire
            objects = ([("observation", wire["observation"]["observation_id"])]
                       + [("evidence", e["metadata"]["evidence_id"]) for e in wire["evidence"]]
                       + [("embedding", e["embedding_id"]) for e in wire["embeddings"]])
            ack = {"status": "durable", "package_id": wire["package_id"], "deployment_id": wire["deployment_id"],
                   "sequences": [{"sequence": i, "object_type": kind, "object_id": identifier}
                                 for i, (kind, identifier) in enumerate(objects, start=1)]}
            body = json.dumps(ack).encode()
            self.send_response(201)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    monkeypatch.setenv("ENROLL_HANDOFF_SOCKET", str(tmp_path / "cv.sock"))
    with socketserver.UnixStreamServer(str(tmp_path / "agent.sock"), FakeAgent) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        scheduler = V8HandoffScheduler({}, str(tmp_path / "agent.sock"), tmp_path / "status.json").start()
        ingress = EnrollmentHandoffServer(scheduler)
        try:
            assert package.submit(data, parts) == package.SubmitResult(201, True, "durable")
            assert state["request"] == data
            assert len(scheduler.workers) == 4
        finally:
            scheduler.close()
            ingress.close()
            server.shutdown()
            thread.join(2)


@pytest.mark.parametrize("fallback", [True, False])
def test_explicit_scene_window_outputs_match_v9_examples(fallback):
    import scene_windows
    from pipeline.v8_events import V8EventPipeline, utc

    example = json.loads((SCHEMAS / "scene-window.example.json").read_text())
    binding = example["binding"]
    reference = example["analysed"]["observation"]
    pipeline = V8EventPipeline.__new__(V8EventPipeline)
    pipeline.config = {"deployment_id": reference["deployment_id"], "config_revision": reference["config_revision"]}
    pipeline.camera_id = reference["camera_id"]
    pipeline.frame_base = pipeline.camera_id
    pipeline.session_id = reference["stream_session_id"]
    pipeline.telemetry = None
    pipeline._scene_capacity = lambda _: True
    accepted = []

    def persist(observation, evidence=(), embeddings=()):
        accepted.append({"observation": observation, "evidence": [meta for meta, _ in evidence],
                         "embeddings": embeddings})

    pipeline._persist = persist
    plan = scene_windows.V9Plan(binding["use_case_id"], reference["config_revision"],
                               reference["stream_session_id"], 2_000_000_000, 2_000_000_000, 1, True,
                               ((None, None),))
    frame = np.zeros((224, 398, 3), dtype=np.uint8)
    window = scene_windows.V9Window(plan, str(uuid.uuid4()), 1_000_000_000, 3_000_000_000,
                                   1_000_000_000, 1_796_200_000_000_000_000, 1, 1,
                                   ((1_000_000_000, 1_796_200_000_000_000_000, frame),))
    vector = np.zeros(768, dtype=np.float32)
    vector[0] = 1.
    scores = np.full(174, 1 / 174, dtype=np.float64)
    clip = None if fallback else (b"mp4 payload stand-in", 0, 3_100_000_000, 1920, 1080)
    scene_windows._emit_v9_window(pipeline, window, clip,
                                  [(None, None, [(1_000_000_000, vector)], scores, [1_000_000_000] * 16)], utc)
    event, = accepted
    CONTRACT.validate_window(event, binding)
    assert event["evidence"][0]["evidence_type"] == ("frame" if fallback else "clip")
