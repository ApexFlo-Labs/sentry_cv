"""Delivery and enrollment fault injection against the local V9 build sources."""
import errno
import hashlib
import importlib.util
import json
from multiprocessing import Pipe
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import enrollment_handoff as enrollment_ipc
import enrollment_manager as manager


CI = Path(__file__).resolve().parents[2]
SCHEDULER = Path("v8code/pipeline/sentinel_v8_handoff.py")


@pytest.fixture
def handoff(tmp_path, monkeypatch):
    source = CI.parent / SCHEDULER
    staged = tmp_path / SCHEDULER
    staged.parent.mkdir(parents=True)
    shutil.copyfile(source, staged)
    patch = CI / "v9_delivery_patch.py"
    subprocess.run([sys.executable, str(patch), str(tmp_path)], check=True)
    spec = importlib.util.spec_from_file_location("test_v9_scheduler", staged)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def request(handoff, client, number, event):
    priority, replaceable = client._priority(event)
    return {"size_bytes": 200_000, "priority": priority, "replaceable": replaceable,
            "observed_timestamp": float(number), "manifest": {"package_id": str(number)},
            "semantic_key": handoff._semantic_key(event),
            "camera_id": "cam"}


def test_scene_pressure_leaves_room_for_fire(handoff, tmp_path, monkeypatch):
    monkeypatch.setattr(handoff, "MAX_RETAINED_PACKAGES", 64)
    monkeypatch.setattr(handoff, "MAX_REPLACEABLE_PACKAGES", 32)
    scheduler = handoff.V8HandoffScheduler({}, "", tmp_path / "status.json")
    client = handoff.V8HandoffClient(None, "deployment", "cam")
    scene = {"event_type": "scene_sample", "camera_id": "cam", "use_case_id": "scene", "scope": "full_frame"}
    assert handoff._semantic_key(dict(scene, trigger="interval")) is not None
    for number in range(64):
        window = request(handoff, client, number, dict(scene, trigger="window"))
        assert window["semantic_key"] is None
        assert scheduler._admit(window)[0] == (number < 32)
    assert scheduler.retained_count == 32
    assert scheduler.counters["coalesced"] == 0
    for number in range(64, 96):
        assert scheduler._admit(request(handoff, client, number, {"event_type": "zone_entry"}))[0]
    fire = request(handoff, client, 96, {"event_type": "fire_smoke_suspected"})
    assert scheduler._admit(fire) == (True, "admitted")
    assert scheduler.replaceable_count == 31
    assert scheduler._take().request is fire


def test_status_enospc_preserves_admission_workers_and_recovery(handoff, tmp_path, monkeypatch):
    status = tmp_path / "status.json"
    worker, parent = Pipe()
    scheduler = handoff.V8HandoffScheduler({"cam": parent}, "", status)
    client = handoff.V8HandoffClient(None, "deployment", "cam")
    failing = True
    write_text = Path.write_text

    def write(path, *args, **kwargs):
        if failing and path == status.with_suffix(".tmp"):
            raise OSError(errno.ENOSPC, "injected status write failure")
        return write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write)
    monkeypatch.setattr(scheduler, "_deliver", lambda req: "durable")
    scheduler.start()
    try:
        fire = {"event_type": "fire_smoke_suspected"}
        for number in (1, 2):
            worker.send(request(handoff, client, number, fire))
            assert worker.poll(2)
            assert worker.recv() == {"accepted": True, "reason": "admitted"}
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                with scheduler.condition:
                    if scheduler.retained_count == 0:
                        break
                time.sleep(.01)
            else:
                pytest.fail("admitted delivery did not drain")
            assert scheduler.alive
            failing = False
        assert json.loads(status.read_text())["counters"]["durable"] == 2
    finally:
        scheduler.close()
        worker.close()


@pytest.fixture
def ending_session(tmp_path):
    mgr = manager.EnrollmentManager(tmp_path, tmp_path / "state", write_config=lambda *_: None,
                                    kill_after=5, retry_seconds=0)
    camera = SimpleNamespace(camera_id="cam", source="source")
    desired = SimpleNamespace(deployment_id="deployment", revision=1)
    block = {"session_id": "sid", "expires_at": manager._iso(time.time() - 10)}
    session = manager.Session(camera, block, desired, tmp_path / "status.json", "", 0)
    session.started_at = time.time()
    mgr._sessions["cam"] = session
    return mgr, session


def test_ended_save_failure_returns_camera_and_retries(ending_session, monkeypatch):
    mgr, session = ending_session
    session.proc = SimpleNamespace(poll=lambda: 0)
    session.status_file.write_text(json.dumps({"session_id": "sid", "state": "done"}))
    save = mgr._save
    returned = []

    def fail_write(*_):
        raise OSError(errno.ENOSPC, "injected ended write failure")

    monkeypatch.setattr(mgr, "_save", fail_write)
    monkeypatch.setattr(mgr, "_return_cameras", lambda: returned.append("cam"))
    mgr._step()
    assert "cam" not in mgr._sessions
    assert returned == ["cam"]
    assert mgr._ended["sid"]["state"] == "done"
    monkeypatch.setattr(mgr, "_save", save)
    mgr._step()
    assert mgr._load("ended.json") == mgr._ended


def test_finishing_process_is_stopped_after_grace(ending_session):
    mgr, session = ending_session
    terminated = []
    session.proc = SimpleNamespace(poll=lambda: None, terminate=lambda: terminated.append(True))
    session.status_file.write_text(json.dumps({"session_id": "sid", "state": "finishing"}))
    mgr._step()
    assert terminated == [True]
    session.proc.poll = lambda: -15
    mgr._step()
    assert "cam" not in mgr._sessions
    assert mgr._load("ended.json")["sid"]["reason"] == "supervisor_timeout"
    assert session.forced == ("failed", "supervisor_timeout")


@pytest.mark.parametrize("host_replies", [True, False])
def test_enrollment_ipc_deadline(handoff, tmp_path, monkeypatch, host_replies):
    monkeypatch.setenv("ENROLL_HANDOFF_SOCKET", str(tmp_path / "e.sock"))
    monkeypatch.setattr(handoff, "ENROLLMENT_DELIVERY_TIMEOUT_SECONDS", .02 if host_replies else .2)
    monkeypatch.setattr(enrollment_ipc, "REPLY_TIMEOUT", .2 if host_replies else .02)
    # Keep the host reachable and the request queued, with no delivery worker.
    scheduler = handoff.V8HandoffScheduler({}, "", tmp_path / "status.json")
    server = enrollment_ipc.EnrollmentHandoffServer(scheduler)
    parts = {f"crop{i}": b"jpeg" for i in range(6)}
    manifest = {"protocol_version": "9.0", "package_id": "final",
                "observation": {"event_type": "face_enrollment", "camera_id": "cam",
                                "observed_at": "2026-12-18T00:00:00Z"},
                "evidence": [
                    {"part_name": name,
                     "metadata": {"size_bytes": len(body), "content_type": "image/jpeg",
                                  "sha256": "sha256:" + hashlib.sha256(body).hexdigest()}}
                    for name, body in parts.items()
                ]}
    try:
        assert enrollment_ipc.submit(manifest, parts) == {
            "status": 0, "ok": False, "reason": "delivery_handoff_timeout",
        }
        assert scheduler.retained_count == 1
    finally:
        server.close()

    def no_agent(*_):
        pytest.fail("expired enrollment contacted the agent")

    monkeypatch.setattr(handoff, "_UnixHTTPConnection", no_agent)
    with pytest.raises(RuntimeError, match="delivery_handoff_timeout"):
        scheduler._deliver(scheduler._take().request)
