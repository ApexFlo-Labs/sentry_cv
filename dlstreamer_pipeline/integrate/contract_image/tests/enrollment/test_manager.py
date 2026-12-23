"""Supervisor side of enrollment sessions (Task 7): the camera leaves the live engine, the session process runs, the
camera comes back. Pure: temp dirs, a fake engine thread that answers <cameras file>.applied.json for every cameras
file it sees, the real DesiredStateReloader / dls_entrypoint wrappers, fake session processes (process_cmd hook).
The worker start is replaced by a `sleep` process; nothing touches /tmp/sentinel or /configs."""
import dataclasses
import datetime
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import pytest

_CI = Path(__file__).resolve().parents[2]
for _p in (str(_CI / "runtime"), str(_CI)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dls_entrypoint as dls  # noqa: E402
from enrollment_manager import Session  # noqa: E402
from traffic_pilot_runtime import solution_image_entrypoint as sie  # noqa: E402

CAMS = ("cam-01", "cam-02")


def iso(epoch):
    return datetime.datetime.fromtimestamp(int(epoch), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def wait_for(cond, timeout=15.0, step=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = cond()
        if value:
            return value
        time.sleep(step)
    return cond()


def ids(path):
    return [c["camera_id"] for c in json.loads(Path(path).read_text())["cameras"]]


class FakeEngine(threading.Thread):
    """Watches cameras.generated.json like integrate9 apply_revision and answers <file>.applied.json (ok) after
    `delay` for every new file. history: (time seen, camera ids, sha); acks: {sha: time written}."""

    def __init__(self, path, delay=0.0):
        super().__init__(daemon=True)
        self.path, self.delay = Path(path), delay
        self.history, self.acks = [], {}
        self.stop_event = threading.Event()

    def run(self):
        last = None
        while not self.stop_event.wait(0.02):
            try:
                st = self.path.stat()
                raw = self.path.read_bytes()
            except OSError:
                continue
            key = (st.st_mtime_ns, hashlib.sha256(raw).hexdigest())
            if key == last:
                continue
            last = key
            try:
                cams = [c["camera_id"] for c in json.loads(raw)["cameras"]]
            except ValueError:
                continue
            self.history.append((time.time(), cams, key[1]))
            if self.delay:
                time.sleep(self.delay)
            out = self.path.with_name(self.path.name + ".applied.json")
            tmp = out.with_name(out.name + ".tmp")
            tmp.write_text(json.dumps({"sha": key[1], "ok": True, "failed": [], "no_answer": [], "at": time.time()}))
            os.replace(tmp, out)
            self.acks[key[1]] = time.time()

    def first_seen_with(self, camera_id, after=0.0):
        for t, cams, _ in self.history:
            if t >= after and camera_id in cams:
                return t
        return None


class Rig:
    def __init__(self, tmp, monkeypatch, enabled=True, started=None, engine_delay=0.0, env=None, cams=CAMS):
        self.tmp, self.cams = tmp, cams
        self.starts = []  # (time, camera ids in the file the worker started from)
        for k, v in {"FACE_ENROLLMENT": "1" if enabled else "0", "ENROLL_STATE_DIR": str(tmp / "enroll"),
                     "ENROLL_TICK_SECONDS": "0.05", "ENROLL_RETURN_RETRY_SECONDS": "0.5",
                     "APEXFABRIC_STATE_ROOT": str(tmp / "state"),
                     "ANALYTICS_EVENT_LOG_PATH": str(tmp / "state" / "events.jsonl"), **(env or {})}.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr(dls, "CONFIRM_SECONDS", 5.0)
        self.secrets = tmp / "secrets"
        self.secrets.mkdir()
        for cam in CAMS:
            (self.secrets / f"{cam}.url").write_text(f"rtsp://10.0.0.1/{cam}\n")
        (tmp / "enroll").mkdir()
        if started:
            (tmp / "enroll" / "started.json").write_text(json.dumps(started))
        self.gen = tmp / "gen"
        self.gen.mkdir()
        self.generated = self.gen / "cameras.generated.json"
        self.active = self.gen / "cameras.active.json"
        self.desired_path = tmp / "desired.json"
        self.workers = []

        def fake_start(sup, desired, plan, cameras_file):  # V8 start_or_replace: a stand-in worker process
            started_with = ids(cameras_file)
            self.starts.append((time.time(), started_with))
            if not started_with:  # V8 startup admission: one camera must initialize
                raise RuntimeError("no camera pipeline completed initialization before the startup deadline")
            proc = subprocess.Popen(["sleep", "300"])
            self.workers.append(proc)
            sup.process = proc
            sup.expected_camera_ids = tuple(c.camera_id for c in desired.cameras)
            with sup.state.lock:
                sup.state.worker_running = True
                sup.state.worker_pid = proc.pid
                sup.state.active_revision = desired.revision
                sup.state.active_hash = desired.content_hash
                sup.state.plan = plan.to_dict()

        monkeypatch.setattr(dls, "_start", fake_start)
        self.state = sie.RuntimeState(str(self.desired_path))
        self.sup = sie.WorkerSupervisor(tmp / "repo", self.gen, self.state)
        self.mgr = self.sup._enrollment
        self.cmds = []
        self.mgr.process_cmd = self._cmd
        self.script = None
        args = SimpleNamespace(desired_state=str(self.desired_path), secrets_root=str(self.secrets),
                               generated_dir=str(self.gen), plan_dir=str(tmp / "plans"), poll_seconds=1)
        self.reloader = sie.DesiredStateReloader(args, self.state, self.sup)
        # the schema pins sources to /run/secrets/sentinel/cameras/; the test secrets live in the temp dir
        schema = json.loads(json.dumps(self.reloader.validator.schema).replace(
            "^file:/run/secrets/sentinel/cameras/[A-Za-z0-9._-]+\\\\.url$", "^file:/.+\\\\.url$"))
        assert schema != self.reloader.validator.schema
        self.reloader.validator.validator = jsonschema.Draft202012Validator(
            schema, format_checker=jsonschema.FormatChecker())
        self.engine = FakeEngine(self.generated, engine_delay)
        self.engine.start()

    def _cmd(self, camera, session):
        self.cmds.append((camera.camera_id, session.session_id, time.time()))
        marker = self.tmp / f"proc-{session.session_id}.started"
        prolog = f"import json,os,signal,sys,time; open({str(marker)!r},'w').write(repr(time.time()));"
        return [sys.executable, "-c", prolog + (self.script or "time.sleep(60)").format(status=str(session.status_file),
                                                                                         sid=session.session_id)]

    def desired(self, revision, enroll=None):
        cams = []
        for cam in self.cams:
            item = {"camera_id": cam, "fps": 8, "source": f"file:{self.secrets / (cam + '.url')}",
                    "bindings": [{"app": "people_counting", "geometry_ids": [], "object_types": ["person"],
                                  "scope": "full_frame", "use_case_id": f"pc-{cam}"}]}
            if enroll and cam in enroll:
                item["enrollment"] = enroll[cam]
            cams.append(item)
        return {"contract": "sentry-v9-hos", "schema_version": "9.0", "edge_id": "edge-1", "deployment_id": "edge-1",
                "revision": revision, "cameras": cams}

    def apply(self, revision, enroll=None):
        self.desired_path.write_text(json.dumps(self.desired(revision, enroll)))
        before = self.state.rejected_count
        self.reloader._try_reload()
        return self.state.latest_error if self.state.rejected_count > before else None

    def ended(self):
        try:
            return json.loads((self.tmp / "enroll" / "ended.json").read_text())
        except OSError:
            return {}

    def confirmed_with(self, camera_id):
        """the cameras file has the camera and the engine confirmed exactly that file"""
        try:
            raw = self.generated.read_bytes()
            answer = json.loads(self.generated.with_name(self.generated.name + ".applied.json").read_text())
        except (OSError, ValueError):
            return False
        return camera_id in ids(self.generated) and answer["sha"] == hashlib.sha256(raw).hexdigest()

    def close(self):
        self.sup.stop()
        self.engine.stop_event.set()
        for p in self.workers:
            if p.poll() is None:
                p.kill()


@pytest.fixture
def rig(tmp_path, monkeypatch):
    rigs = []

    def make(first=None, **kw):
        r = Rig(tmp_path, monkeypatch, **kw)
        rigs.append(r)
        assert r.apply(1, first) is None  # first revision: full worker start
        return r
    yield make
    for r in rigs:
        r.close()


def new_block(seconds=600):
    return {"session_id": str(uuid.uuid4()), "expires_at": iso(time.time() + seconds)}


def test_normal_revision_unchanged(rig):
    """FACE_ENROLLMENT=0 and no block: the cameras file is exactly what V8's write_worker_config writes."""
    r = rig(enabled=False)
    assert r.apply(2) is None
    desired = r.reloader.validator.load(r.desired_path)
    expected = r.tmp / "expected.json"
    dls._original_write_worker_config(desired, expected)
    assert r.generated.read_bytes() == expected.read_bytes()
    assert r.active.read_bytes() == expected.read_bytes()
    assert r.state.active_revision == 2 and r.cmds == []


def test_block_removes_camera_from_cameras_file(rig):
    r = rig()
    assert r.apply(2, {"cam-01": new_block()}) is None
    assert ids(r.generated) == ["cam-02"]
    assert r.state.active_revision == 2
    assert wait_for(lambda: r.cmds)
    assert r.cmds[0][0] == "cam-01"


def test_start_waits_for_engine_release(rig):
    """Review Focus 1: the session process starts after, never before, the engine confirmed the file without it."""
    r = rig(engine_delay=1.0)
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    sha = hashlib.sha256(r.generated.read_bytes()).hexdigest()
    marker = r.tmp / f"proc-{block['session_id']}.started"
    assert wait_for(marker.exists)
    assert float(marker.read_text()) >= r.engine.acks[sha]
    assert "cam-01" not in r.engine.history[-1][1]

    # The manager's own guarantee: a pending session does not start until <file>.applied.json has that file's sha.
    mgr = r.mgr
    r.engine.stop_event.set()  # engine silent from now on
    r.engine.join(2)
    block2 = new_block()
    r.desired_path.write_text(json.dumps(r.desired(3, {"cam-02": block2})))
    desired = r.reloader.validator.load(r.desired_path)
    mgr.prepare(desired, mgr.sessions_for(desired))  # cam-01's session: block gone -> stopped
    dls._original_write_worker_config(mgr.filter(desired), r.generated)
    assert ids(r.generated) == ["cam-01"]
    dls._write_whole(r.active, r.generated.read_bytes())
    mgr.after_apply(desired)
    marker2 = r.tmp / f"proc-{block2['session_id']}.started"
    time.sleep(1.0)
    assert not marker2.exists() and all(c[1] != block2["session_id"] for c in r.cmds)
    acked_at = time.time()
    raw = r.generated.read_bytes()
    r.generated.with_name(r.generated.name + ".applied.json").write_text(
        json.dumps({"sha": hashlib.sha256(raw).hexdigest(), "ok": True, "at": acked_at}))
    assert wait_for(marker2.exists)
    assert float(marker2.read_text()) >= acked_at


def test_camera_back_after_exit(rig):
    r = rig()
    r.script = ("time.sleep(0.5); open({status!r}+'.part','w').write(json.dumps({{'session_id': {sid!r}, "
                "'state': 'done', 'reason': None}})); os.replace({status!r}+'.part', {status!r}); sys.exit(0)")
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert wait_for(lambda: r.confirmed_with("cam-01"))
    assert ids(r.active) == ["cam-01", "cam-02"]
    ended = r.ended()[block["session_id"]]
    assert ended["state"] == "done" and ended["camera_id"] == "cam-01"
    assert r.mgr.camera_state("cam-01") is None


def test_ended_id_not_rerun(rig):
    r = rig()
    r.script = "sys.exit(0)"
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert wait_for(lambda: r.confirmed_with("cam-01"))
    n = len(r.cmds)
    assert r.apply(3, {"cam-01": block}) is None  # same session id still in the desired state
    time.sleep(0.5)
    assert len(r.cmds) == n == 1
    assert ids(r.generated) == ["cam-01", "cam-02"] and r.confirmed_with("cam-01")
    assert r.mgr.camera_state("cam-01") is None


def test_revision_during_session_cancels(rig):
    """Review Focus 2: the block disappears mid-session -> process stopped (cancelled / revision_changed) BEFORE the
    engine is given the camera back; camera back without waiting for anything else."""
    r = rig()
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert wait_for(lambda: r.cmds)
    marker = r.tmp / f"proc-{block['session_id']}.started"
    assert wait_for(marker.exists)
    t0 = time.time()
    assert r.apply(3) is None
    ended = r.ended()[block["session_id"]]
    assert (ended["state"], ended["reason"]) == ("cancelled", "revision_changed")
    assert r.confirmed_with("cam-01") and r.state.active_revision == 3
    seen = r.engine.first_seen_with("cam-01", after=t0)
    assert seen is not None and seen >= ended["ended_epoch"]
    assert r.mgr.camera_state("cam-01") is None


def test_source_change_during_session_cancels(rig):
    """The camera's source changes mid-session (same session id): stopped, ended, camera back with the new source."""
    r = rig()
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert wait_for(lambda: r.cmds)
    (r.secrets / "alt").mkdir()
    (r.secrets / "alt" / "cam-01.url").write_text("rtsp://10.0.0.2/cam-01\n")
    d = r.desired(3, {"cam-01": block})
    d["cameras"][0]["source"] = f"file:{r.secrets / 'alt' / 'cam-01.url'}"
    r.desired_path.write_text(json.dumps(d))
    r.reloader._try_reload()
    assert r.state.active_revision == 3
    ended = r.ended()[block["session_id"]]
    assert (ended["state"], ended["reason"]) == ("cancelled", "revision_changed")
    assert r.confirmed_with("cam-01") and len(r.cmds) == 1


def test_new_session_id_replaces_running_session(rig):
    r = rig()
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert wait_for(lambda: r.cmds)
    block2 = new_block()
    assert r.apply(3, {"cam-01": block2}) is None
    ended = r.ended()[block["session_id"]]
    assert (ended["state"], ended["reason"]) == ("cancelled", "revision_changed")
    assert wait_for(lambda: any(c[1] == block2["session_id"] for c in r.cmds))
    assert ids(r.generated) == ["cam-02"]


def test_active_file_excludes_enrolling_camera(rig):
    """Review Focus 3: the file a crash-restarted worker would use (cameras.active.json / _last_good) has no
    enrolling camera."""
    r = rig()
    assert r.apply(2, {"cam-01": new_block()}) is None
    assert ids(r.active) == ["cam-02"]
    desired, _plan, active = r.sup._last_good
    assert Path(active) == r.active and ids(active) == ["cam-02"]


def test_container_restart_mid_session_marks_failed(rig):
    block = new_block()
    r = rig(started={block["session_id"]: {"camera_id": "cam-01", "started_at": iso(time.time() - 60)}})
    ended = r.ended()[block["session_id"]]
    assert (ended["state"], ended["reason"]) == ("failed", "edge_restart")
    assert r.apply(2, {"cam-01": block}) is None
    time.sleep(0.5)
    assert r.cmds == []
    assert ids(r.generated) == ["cam-01", "cam-02"]


def test_two_blocks_rejected(rig):
    r = rig()
    err = r.apply(2, {"cam-01": new_block(), "cam-02": new_block()})
    assert err and ("enrollment_multiple_cameras" in err or "expected at most 1" in err)
    assert r.state.active_revision == 1 and ids(r.generated) == ["cam-01", "cam-02"] and r.cmds == []


def test_disabled_rejects(rig):
    r = rig(enabled=False)
    err = r.apply(2, {"cam-01": new_block()})
    assert err and "face_enrollment_disabled" in err
    assert r.state.active_revision == 1 and ids(r.generated) == ["cam-01", "cam-02"] and r.cmds == []


def test_expires_too_far_rejected(rig):
    r = rig()
    err = r.apply(2, {"cam-01": new_block(31 * 60)})
    assert err and "enrollment_expires_too_far" in err
    assert r.state.active_revision == 1 and ids(r.generated) == ["cam-01", "cam-02"] and r.cmds == []


def test_readiness_enrolling(rig):
    r = rig()
    r.script = "time.sleep(1.5); sys.exit(0)"
    assert r.apply(2, {"cam-01": new_block()}) is None
    metrics = r.tmp / "state" / "metrics"
    st = sie._camera_operational_status(metrics, "cam-01", time.time())
    assert st == {"state": "enrolling", "reason": "enrollment_session", "retrying": False, "last_reliable_at": None}
    items = {i["camera_id"]: i for i in sie._per_camera_state(r.state.snapshot())}
    assert (items["cam-01"]["state"], items["cam-01"]["reason"], items["cam-01"]["retrying"]) == \
        ("enrolling", "enrollment_session", False)
    assert items["cam-02"]["state"] != "enrolling"
    assert wait_for(lambda: r.confirmed_with("cam-01"))
    assert sie._camera_operational_status(metrics, "cam-01", time.time()) is None  # normal path again (no metrics)


def test_supervisor_timeout_kills_and_returns_camera(rig):
    """Carried finding: a process that runs on past expires_at + grace (and ignores SIGTERM) is killed; the end is
    failed / supervisor_timeout and the camera comes back."""
    r = rig(env={"ENROLL_SUPERVISOR_GRACE_SECONDS": "1", "ENROLL_KILL_WAIT_SECONDS": "1"})
    r.script = "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    block = new_block(3)
    assert r.apply(2, {"cam-01": block}) is None
    assert wait_for(lambda: r.cmds)
    assert wait_for(lambda: block["session_id"] in r.ended(), timeout=20)
    ended = r.ended()[block["session_id"]]
    assert (ended["state"], ended["reason"]) == ("failed", "supervisor_timeout")
    assert wait_for(lambda: r.confirmed_with("cam-01"))
    out = subprocess.run(["pgrep", "-f", f"proc-{block['session_id']}"], capture_output=True)
    assert out.returncode == 1  # no process left


def test_exit_without_status_is_failed(rig):
    """Carried finding: exit before the process's try block (bad args, unwritable status dir): no status file."""
    r = rig()
    r.script = "sys.exit(1)"
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert wait_for(lambda: block["session_id"] in r.ended())
    ended = r.ended()[block["session_id"]]
    assert (ended["state"], ended["reason"]) == ("failed", "exit_1")
    assert wait_for(lambda: r.confirmed_with("cam-01"))


def test_status_file_reason_used(rig):
    r = rig()
    r.script = ("open({status!r},'w').write(json.dumps({{'session_id': {sid!r}, 'state': 'expired', "
                "'reason': 'idle_timeout'}})); sys.exit(5)")
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert wait_for(lambda: block["session_id"] in r.ended())
    ended = r.ended()[block["session_id"]]
    assert (ended["state"], ended["reason"]) == ("expired", "idle_timeout")
    assert wait_for(lambda: r.confirmed_with("cam-01"))


def test_stop_kills_running_session(rig):
    r = rig(env={"ENROLL_KILL_WAIT_SECONDS": "1"})
    r.script = "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert wait_for(lambda: (r.tmp / f"proc-{block['session_id']}.started").exists())
    proc = r.mgr._sessions["cam-01"].proc
    r.sup.stop()
    assert proc.poll() is not None


@pytest.mark.parametrize("cams", [CAMS, ("cam-01",)], ids=["two_cameras", "one_camera"])
def test_full_restart_first_desired_with_block(rig, cams):
    """Finding 1: a block in the very first desired state (boot, no previous revision), also on a one-camera
    deployment: the worker starts with every camera (admission), then the camera is removed per camera and the
    session starts only after the engine confirmed that removal; health says enrolling."""
    block = new_block()
    r = rig(first={"cam-01": block}, cams=cams, engine_delay=0.5)
    assert r.state.active_revision == 1 and r.state.latest_error == ""
    assert r.starts[0][1] == list(cams)
    assert ids(r.generated) == [c for c in cams if c != "cam-01"]
    assert ids(r.active) == ids(r.generated)
    marker = r.tmp / f"proc-{block['session_id']}.started"
    assert wait_for(marker.exists)
    sha = hashlib.sha256(r.generated.read_bytes()).hexdigest()
    assert float(marker.read_text()) >= r.engine.acks[sha]
    assert sie._camera_operational_status(r.tmp / "state" / "metrics", "cam-01", time.time())["state"] == "enrolling"


def test_full_restart_later_revision_with_block(rig):
    """Full-restart path on a later revision (worker not running -> start_or_replace) with a block."""
    r = rig()
    with r.state.lock:
        r.state.worker_running = False  # forces the full-restart path
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert r.starts[-1][1] == list(CAMS)
    assert ids(r.generated) == ["cam-02"]
    assert wait_for(lambda: (r.tmp / f"proc-{block['session_id']}.started").exists())


def test_new_desired_file_during_confirmation(rig):
    """Finding 2: management writes a new desired file while the revision waits for the engine. The camera then
    runs its session (blocks cached from validation, no re-read) - never out of the engine with no session."""
    r = rig(engine_delay=1.5)
    block = new_block()
    r.desired_path.write_text(json.dumps(r.desired(2, {"cam-01": block})))
    t = threading.Thread(target=r.reloader._try_reload)
    t.start()
    time.sleep(0.5)
    r.desired_path.write_text(json.dumps(r.desired(3, {"cam-01": block, "cam-02": new_block()})))  # rejected later
    t.join(10)
    assert r.state.active_revision == 2
    assert wait_for(lambda: any(c[1] == block["session_id"] for c in r.cmds))
    assert r.apply(4, {"cam-01": block, "cam-02": new_block()})  # the next file is rejected: session runs on
    assert r.mgr.camera_state("cam-01") is not None and ids(r.generated) == ["cam-02"]


def test_camera_out_without_session_comes_back(rig):
    """Finding 2 safety net: a camera missing from the engine's file with no session is put back."""
    r = rig()
    desired = r.reloader.validator.load(r.desired_path)
    dls._original_write_worker_config(dataclasses.replace(desired, cameras=desired.cameras[1:]), r.generated)
    assert ids(r.generated) == ["cam-02"]
    assert wait_for(lambda: r.confirmed_with("cam-01"))
    assert r.cmds == []


def test_disabled_file_change_between_load_and_write_not_rejected(rig, monkeypatch):
    """Finding 3: FACE_ENROLLMENT=0 and the desired file changes between the validator's read and the cameras
    file write: applied as before, no rejection."""
    r = rig(enabled=False)
    load = r.reloader.validator.load

    def racing_load(path):
        desired = load(path)
        Path(path).write_text(json.dumps(r.desired(3)))  # management writes the next revision meanwhile
        return desired
    monkeypatch.setattr(r.reloader.validator, "load", racing_load)
    before = r.state.rejected_count
    assert r.apply(2) is None
    assert r.state.rejected_count == before and r.state.active_revision == 2
    assert ids(r.generated) == ["cam-01", "cam-02"]


def test_stop_racing_launch_leaves_no_process(rig):
    """Finding 4: stop() while a launch is in flight leaves no running enrollment process."""
    r = rig()
    stopper = []
    base = r.mgr.process_cmd

    def cmd(camera, session):  # stop() starts while _launch holds the lock, between the check and Popen
        t = threading.Thread(target=r.mgr.stop)
        t.start()
        stopper.append(t)
        time.sleep(0.2)
        return base(camera, session)
    r.mgr.process_cmd = cmd
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert wait_for(lambda: stopper)
    stopper[0].join(20)
    s = r.mgr._sessions.get("cam-01")
    assert s is not None and s.proc is not None and s.proc.poll() is not None
    out = subprocess.run(["pgrep", "-f", f"proc-{block['session_id']}"], capture_output=True)
    assert out.returncode == 1


def test_launch_after_stop_starts_nothing(rig):
    r = rig(engine_delay=1.0)
    block = new_block()
    r.mgr._stop.set()  # stop() already ran
    assert r.apply(2, {"cam-01": block}) is None
    s = r.mgr._sessions["cam-01"]
    r.mgr._launch(s)
    assert s.proc is None and r.cmds == []


def test_disabled_block_cannot_be_hidden_by_next_revision(rig, monkeypatch):
    r = rig(enabled=False)
    load = r.reloader.validator.load

    def racing_load(path):
        desired = load(path)
        Path(path).write_text(json.dumps(r.desired(3)))
        return desired

    monkeypatch.setattr(r.reloader.validator, "load", racing_load)
    assert "face_enrollment_disabled" in r.apply(2, {"cam-01": new_block()})
    assert r.state.active_revision == 1


def test_old_release_ack_cannot_start_one_camera_session(rig):
    r = rig(cams=("cam-01",), engine_delay=1.5)
    r.engine.stop_event.set()
    r.engine.join(3)
    ack = r.generated.with_name(r.generated.name + ".applied.json")
    empty = json.dumps({"cameras": []}, indent=2).encode()
    sha = hashlib.sha256(empty).hexdigest()
    ack.write_text(json.dumps({"sha": sha, "ok": True, "at": time.time() - 10}))
    with r.state.lock:
        r.state.worker_running = False
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert r.generated.read_bytes() == empty
    session = r.mgr._sessions["cam-01"]
    r.mgr._start_pending(session)
    assert not r.cmds
    ack.write_text(json.dumps({"sha": sha, "ok": False, "at": time.time()}))
    r.mgr._start_pending(session)
    assert not r.cmds
    ack.write_text(json.dumps({"sha": sha, "ok": True, "at": time.time()}))
    assert wait_for(lambda: r.cmds)


def test_single_camera_worker_recovery_ends_session_before_opening_stream(rig, monkeypatch):
    block = new_block()
    r = rig(first={"cam-01": block}, cams=("cam-01",))
    assert wait_for(lambda: r.cmds)
    enrollment = r.mgr._sessions["cam-01"].proc
    assert ids(r.active) == []
    old = r.sup.process
    old.kill()
    old.wait(5)
    start = dls._start

    def check_exclusive_ownership(*args):
        assert enrollment.poll() is not None
        return start(*args)

    monkeypatch.setattr(dls, "_start", check_exclusive_ownership)
    with dls._APPLY:
        dls._restore_worker(r.sup, r.sup._last_good)
    assert r.sup.process is not old
    assert r.starts[-1][1] == ["cam-01"]
    assert r.ended()[block["session_id"]]["reason"] == "worker_restart"


def test_camera_return_retries_after_files_already_include_camera(rig, monkeypatch):
    r = rig()
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert wait_for(lambda: r.cmds)
    confirm = r.mgr.confirm
    attempted = []

    def fail_first(files, sha, timeout, **kwargs):
        attempted.append(sha)
        if len(attempted) == 1:
            return {"ok": False}
        return confirm(files, sha, timeout, **kwargs)

    monkeypatch.setattr(r.mgr, "confirm", fail_first)
    r.mgr._stop_session(r.mgr._sessions["cam-01"], "cancelled", "operator_cancelled")
    assert wait_for(lambda: len(attempted) >= 2 and not r.mgr._return_due)
    assert attempted[0] == attempted[1]
    assert r.confirmed_with("cam-01")


def test_recovery_reloads_last_good_after_backoff(monkeypatch):
    old = (SimpleNamespace(revision=1), None, None)
    updated = (SimpleNamespace(revision=2), None, None)
    sup = SimpleNamespace(process=SimpleNamespace(poll=lambda: 1, returncode=1), _last_good=old)
    restored = []

    class StopEvent:
        def wait(self, *_):
            if restored:
                return True
            if not getattr(self, "polled", False):
                self.polled = True
            else:
                sup._last_good = updated
            return False

        def is_set(self):
            return False

    monkeypatch.setattr(dls, "_restore_worker", lambda _, last: restored.append(last))
    dls._restart_dead_workers(sup, StopEvent())
    assert restored == [updated]


def test_finish_during_after_apply_does_not_queue_same_id(rig, monkeypatch):
    r = rig()
    block = new_block()
    assert r.apply(2, {"cam-01": block}) is None
    assert wait_for(lambda: r.cmds)
    session = r.mgr._sessions["cam-01"]

    def finish_before_queue(*_):
        r.mgr._stop_session(session, "cancelled", "operator_cancelled")

    monkeypatch.setattr(r.mgr, "prepare", finish_before_queue)
    with dls._APPLY:
        r.mgr.after_apply(r.reloader.active_desired, released=True)
        assert r.mgr.camera_state("cam-01") is None
    assert wait_for(lambda: r.confirmed_with("cam-01"))
    assert len(r.cmds) == 1


def test_exit_of_old_process_does_not_end_replacement_session(rig):
    r = rig(enabled=False)
    desired = r.reloader.active_desired
    camera = desired.cameras[0]
    old = Session(camera, new_block(), desired, r.tmp / "old.json", "old", 0)
    new = Session(camera, new_block(), desired, r.tmp / "new.json", "new", 0)

    def poll():
        old.done = True  # a concurrent revision stopped and replaced this session
        r.mgr._sessions["cam-01"] = new
        return 0

    old.proc = SimpleNamespace(poll=poll)
    r.mgr._sessions["cam-01"] = old
    try:
        r.mgr._step()
        assert r.mgr._sessions["cam-01"] is new and not new.done
    finally:
        r.mgr._sessions.clear()


def test_failed_revision_waits_for_fresh_rollback_and_keeps_plan(rig, monkeypatch):
    r = rig(enabled=False)
    good = r.active.read_bytes()
    active_hash = hashlib.sha256(good).hexdigest()
    initial_plan = r.state.plan
    confirmed = []
    confirm = dls._confirmation

    def reject_candidate(files, sha, timeout, **options):
        assert r.state.active_revision == 1
        assert r.state.plan == initial_plan
        if sha != active_hash:
            confirmed.append("candidate")
            return {"ok": False, "failed": ["cam-02"], "no_answer": []}
        confirmed.append("rollback")
        assert options["not_before"] > 0
        assert all(path.read_bytes() == good for path in files)
        return confirm(files, sha, timeout, **options)

    monkeypatch.setattr(dls, "_confirmation", reject_candidate)
    assert "revision 2 not applied" in r.apply(2)
    assert confirmed == ["candidate", "rollback"]
    assert r.state.active_revision == 1
    assert r.state.plan == initial_plan
