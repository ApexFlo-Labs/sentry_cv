"""Face enrollment sessions, supervisor side (design 5.1 / 5.2): one camera leaves the live engine, the separate
enrollment process (python3 -m enrollment) runs for it, the camera comes back at once when the session ends.

Leaving: the camera is left out of the cameras file the engine watches, exactly a per-camera remove (R8). The session
process starts only after the engine's <cameras file>.applied.json confirms that file (its sha256), so the process
never opens the stream while the engine still holds it. Coming back: the camera is written into the cameras file
again (per-camera add, R10) under dls_entrypoint._APPLY and confirmed the same way; on failure
`enrollment_return_failed` is logged and it is retried every ENROLL_RETURN_RETRY_SECONDS (10).

The session ends on the process's exit (0 done, 3 cancelled, 4 expired, 5 idle_timeout, 1 failed; its status file
gives the state / reason; an exit without a fresh status file is failed / exit_<code>), on a revision that drops the
block or changes the camera's source / session / deployment (cancelled / revision_changed: the process is stopped
before the engine gets the camera back), or at expires_at + ENROLL_SUPERVISOR_GRACE_SECONDS (240) when it still runs
(SIGTERM, SIGKILL after ENROLL_KILL_WAIT_SECONDS (10): failed / supervisor_timeout).

State (ENROLL_STATE_DIR, default /tmp/sentinel/enrollment): started.json (written before a process starts),
ended.json (ended session ids: never run again), status-<session id>.json (the process's status file). A started id
not ended when the manager starts was lost to a container restart: ended as failed / edge_restart, not re-run.
"""
import dataclasses
import datetime
import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

log = logging.getLogger("sentinel_solution_supervisor")
HERE = Path(__file__).resolve().parent
MAX_AHEAD_SECONDS = 30 * 60
MAX_ENDED = 1000
TERMINAL = {"done", "cancelled", "expired", "failed"}


def _epoch(iso):
    return datetime.datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp()


def _iso(epoch):
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def _env(name, default):
    return float(os.environ.get(name, default))


def _write_whole(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _camera_ids(path):
    try:
        return {c["camera_id"] for c in json.loads(Path(path).read_text(encoding="utf-8"))["cameras"]}
    except (OSError, ValueError, KeyError, TypeError):
        return None


class Session:
    """One session on one camera. proc is None while it waits for the engine to release the camera."""

    def __init__(self, camera, block, desired, status_file, sha, release_since):
        self.camera = camera
        self.camera_id = camera.camera_id
        self.session_id = block["session_id"]
        self.expires_at = block["expires_at"]
        self.expires = _epoch(block["expires_at"])
        self.source = camera.source
        self.deployment_id = desired.deployment_id
        self.config_revision = desired.revision
        self.status_file = status_file
        self.sha = sha  # the cameras file without this camera; the process starts once the engine confirmed it
        self.since = time.monotonic()
        self.release_since = release_since
        self.proc = None
        self.started_at = None
        self.term_at = None
        self.forced = None  # (state, reason) when the supervisor ends it
        self.done = False


class EnrollmentManager:
    def __init__(self, generated_dir, state_dir=None, enabled=None, *, apply_lock=None, confirm=None,
                 write_whole=None, write_config=None, confirm_seconds=60.0, kill_after=None, kill_wait=None,
                 retry_seconds=None, tick=None):
        self.generated = Path(generated_dir) / "cameras.generated.json"
        self.active = self.generated.with_name("cameras.active.json")
        self.state_dir = Path(state_dir or os.environ.get("ENROLL_STATE_DIR", "/tmp/sentinel/enrollment"))
        self.enabled = (os.environ.get("FACE_ENROLLMENT", "0") == "1") if enabled is None else bool(enabled)
        self.apply_lock = apply_lock or threading.RLock()
        self.confirm = confirm
        self.write_whole = write_whole or _write_whole
        if write_config is None:
            from traffic_pilot_runtime.adapter import write_worker_config as write_config
        self.write_config = write_config
        self.confirm_seconds = float(confirm_seconds)
        self.kill_after = _env("ENROLL_SUPERVISOR_GRACE_SECONDS", 240) if kill_after is None else kill_after
        self.kill_wait = _env("ENROLL_KILL_WAIT_SECONDS", 10) if kill_wait is None else kill_wait
        self.retry_seconds = _env("ENROLL_RETURN_RETRY_SECONDS", 10) if retry_seconds is None else retry_seconds
        self.tick = _env("ENROLL_TICK_SECONDS", 0.5) if tick is None else tick
        self._lock = threading.RLock()  # lock order: apply_lock first, then this one, never the other way round
        self._sessions = {}  # camera_id -> Session (waiting for release or running)
        self._desired = None  # the last applied desired state (unfiltered)
        self._ended = {}
        self._ended_save_due = None
        self._return_due, self._next_return = False, 0.0
        self._next_check = 0.0
        self._return_unconfirmed = False
        self._stop = threading.Event()
        self._thread = None

    # ---- state files -------------------------------------------------------------------------------------------
    def _load(self, name):
        try:
            data = json.loads((self.state_dir / name).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save(self, name, data):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.write_whole(self.state_dir / name, json.dumps(data, indent=1).encode())

    def _flush_ended(self, now):
        # The caller serializes this with changes to _ended.
        if self._ended_save_due is None or now < self._ended_save_due:
            return
        try:
            self._save("ended.json", self._ended)
        except OSError:
            self._ended_save_due = now + self.retry_seconds
            log.exception("could not save ended enrollment sessions; retrying",
                          extra={"event": "enrollment_ended_save_failed"})
        else:
            self._ended_save_due = None

    def start(self):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        started, self._ended = self._load("started.json"), self._load("ended.json")
        lost = [sid for sid in started if sid not in self._ended]
        for sid in lost:  # design 5.1: lost to a container restart -> failed, the camera returns, never re-run
            now = time.time()
            self._ended[sid] = {"camera_id": started[sid].get("camera_id"), "state": "failed",
                                "reason": "edge_restart", "ended_at": _iso(now), "ended_epoch": now}
            log.warning("enrollment session lost to a restart; ended as failed",
                        extra={"event": "enrollment_session_ended", "session_id": sid,
                               "camera_id": started[sid].get("camera_id"), "state": "failed",
                               "reason": "edge_restart"})
        if lost:
            self._ended_save_due = 0.0
            self._flush_ended(time.monotonic())
        self._thread = threading.Thread(target=self._run, daemon=True, name="enrollment-manager")
        self._thread.start()

    # ---- desired state -----------------------------------------------------------------------------------------
    def _blocks(self, desired):
        return {c.camera_id: c.enrollment for c in desired.cameras if c.enrollment is not None}

    def _wanted(self, blocks, now):
        live = {s.session_id for s in self._sessions.values()}
        return {cam: b for cam, b in blocks.items()
                if b["session_id"] not in self._ended and (b["session_id"] in live or _epoch(b["expires_at"]) > now)}

    def sessions_for(self, desired):
        """Validated enrollment blocks of this desired state that should run: {camera_id: {session_id, expires_at}}.
        ValueError (the reloader keeps the last valid revision) when invalid."""
        blocks = self._blocks(desired)
        if blocks and not self.enabled:
            raise ValueError("face_enrollment_disabled: the desired state has an enrollment block but face "
                             "enrollment is off on this image (FACE_ENROLLMENT=0)")
        if len(blocks) > 1:
            raise ValueError(f"enrollment_multiple_cameras: at most one enrolling camera per deployment, "
                             f"got {sorted(blocks)}")
        now = time.time()
        for cam, b in blocks.items():
            if _epoch(b["expires_at"]) > now + MAX_AHEAD_SECONDS:
                raise ValueError(f"enrollment_expires_too_far: camera {cam} expires_at {b['expires_at']} is more "
                                 f"than 30 min after the revision is applied")
        with self._lock:
            wanted = self._wanted(blocks, now)
            cameras = {camera.camera_id: camera for camera in desired.cameras}
            for session in self._sessions.values():
                if self._status(session).get("state") != "finishing":
                    continue
                camera = cameras.get(session.camera_id)
                if (camera is None or camera.source != session.source or desired.deployment_id != session.deployment_id
                        or any(cam != session.camera_id or b["session_id"] != session.session_id
                               for cam, b in wanted.items())):
                    raise ValueError("enrollment_finishing: wait for the accepted final package before changing its camera")
            return wanted

    def _out(self, desired):
        with self._lock:
            return set(self._wanted(self._blocks(desired), time.time())) | set(self._sessions)

    def filter(self, desired):
        """The desired state without the cameras that are enrolling (or about to)."""
        out = self._out(desired)
        return dataclasses.replace(desired, cameras=tuple(c for c in desired.cameras if c.camera_id not in out))

    def prepare(self, desired, wanted):
        """Before a revision's cameras file is written: stop every session this revision no longer runs as it is
        (block gone, other session id, camera source or deployment changed), so the engine gets the camera back
        only after the session process is gone."""
        cams = {c.camera_id: c for c in desired.cameras}
        with self._lock:
            drop = [s for cam, s in self._sessions.items()
                    if cam not in wanted or wanted[cam]["session_id"] != s.session_id or cam not in cams
                    or cams[cam].source != s.source or desired.deployment_id != s.deployment_id]
        for s in drop:
            if self._status(s).get("state") != "finishing":
                self._stop_session(s, "cancelled", "revision_changed")

    def abort_for_worker_restart(self):
        """End sessions before a replacement engine can open their streams."""
        with self._lock:
            sessions = list(self._sessions.values())
        for session in sessions:
            self._stop_session(session, "failed", "worker_restart")

    def after_apply(self, desired, *, released=False):
        """After the engine confirmed a revision (per-camera apply), or after a worker started from the unfiltered
        file and the filtered one was written for it (full restart). New sessions wait for the engine's
        confirmation of the cameras file without their camera, then start (manager thread). A camera left out of
        the file without a session is put back."""
        with self._lock:
            self._desired = desired
            wanted = self._wanted(self._blocks(desired), time.time())
        self.prepare(desired, wanted)
        try:
            release_since = 0.0 if released else self.generated.stat().st_mtime
            raw = self.generated.read_bytes()
            in_file = {c["camera_id"] for c in json.loads(raw)["cameras"]}
        except (OSError, ValueError, KeyError, TypeError):
            log.error("cameras file unreadable after a revision; no enrollment session started",
                      extra={"event": "enrollment_start_skipped"})
            return
        sha = hashlib.sha256(raw).hexdigest()
        cams = {c.camera_id: c for c in desired.cameras}
        with self._lock:
            wanted = self._wanted(self._blocks(desired), time.time())  # a session may have finished during prepare
            for cam, block in wanted.items():
                session = self._sessions.get(cam)
                if session is not None:
                    if session.proc is None and cam not in in_file:
                        session.sha = sha
                        session.release_since = release_since
                    continue
                if cam not in cams:
                    continue
                if self._sessions:
                    log.error("another enrollment session is running; not started",
                              extra={"event": "enrollment_start_skipped", "camera_id": cam})
                    continue
                if cam in in_file:
                    log.error("camera still in the engine's cameras file; enrollment session not started",
                              extra={"event": "enrollment_start_skipped", "camera_id": cam})
                    continue
                status = self.state_dir / f"status-{block['session_id']}.json"
                self._sessions[cam] = Session(cams[cam], block, desired, status, sha, release_since)
                log.info("enrollment session waiting for the engine to release the camera",
                         extra={"event": "enrollment_session_pending", "camera_id": cam,
                                "session_id": block["session_id"], "expires_at": block["expires_at"]})
            if released:
                self._return_unconfirmed = False
            if {c.camera_id for c in desired.cameras} - set(self._sessions) - in_file:
                self._return_due, self._next_return = True, 0.0  # out of the engine with no session: back

    def camera_state(self, camera_id):
        with self._lock:
            s = self._sessions.get(camera_id)
            if s is None or s.done:
                return None
        return {"state": "enrolling", "reason": "enrollment_session", "retrying": False, "last_reliable_at": None}

    # ---- the session process -----------------------------------------------------------------------------------
    def process_cmd(self, camera, session):
        """The enrollment process command line (tests override this)."""
        return [sys.executable, "-m", "enrollment", "--camera-id", camera.camera_id, "--source", camera.source,
                "--session-id", session.session_id, "--expires-at", session.expires_at,
                "--deployment-id", session.deployment_id, "--config-revision", str(session.config_revision),
                "--fps", str(max(1, int(os.environ.get("ENROLL_FPS", "8")))), "--status-file", str(session.status_file)]

    def _process_env(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(HERE) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        return env

    def _launch(self, s):
        with self._lock:
            if (s.done or s.session_id in self._ended or self._sessions.get(s.camera_id) is not s
                    or s.proc is not None or self._stop.is_set()):  # stop() snapshots under this lock
                return
            started = self._load("started.json")
            started[s.session_id] = {"camera_id": s.camera_id, "started_at": _iso(time.time())}
            self._save("started.json", started)  # before the process: a restart now ends it as edge_restart
            try:
                s.status_file.unlink()
            except OSError:
                pass
            s.started_at = time.time()
            try:
                s.proc = subprocess.Popen(self.process_cmd(s.camera, s), cwd=str(HERE), env=self._process_env())
            except Exception as exc:  # noqa: BLE001
                log.error("enrollment process did not start", extra={"event": "enrollment_start_failed",
                                                                     "camera_id": s.camera_id, "error": str(exc)})
                s.forced = ("failed", "start_failed")
                self._finish(s, None)
                return
        log.info("enrollment session started", extra={"event": "enrollment_session_started",
                                                      "camera_id": s.camera_id, "session_id": s.session_id,
                                                      "pid": s.proc.pid})

    @staticmethod
    def _status(s):
        try:
            status = json.loads(s.status_file.read_text(encoding="utf-8"))
            fresh = s.started_at is not None and s.status_file.stat().st_mtime >= s.started_at - 1.0
        except (OSError, ValueError):
            return {}
        return status if fresh and isinstance(status, dict) and status.get("session_id") == s.session_id else {}

    def _outcome(self, s, code):
        if s.forced:
            return s.forced
        status = self._status(s)
        if status.get("state") in TERMINAL:
            return status["state"], status.get("reason") or status["state"]
        return "failed", f"exit_{code}"

    def _finish(self, s, code):
        """Record the end (ended.json) and have the camera put back. Idempotent."""
        with self._lock:
            if s.done:
                return
            s.done = True
            state, reason = self._outcome(s, code)
            now = time.time()
            self._ended[s.session_id] = {"camera_id": s.camera_id, "state": state, "reason": reason,
                                         "exit_code": code, "ended_at": _iso(now), "ended_epoch": now}
            if len(self._ended) > MAX_ENDED:
                for sid in sorted(self._ended, key=lambda k: self._ended[k].get("ended_epoch") or 0)[:-MAX_ENDED]:
                    del self._ended[sid]
            if self._ended_save_due is None:
                self._ended_save_due = 0.0
            if self._sessions.get(s.camera_id) is s:
                del self._sessions[s.camera_id]
            self._return_due, self._next_return = True, 0.0
            self._flush_ended(time.monotonic())
        log.info("enrollment session ended; the camera goes back to the live engine",
                 extra={"event": "enrollment_session_ended", "camera_id": s.camera_id, "session_id": s.session_id,
                        "state": state, "reason": reason, "exit_code": code})

    def _terminate(self, proc):
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=self.kill_wait)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    def _stop_session(self, s, state, reason):
        with self._lock:
            if s.done:
                return
            s.forced = s.forced or (state, reason)
            proc = s.proc
            if proc is None:  # still waiting for the release: never starts
                self._finish(s, None)
                return
        self._terminate(proc)
        self._finish(s, proc.returncode)

    # ---- background work ---------------------------------------------------------------------------------------
    def _start_pending(self, session):
        if not self.apply_lock.acquire(blocking=False):
            return
        try:
            # The per-camera apply already waited for a fresh acknowledgement.
            answer = self.confirm((self.generated, self.active), session.sha, 0,
                                  not_before=session.release_since) if session.release_since else {"ok": True}
            if answer and answer.get("ok"):
                self._launch(session)
            elif time.monotonic() - session.since > self.confirm_seconds:
                log.error("the engine did not confirm releasing the camera; enrollment session not started",
                          extra={"event": "enrollment_release_unconfirmed", "camera_id": session.camera_id})
                self._stop_session(session, "failed", "engine_release_unconfirmed")
        finally:
            self.apply_lock.release()

    def _step(self):
        now = time.time()
        with self._lock:
            sessions = list(self._sessions.values())
        for s in sessions:
            if s.done:
                continue
            if s.proc is None:
                if now >= s.expires:
                    self._stop_session(s, "expired", "expired")
                else:
                    self._start_pending(s)
                continue
            code = s.proc.poll()
            if code is not None:
                self._finish(s, code)
            elif s.term_at is None and now >= s.expires + self.kill_after:
                log.error("enrollment process still running past expires_at; stopping it",
                          extra={"event": "enrollment_supervisor_timeout", "camera_id": s.camera_id,
                                 "session_id": s.session_id})
                with self._lock:
                    s.forced = s.forced or ("failed", "supervisor_timeout")
                s.term_at = now
                s.proc.terminate()
            elif s.term_at is not None and now >= s.term_at + self.kill_wait:
                s.proc.kill()
        with self._lock:
            self._flush_ended(time.monotonic())
        if not self._return_due and now >= self._next_check:  # safety net: out of the engine, no session
            self._next_check = now + self.retry_seconds
            if self._missing():
                self._return_due, self._next_return = True, 0.0
        if self._return_due and now >= self._next_return:
            self._return_cameras()

    def _missing(self):
        with self._lock:
            desired = self._desired
        if desired is None:
            return set()
        want = {c.camera_id for c in self.filter(desired).cameras}
        files = [self.generated] + ([self.active] if self.active.exists() else [])
        return set().union(*(want - (_camera_ids(f) or set()) for f in files))

    def _return_cameras(self):
        """Write the cameras file with every camera not in a session and wait for the engine to confirm it, under
        the same lock as revisions (never races one)."""
        if not self.apply_lock.acquire(timeout=1.0):
            return
        try:
            with self._lock:
                desired = self._desired
            if desired is None:
                self._return_due = False
                return
            target = self.filter(desired)
            want = {c.camera_id for c in target.cameras}
            if not self._return_unconfirmed and not self._missing():
                self._return_due = False
                return
            self._return_unconfirmed = True
            self.write_config(target, self.generated)
            written_at = self.generated.stat().st_mtime
            data = self.generated.read_bytes()
            if self.active.exists():
                self.write_whole(self.active, data)
            answer = self.confirm((self.generated, self.active), hashlib.sha256(data).hexdigest(),
                                  self.confirm_seconds, not_before=written_at) if self.confirm else None
            if answer is not None and answer.get("ok"):
                self._return_unconfirmed = False
                self._return_due = False
                log.info("camera back in the live engine (confirmed)",
                         extra={"event": "enrollment_camera_returned", "cameras": sorted(want)})
            else:
                self._next_return = time.time() + self.retry_seconds
                log.error("camera not confirmed back in the live engine; retrying",
                          extra={"event": "enrollment_return_failed", "retry_seconds": self.retry_seconds,
                                 "answer": answer})
        except Exception:  # noqa: BLE001
            self._next_return = time.time() + self.retry_seconds
            log.exception("putting the camera back failed; retrying", extra={"event": "enrollment_return_failed"})
        finally:
            self.apply_lock.release()

    def _run(self):
        while not self._stop.wait(self.tick):
            try:
                self._step()
            except Exception:  # noqa: BLE001
                log.exception("enrollment manager step failed", extra={"event": "enrollment_manager_error"})

    def stop(self):
        """Supervisor shutdown: stop a running session process (SIGTERM, SIGKILL after kill_wait). Its id stays in
        started.json, so the next start ends it as edge_restart."""
        self._stop.set()  # before the snapshot: a later _launch sees it under the same lock and starts nothing
        with self._lock:
            procs = [s.proc for s in self._sessions.values()]
        for proc in procs:
            self._terminate(proc)
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)
