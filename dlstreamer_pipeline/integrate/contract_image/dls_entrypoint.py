"""Image entrypoint: the V8 solution supervisor (commit b645c04, file unchanged) with three settings for this engine.

1. Per-camera revisions (2026-11-19). When a revision keeps the same deployment, the worker keeps running and
   applies it camera by camera (integrate9 apply_revision, patched): settings live through her
   V8EventPipeline.reconfigure(), fps/source by rebuilding only that camera's source, profiles by restarting only
   that camera's event process, a removed camera stops alone, an added camera gets its own branch in the running
   graph. Only a changed deployment restarts the whole worker (below).
2. Stop the old worker, then start the new one (V8 starts the new one first). Her engine holds every camera connection
   and one shared GPU detector for all cameras: a second engine cannot connect to single-client sources and would
   double GPU/NPU load. The old worker gets WORKER_STOP_SECONDS (default 30) to drain in-flight handoffs.
3. If the new revision's worker does not start, the last valid revision is restarted and the new one is reported
   rejected (contract desiredState.invalid: keep_last_valid_and_report_not_ready). A revision that failed to start is
   not retried on every poll; only a changed file is tried again.
4. A worker that exits on its own (FATAL: stall, repeated camera-process failures, crash) is restarted with the last
   valid revision, backoff 5 s doubling to 300 s (V8's supervisor leaves a dead worker dead until the next revision).
5. Review fix F4 (2026-12-09): a per-camera revision is reported applied (and becomes the last valid one) only after
   the engine confirms that every camera took it (<cameras file>.applied.json with the file's sha256). A camera that
   fails, or no answer in APPLY_CONFIRM_SECONDS (default 60), puts the previous revision back on every camera and
   reports this one rejected; it is not tried again until the desired state changes.
6. Face enrollment sessions (enrollment_manager.py, design 5.1 / 5.2; FACE_ENROLLMENT=1, default off: a desired state
   with an `enrollment` block is then rejected, face_enrollment_disabled). A camera with a session is left out of the
   cameras file (a per-camera remove; a full worker start begins with every camera, then removes it the same way).
   A worker restart ends enrollment before the replacement opens the stream. The separate process starts once the
   engine confirmed that file, and when the session ends (or a revision drops /
   changes it, or it runs past expires_at + 240 s) the camera is written back under _APPLY and confirmed like a
   revision. Health shows the camera `enrolling` / enrollment_session meanwhile. The whole desired-state reload holds
   _APPLY, so putting a camera back never interleaves with a revision being written and applied.
"""
import hashlib
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

from traffic_pilot_runtime import solution_image_entrypoint as supervisor

from enrollment_manager import EnrollmentManager

log = logging.getLogger("sentinel_solution_supervisor")
STOP_SECONDS = float(os.getenv("WORKER_STOP_SECONDS", "30"))
CONFIRM_SECONDS = float(os.getenv("APPLY_CONFIRM_SECONDS", "60"))
WorkerSupervisor = supervisor.WorkerSupervisor
_start = WorkerSupervisor.start_or_replace

def _can_apply_per_camera(self, desired):
    """Same deployment: the running engine applies the revision camera by camera, cameras added and removed included
    (integrate9 apply_revision); the other cameras keep running. A changed deployment restarts the whole worker."""
    active = self.active_desired
    if active is None or not self.state.snapshot()["worker_running"]:
        return False
    return (active.edge_id, active.deployment_id) == (desired.edge_id, desired.deployment_id)


_original_hot_reload = supervisor.DesiredStateReloader._apply_hot_reload


def _write_whole(path, data):
    """Replace the file in one step, so the engine never reads half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _confirmation(files, sha, timeout, *, not_before=0.0):
    """The engine's answer for this cameras file (sha256), from <file>.applied.json next to the file it watches."""
    deadline = time.monotonic() + timeout
    while True:
        for f in files:
            try:
                answer = json.loads(f.with_name(f.name + ".applied.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if answer.get("sha") == sha and answer.get("at", 0) >= not_before:
                return answer
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(0.5, remaining))


def _apply_per_camera(self, desired, plan):
    with _APPLY:  # a later worker restart (crash) uses this revision, not the one the worker started with
        sup = self.supervisor
        generated = Path(self.args.generated_dir) / "cameras.generated.json"
        active = generated.with_name("cameras.active.json")  # the last valid revision (a crash-restarted worker watches it)
        written_at = generated.stat().st_mtime
        new = generated.read_bytes()
        good = active.read_bytes() if active.exists() else None
        if good is not None:
            _write_whole(active, new)
        answer = _confirmation((generated, active), hashlib.sha256(new).hexdigest(), CONFIRM_SECONDS,
                               not_before=written_at)
        if answer is None or not answer.get("ok"):
            why = (f"no confirmation from the engine in {CONFIRM_SECONDS:g} s" if answer is None else
                   f"cameras failed: {answer.get('failed')}, no answer: {answer.get('no_answer')}")
            sup._failed_hash = desired.content_hash
            if good is not None:
                restored_at = time.time()
                _write_whole(generated, good)
                _write_whole(active, good)
                restored = _confirmation((generated, active), hashlib.sha256(good).hexdigest(),
                                         CONFIRM_SECONDS, not_before=restored_at)
                if restored is None or not restored.get("ok"):
                    last = getattr(sup, "_last_good", None)
                    if last is not None:
                        log.warning("rollback not confirmed; restarting from the last valid revision",
                                    extra={"event": "worker_restoring_last_valid", "revision": last[0].revision})
                        try:
                            _stop_worker(sup)
                            _restore_worker(sup, last)
                        except Exception:
                            log.exception("last valid revision did not restart",
                                          extra={"event": "worker_restore_failed"})
            log.error("revision not applied by every camera",
                      extra={"event": "desired_state_apply_failed", "revision": desired.revision, "reason": why})
            raise RuntimeError(f"revision {desired.revision} not applied: {why}; the previous revision stays")
        _original_hot_reload(self, desired, plan)
        if good is not None:
            sup._last_good = (desired, plan, active)
            sup._failed_hash = None
        sup.expected_camera_ids = tuple(c.camera_id for c in desired.cameras)  # startup admission: current cameras
        _enrollment_after_apply(desired, released=True)
    log.info("revision applied per camera by the running worker (confirmed by every camera)",
             extra={"event": "desired_state_applied_per_camera", "revision": desired.revision})


_original_write_worker_config = supervisor.write_worker_config


def _write_worker_config(desired, path):
    """A revision that already failed is not written again on every poll (the engine would apply it again)."""
    sup = getattr(supervisor, "_live_supervisor", None)
    if sup is not None and getattr(sup, "_failed_hash", None) == desired.content_hash and \
            getattr(sup, "_last_good", None) is not None:
        raise RuntimeError(f"revision {desired.revision} already failed; keeping the last valid revision")
    mgr = getattr(supervisor, "_enrollment", None)
    if mgr is None:
        return _original_write_worker_config(desired, path)
    wanted = mgr.sessions_for(desired)  # ValueError: rejected, the last valid revision stays
    if not mgr.enabled:
        return _original_write_worker_config(desired, path)
    mgr.prepare(desired, wanted)  # sessions this revision drops stop before the engine gets their camera back
    return _original_write_worker_config(mgr.filter(desired), path)


def _enrollment_after_apply(desired, *, released=False):
    mgr = getattr(supervisor, "_enrollment", None)
    if mgr is None or not mgr.enabled:
        return
    try:
        mgr.after_apply(desired, released=released)
    except Exception:  # noqa: BLE001 - the revision itself is applied; never report it failed for this
        log.exception("enrollment after-apply failed", extra={"event": "enrollment_manager_error"})


supervisor.write_worker_config = _write_worker_config

_original_operational_status = supervisor._camera_operational_status


def _camera_operational_status(metrics_root, camera_id, now):
    """A camera in an enrollment session is `enrolling` (not retrying) instead of missing from the engine."""
    mgr = getattr(supervisor, "_enrollment", None)
    state = mgr.camera_state(camera_id) if mgr is not None else None
    return state if state is not None else _original_operational_status(metrics_root, camera_id, now)


supervisor._camera_operational_status = _camera_operational_status

_original_try_reload = supervisor.DesiredStateReloader._try_reload


def _try_reload(self):
    """Write-and-apply of a revision in one piece under _APPLY (the enrollment manager writes the cameras file under
    the same lock when it puts a camera back)."""
    mgr = getattr(self.supervisor, "_enrollment", None)
    if mgr is not None and mgr.enabled:
        with _APPLY:
            return _original_try_reload(self)
    return _original_try_reload(self)


supervisor.DesiredStateReloader._try_reload = _try_reload


supervisor.DesiredStateReloader._can_hot_reload = _can_apply_per_camera
supervisor.DesiredStateReloader._apply_hot_reload = _apply_per_camera


def _stop_process(proc, stop_file=None):
    if proc is None or proc.poll() is not None:
        return
    if stop_file is not None:
        try:
            stop_file.touch(exist_ok=True)
        except OSError:
            stop_file = None
    if stop_file is None:
        proc.kill()
    try:
        proc.wait(timeout=STOP_SECONDS)
    except subprocess.TimeoutExpired:
        log.warning("worker did not stop in time; killed", extra={"event": "worker_stop_timeout"})
        proc.kill()
        proc.wait(timeout=5)


_APPLY = threading.RLock()  # start_or_replace calls stop() while holding it


def start_or_replace(self, desired, plan, cameras_file):
    with _APPLY:
        return _start_or_replace(self, desired, plan, cameras_file)


def _start_or_replace(self, desired, plan, cameras_file):
    if getattr(self, "_failed_hash", None) == desired.content_hash and getattr(self, "_last_good", None) is not None:
        raise RuntimeError("this desired-state revision already failed to start; keeping the last valid revision")
    previous = getattr(self, "_last_good", None)
    mgr = getattr(self, "_enrollment", None)
    if mgr is not None and mgr.enabled:
        mgr.abort_for_worker_restart()
    if self.process is not None:
        log.info("stopping the running worker before the new revision starts",
                 extra={"event": "worker_stopping_for_revision", "revision": desired.revision})
        _stop_worker(self)
    handover = mgr.filter(desired) if mgr is not None and mgr.enabled else desired
    if mgr is not None and mgr.enabled:
        # Startup admission needs one initialized camera. The filtered file is written only after startup.
        _original_write_worker_config(desired, Path(cameras_file))
    try:
        _start(self, desired, plan, cameras_file)
    except Exception:
        self._failed_hash = desired.content_hash
        if previous is not None:
            log.error("new revision did not start; restarting the last valid revision",
                      extra={"event": "worker_restoring_last_valid", "revision": previous[0].revision})
            try:
                _restore_worker(self, previous)
            except Exception:  # noqa: BLE001
                log.exception("last valid revision did not restart", extra={"event": "worker_restore_failed"})
        raise
    active = Path(cameras_file).with_name("cameras.active.json")
    shutil.copyfile(cameras_file, active)
    self._last_good = (desired, plan, active)
    self._failed_hash = None
    if len(handover.cameras) != len(desired.cameras):
        _original_write_worker_config(handover, Path(cameras_file))
        _write_whole(active, Path(cameras_file).read_bytes())
    _enrollment_after_apply(desired, released=len(handover.cameras) == len(desired.cameras))


def _restore_worker(sup, last):
    desired, plan, active = last
    mgr = getattr(sup, "_enrollment", None)
    if mgr is not None and mgr.enabled:
        mgr.abort_for_worker_restart()
        _original_write_worker_config(desired, active)
        _write_whole(mgr.generated, active.read_bytes())
    _start(sup, desired, plan, active)
    if mgr is not None and mgr.enabled:
        mgr.after_apply(desired, released=True)


def _restart_dead_workers(sup, stop_event):
    backoff = 5.0
    while not stop_event.wait(5):
        proc, last = sup.process, getattr(sup, "_last_good", None)
        if (proc is not None and proc.poll() is None) or last is None:
            if proc is not None and proc.poll() is None:
                backoff = 5.0
            continue
        if not _APPLY.acquire(blocking=False):  # a revision change or stop is in progress: its own exit, not a crash
            continue
        try:
            stopping = sup.process is not proc
        finally:
            _APPLY.release()
        if stopping:
            continue
        log.error("camera worker exited on its own; restarting the last valid revision",
                  extra={"event": "worker_exited_restarting", "exit_code": proc.returncode if proc is not None else None, "revision": last[0].revision,
                         "backoff_seconds": backoff})
        if stop_event.wait(backoff):
            return
        try:
            with _APPLY:
                if not stop_event.is_set() and sup.process is proc:
                    _restore_worker(sup, sup._last_good)  # an in-place revision may have applied during backoff
            backoff = 5.0
        except Exception:  # noqa: BLE001
            log.exception("worker restart failed", extra={"event": "worker_restart_failed"})
            backoff = min(300.0, backoff * 2)


_original_supervisor_init = WorkerSupervisor.__init__


def _init(self, *a, **k):
    _original_supervisor_init(self, *a, **k)
    supervisor._live_supervisor = self  # for _write_worker_config
    self._enrollment = supervisor._enrollment = EnrollmentManager(
        Path(self.generated_dir), apply_lock=_APPLY, confirm=_confirmation,
        write_whole=_write_whole, write_config=_original_write_worker_config, confirm_seconds=CONFIRM_SECONDS)
    if self._enrollment.enabled:
        self._enrollment.start()
    self._watch_stop = threading.Event()
    threading.Thread(target=_restart_dead_workers, args=(self, self._watch_stop), daemon=True,
                     name="worker-restarter").start()


_original_stop = WorkerSupervisor.stop


def _stop_worker(self):
    with _APPLY:  # the restarter re-checks sup.process under the same lock and sees None
        return _original_stop(self)


def _stop(self):
    """Shutdown (V8 main): the enrollment process too. A worker replaced for a new revision uses _stop_worker."""
    self._watch_stop.set()
    mgr = getattr(self, "_enrollment", None)
    if mgr is not None:
        mgr.stop()
    return _stop_worker(self)


WorkerSupervisor.__init__ = _init
WorkerSupervisor.stop = _stop
WorkerSupervisor._stop_process = staticmethod(_stop_process)
WorkerSupervisor.start_or_replace = start_or_replace

if __name__ == "__main__":
    raise SystemExit(supervisor.main())
