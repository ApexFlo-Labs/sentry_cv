#!/usr/bin/env python3
"""Exercise real enrollment and camera handoff in the CV image with the fake delivery agent."""

import argparse
import copy
import datetime
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMAS = HERE.parent / "runtime/image_schema_v9_hos"
REPLAY = Path.home() / "Documents/sentry_cv/scripts/isolated_validation/reconnecting_replay.py"


def json_lines(path):
    if not path.exists():
        return []
    payload = path.read_text()
    # The writer can be in the middle of the last line.
    return [json.loads(line) for line in payload.split("\n")[:-1] if line]


def wait_for(predicate, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.5)
    return None


class ReplayRig:
    def __init__(self, args, *, state=None, out=None, cancel_after=None):
        self.args = args
        self.out = (out or args.out).resolve()
        self.out.mkdir(parents=True)  # a new directory, so no prior evidence can pass a check
        self.state = state if state is not None else json.loads(args.desired.read_text())
        self.camera_ids = tuple(c["camera_id"] for c in self.state["cameras"])
        self.camera, self.control = self.camera_ids[:2]
        self.cancel_after = cancel_after or args.capture_seconds
        self.name = f"dlsint-enrollment-{uuid.uuid4().hex[:8]}"
        self.capture_sid = str(uuid.uuid4())
        self.cancel_sid = str(uuid.uuid4())
        self.processes = []
        self.created = False
        self.results = {}

    def start_process(self, name, *command):
        with (self.out / f"{name}.log").open("wb") as log:
            proc = subprocess.Popen(command, cwd=self.out, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        self.processes.append(proc)

    def podman(self, *args, check=True):
        return subprocess.run(["podman", *args], text=True, capture_output=True, timeout=90, check=check)

    def start(self):
        for name in ("config", "secrets", "delivery", "enrollment"):
            (self.out / name).mkdir()
        (self.out / "mode").write_text("ok")
        (self.out / "script.json").write_text(json.dumps([
            {"when": "candidate", "session_id": self.capture_sid, "send": {"type": "approve"}},
            {"when": "can_finish", "session_id": self.capture_sid, "send": {"type": "finish"}},
            {"when": "after_seconds", "session_id": self.cancel_sid, "value": 8, "send": {"type": "cancel"}},
            {"when": "after_seconds", "value": self.cancel_after, "send": {"type": "cancel"}},
        ]))
        self.start_process("agent", sys.executable, str(HERE / "fault_agent.py"),
                           "--socket", "delivery/agent.sock", "--schemas", str(SCHEMAS),
                           "--log", str(self.out / "packages.jsonl"), "--status", str(self.out / "agent-status.json"),
                           "--mode-file", str(self.out / "mode"), "--attempts", str(self.out / "attempts.jsonl"),
                           "--live-log", str(self.out / "live.jsonl"), "--observations", str(self.out / "obs.jsonl"),
                           "--save-faces", str(self.out / "faces"), "--live-script", str(self.out / "script.json"))
        if not wait_for((self.out / "delivery/agent.sock").exists, 10):
            raise RuntimeError(f"Fake agent did not open its socket. See {self.out / 'agent.log'}")
        for offset, camera in enumerate(self.state["cameras"]):
            fixture = self.args.control_video if offset else self.args.video
            port = self.args.replay_port + offset
            filename = f"{camera['camera_id']}.url"
            camera["source"] = f"file:/run/secrets/sentinel/cameras/{filename}"
            camera.pop("enrollment", None)
            (self.out / "secrets" / filename).write_text(f"tcp://127.0.0.1:{port}\n")
            self.start_process(f"replay-{port}", sys.executable, str(REPLAY), "--fixture", str(fixture.resolve()),
                               "--port", str(port))
        self.write_state()
        # Short passive scene interval is for measuring package continuity only.
        self.podman("run", "-d", "--name", self.name, "--network=host", "--read-only", "--read-only-tmpfs=false",
                    "--tmpfs", "/dev/shm:rw,size=64m,mode=1777", "--tmpfs", "/tmp/sentinel:rw,size=4g,mode=1777",
                    "--tmpfs", "/plans:rw,size=64m,mode=1777", "--device", "/dev/dri", "--device", "/dev/accel/accel0",
                    "--group-add", "keep-groups", "-e", f"APEX_API_PORT={self.args.api_port}", "-e", "FACE_ENROLLMENT=1",
                    "-e", "ENROLL_IDLE_SECONDS=20", "-e", "ENROLL_STATE_DIR=/enrollment-state",
                    "-e", f"ENROLL_FPS={self.args.enroll_fps}", "-e", "WARMUP_S=45",
                    "-e", f"SCENE_QUIET_S={300 if self.args.isolation_cameras else 5}",
                    "-v", f"{self.out / 'config'}:/configs:ro",
                    "-v", f"{self.out / 'secrets'}:/run/secrets/sentinel/cameras:ro",
                    "-v", f"{self.out / 'delivery'}:/run/sentinel-delivery",
                    "-v", f"{self.out / 'enrollment'}:/enrollment-state:U", self.args.image)
        self.created = True

    def close(self):
        if self.created:
            self.podman("stop", "-t", "45", self.name, check=False)
            logs = self.podman("logs", self.name, check=False)
            (self.out / "container.log").write_text(logs.stdout + logs.stderr)
            self.podman("rm", "-f", self.name, check=False)
        for process in self.processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in self.processes:
            try:
                process.wait(5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(5)
        (self.out / "results.json").write_text(json.dumps(self.results, indent=2) + "\n")

    def write_state(self):
        target = self.out / "config/desired_state.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        tmp.replace(target)

    def ready(self):
        url = f"http://127.0.0.1:{self.args.api_port}/readyz"
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                body = json.load(response)
        except urllib.error.HTTPError as error:
            with error:
                body = json.load(error)
        except (OSError, ValueError):
            return {}
        return {c["camera_id"]: c["state"] for c in body.get("per_camera_state", [])}

    def attempts(self, camera, since=0, event=None):
        return [a for a in json_lines(self.out / "attempts.jsonl")
                if a["camera_id"] == camera and a["t"] >= since
                and (event is None or a["event_type"] == event)]

    def begin(self, seconds, down=False, sid=None):
        sid = sid or str(uuid.uuid4())
        expires = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=seconds)
        (self.out / "mode").write_text("live_down" if down else "ok")
        self.state["revision"] += 1
        self.state["cameras"][0]["enrollment"] = {"session_id": sid, "expires_at": expires.strftime("%Y-%m-%dT%H:%M:%SZ")}
        start = time.time()
        self.write_state()
        return sid, start

    def ended(self, sid, limit):
        def outcome():
            try:
                return json.loads((self.out / "enrollment/ended.json").read_text()).get(sid)
            except (OSError, ValueError):
                return None

        return wait_for(outcome, limit) or {}

    def resumed(self, since, limit=30):
        return bool(wait_for(lambda: self.ready().get(self.camera) == "healthy"
                             and any(a["status"] == 201 for a in self.attempts(self.camera, since)
                                     if a["event_type"] != "face_enrollment"), limit))

    def note(self, check, ok, detail):
        state = "SKIP" if ok is None else "PASS" if ok else "FAIL"
        self.results[check] = {"state": state, "detail": detail}
        print(f"{state} {check} {detail}", flush=True)

    def exercise(self):
        if not wait_for(lambda: all(self.ready().get(c) == "healthy" for c in self.camera_ids), 120):
            raise RuntimeError(f"Both cameras never became healthy: {self.ready()}")
        if not wait_for(lambda: all(self.attempts(camera) for camera in self.camera_ids), 30):
            raise RuntimeError("No normal inference package on one or both cameras")
        sid, start = self.begin(self.args.capture_seconds + 70, sid=self.capture_sid)
        enrolling_at = time.time() if wait_for(lambda: self.ready().get(self.camera) == "enrolling", 90) else None
        result = self.ended(sid, self.args.capture_seconds + 85)
        ended_at = result.get("ended_epoch", time.time())
        window_start = enrolling_at or start
        ticks = [a["t"] for a in self.attempts(self.control, window_start)
                 if a["status"] == 201 and a["t"] <= ended_at]
        max_gap = max(b - a for a, b in zip([window_start, *ticks], [*ticks, ended_at]))
        self.note("E1", enrolling_at is not None and len(ticks) >= 2 and max_gap <= 10,
                  f"enrolling={enrolling_at is not None}, other camera accepted {len(ticks)} packages, max gap {max_gap:.2f}s")
        self.check_package(sid, start, result)
        if result.get("state") == "done":
            self.note("E3", self.resumed(ended_at), "camera returned after a completed enrollment")
        else:
            self.note("E3", None, "return after a finished package requires E2")
        if result.get("state") == "cancelled":
            resumed = self.resumed(ended_at)
            no_package = not self.attempts(self.camera, start, "face_enrollment")
            self.note("E4", resumed and no_package, f"operator cancel in capture trial, camera resumed={resumed}")
        else:
            self.check_recovery("E4", 70, "cancelled", sid=self.cancel_sid)
        self.check_recovery("E5", 25, "expired")
        self.check_recovery("E6", 35, "expired", reason="expired", down=True)
        if result.get("state") == "done":
            # Restore the completed session block for a restart without another enrollment revision.
            next_revision = self.state["revision"] + 1
            self.state["revision"] = next_revision
            self.state["cameras"][0]["enrollment"] = {"session_id": sid, "expires_at":
                (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")}
            (self.out / "mode").write_text("ok")
            self.write_state()
            before = time.time()
            self.podman("restart", self.name)
            ready = self.resumed(before, 120)
            messages = [r for r in json_lines(self.out / "live.jsonl") if r["t"] >= before
                        and r["message"].get("session_id") == sid]
            self.note("E7", ready and not messages and not self.attempts(self.camera, before, "face_enrollment"),
                      "completed session block retained over restart")
        else:
            self.note("E7", None, "requires a real completed package from E2")

    def check_recovery(self, label, expires, state, reason=None, down=False, sid=None):
        sid, start = self.begin(expires, down, sid=sid)
        result = self.ended(sid, expires + 55)
        resumed = self.resumed(result.get("ended_epoch", start))
        duration = result.get("ended_epoch", 0) - start
        ok = (resumed and result.get("state") == state and (reason is None or result.get("reason") == reason)
              and not self.attempts(self.camera, start, "face_enrollment"))
        self.note(label, ok, f"state={result.get('state')}, reason={result.get('reason')}, ended after {duration:.1f}s, resumed={resumed}")

    def check_package(self, sid, start, result):
        messages = [r["message"] for r in json_lines(self.out / "live.jsonl")
                    if r["message"].get("session_id") == sid and "invalid" not in r]
        slots = sorted({m["slot"] for m in messages if m["type"] == "enrollment_candidate"})
        packages = [a for a in self.attempts(self.camera, start, "face_enrollment") if a["status"] == 201]
        faces = [json.loads(p.read_text()) for p in (self.out / "faces").glob("*.json")]
        enrolled = [f for f in faces if f["embedding"].get("enrollment_session_id") == sid]
        vectors = [f["embedding"]["vector"] for f in enrolled]
        crop_slots = {f["evidence"]["slot"] for f in enrolled}
        good = (result.get("state") == "done" and len(packages) == 1 and 6 <= len(vectors) <= 9
                and "front" in crop_slots and all(len(v) == 512 and abs(math.hypot(*v) - 1) < .01 for v in vectors))
        self.note("E2", good, f"valid live candidate slots={slots}, accepted packages={len(packages)}, crops={len(vectors)}")
        if not good or self.args.same_subject_live_vectors is None:
            self.note("E8", None, "requires a completed package and verified live reference vectors of the same subject")
            return
        refs = json.loads(self.args.same_subject_live_vectors.read_text())
        selected = [f["embedding"]["vector"] for f in enrolled if f["evidence"]["slot"] in ("front", "left_30", "right_30")]
        scores = sorted(sum(x * y for x, y in zip(v, r)) / (math.hypot(*v) * math.hypot(*r))
                        for v in selected for r in refs if len(r) == 512 and math.hypot(*r))
        cutoff = self.args.min_qualification_cosine
        self.note("E8", bool(scores) and statistics.median(scores) >= cutoff if cutoff is not None else None,
                  f"cosines={scores}, qualification threshold={cutoff}")


def isolation_state(args):
    state = json.loads(args.desired.read_text())
    templates = state["cameras"]
    cameras = []
    for index in range(args.isolation_cameras):
        camera = copy.deepcopy(templates[index % len(templates)])
        camera["camera_id"] = f"enroll-cam-{index + 1:02}"
        ids = {b["use_case_id"]: f"{b['use_case_id']}-iso-{index + 1}" for b in camera["bindings"]}
        for binding in camera["bindings"]:
            binding["use_case_id"] = ids[binding["use_case_id"]]
            if "scene_trigger_use_case_ids" in binding:
                binding["scene_trigger_use_case_ids"] = [ids[uid] for uid in binding["scene_trigger_use_case_ids"]]
        cameras.append(camera)
    return {**state, "cameras": cameras, "revision": 1}


def isolation_run(args, enrolling):
    started = time.time()
    out = args.out / ("enrolling" if enrolling else "baseline")
    rig = ReplayRig(args, state=isolation_state(args), out=out, cancel_after=args.isolation_seconds + 60)
    try:
        rig.start()
        if not wait_for(lambda: all(rig.ready().get(c) == "healthy" for c in rig.camera_ids), 150):
            raise RuntimeError(f"Not all cameras became healthy: {rig.ready()}")
        preview_at = None
        if enrolling:
            sid, _ = rig.begin(args.isolation_seconds + 120)

            def preview_time():
                if rig.ready().get(rig.camera) != "enrolling":
                    return None
                return next((r["t"] for r in json_lines(out / "live.jsonl")
                             if r["message"].get("session_id") == sid and "invalid" not in r
                             and r["message"].get("type") == "enrollment_preview"), None)

            preview_at = wait_for(preview_time, 75)
            if preview_at is None:
                raise RuntimeError("Live enrollment frames did not arrive")

        def steady_start():
            logs = rig.podman("logs", "--tail", "200", rig.name)
            match = re.search(r"STEADY window starts .*epoch (\d+\.\d+)", logs.stdout + logs.stderr)
            return float(match[1]) if match else None

        steady_at = wait_for(steady_start, 80)
        if steady_at is None:
            raise RuntimeError("Engine did not start steady-state sampling")
        if preview_at is not None and preview_at > steady_at:
            raise RuntimeError("Enrollment became active after steady-state sampling started")
        time.sleep(max(0, steady_at + args.isolation_seconds - time.time()))
        expected = {cam: "enrolling" if enrolling and cam == rig.camera else "healthy" for cam in rig.camera_ids}
        if rig.ready() != expected:
            raise RuntimeError(f"Camera states at end of isolation sample: {rig.ready()}")
    finally:
        rig.close()
    metrics = {match[0]: [float(match[1]), float(match[2])] for match in re.findall(
        r"STEADY_CAM (\S+) main ([\d.]+) events_done [\d.]+ fire [\d.]+ gpu_latency median [\d.]+ p95 ([\d.]+)",
        (out / "container.log").read_text())}
    bad = [a for a in json_lines(out / "attempts.jsonl") if a.get("invalid") or a["status"] not in (200, 201)]
    journal = subprocess.run(["journalctl", "-k", "--since", f"@{int(started)}", "--no-pager"],
                             capture_output=True, text=True, check=True)
    hangs = journal.stdout.count("GPU HANG")
    return {"metrics_fps_p95_ms": metrics, "rejected_packages": len(bad), "gpu_hangs": hangs}


def check_isolation(args):
    baseline = isolation_run(args, enrolling=False)
    enrolling = isolation_run(args, enrolling=True)
    peers = [c["camera_id"] for c in isolation_state(args)["cameras"][1:]]
    differences = {}
    for cam in peers:
        before = baseline["metrics_fps_p95_ms"].get(cam)
        after = enrolling["metrics_fps_p95_ms"].get(cam)
        if before and after and min(before) > 0:
            differences[cam] = [round(abs(a - b) / b, 4) for b, a in zip(before, after)]
    passed = (len(differences) == len(peers) and all(max(delta) <= .05 for delta in differences.values())
              and not any(r["rejected_packages"] or r["gpu_hangs"] for r in (baseline, enrolling)))
    result = {"pass": passed, "baseline": baseline, "enrolling": enrolling, "relative_differences": differences}
    (args.out / "isolation-results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{'PASS' if passed else 'FAIL'} E9 {args.isolation_cameras} cameras {json.dumps(result)}", flush=True)
    return int(not passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("desired", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--control-video", type=Path)
    parser.add_argument("--same-subject-live-vectors", type=Path, help="JSON array of live AdaFace vectors verified as the same subject")
    parser.add_argument("--min-qualification-cosine", type=float,
                        help="Project-qualified median cutoff for optional real-sample matching")
    parser.add_argument("--capture-seconds", type=int, default=115)
    parser.add_argument("--enroll-fps", type=int, default=8)
    parser.add_argument("--isolation-cameras", type=int, choices=(4, 10))
    parser.add_argument("--isolation-seconds", type=int, default=150)
    parser.add_argument("--api-port", type=int, default=18678)
    parser.add_argument("--replay-port", type=int, default=19678)
    args = parser.parse_args()
    args.control_video = args.control_video or args.video
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if args.isolation_cameras:
        return check_isolation(args)
    rig = ReplayRig(args)
    try:
        rig.start()
        rig.exercise()
    finally:
        rig.close()
    return int(any(result["state"] != "PASS" for result in rig.results.values()))


if __name__ == "__main__":
    sys.exit(main())
