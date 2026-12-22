#!/usr/bin/env python3
"""Fixes from the whole-pipeline review of 2026-12-09 (~/Documents/pipeline-review-2026-12-09/VERIFIED.md), user
decision "fix everything confirmed". Applied LAST (after every other *_patch.py); every replacement must match exactly
once, or the build stops.

  F2  event process: the per-frame latency list is bounded (it grew ~75 MB per camera per day until shutdown).
  F3  fire/smoke evidence = the fire result's own frame (same stream time, held on the main branch), else the first
      held frame after it (a fire box opens the motion gate), else the newest; the event takes the picture's time.
      Before: always the newest main frame, labelled with the fire result's time.
  F4  a revision counts as applied only when every camera that got new settings confirmed them: each camera process
      answers in its shared stats (cfg_ok / cfg_fail = revision generation); the engine writes
      <cameras file>.applied.json (sha of the file, ok, failed cameras); dls_entrypoint.py waits for it.
      Must-arrive messages (settings, camera status) are queued and retried in order, never dropped after 5 s.
  F5  while a camera is unavailable, camera_health "unavailable" is repeated every 30 s (before: one, then silence).
  F10 one camera's event-process crashes never stop the engine: its count restarts after 10 min alive; after 5
      crashes in a row it backs off (60 s doubling to 10 min) and keeps trying. Before: 6th crash ever = engine exit.
  F25 desired fps is kept as given (GStreamer fraction: 0.5 -> 1/2, 7.5 -> 15/2). Before: int(round()) (0.5 -> 0).
  F26 frame ids stay within the 200-character schema limit for long camera ids (prefix + hash).
  B2  track_lost / presence_ended_unknown for every subject owner the contract allows (presence apps, person_identity,
      anpr). Before: presence apps only, so anpr/identity-owned presences never ended.
  B3  a zone/line revision keeps open fire/smoke episodes (their counters restart), so fresh negatives can clear them.
  B5  a removed ANPR use case leaves no open plate attempts behind (they sent plate_outcome for it).
  B9  a presence keeps its owner while that binding stays enabled (contract stableWhileBindingEnabled).

    review_fixes_patch.py <context>/home/chandana_optimization/integrate
"""
import sys
from pathlib import Path

from patchlib import patch

ROOT = Path(sys.argv[1])
ENGINE, WORKER, V8 = ROOT / "integrate9.py", ROOT / "event_worker_shm.py", ROOT / "v8code" / "pipeline" / "v8_events.py"

patch(ENGINE, [
    # F25
    ('int(round(worker["processing"]["fps"]))', 'float(worker["processing"]["fps"])', 3),
    ("framerate={cam['fps']}/1 ! tee name=t", "framerate={_rate(cam['fps'])} ! tee name=t"),
    ('DESIRED = os.path.abspath(sys.argv[1])\n',
     'DESIRED = os.path.abspath(sys.argv[1])\n\n\n'
     'def _rate(fps):\n'
     '    """review fix F25: the desired fps as a GStreamer fraction (0.5 -> 1/2, 7.5 -> 15/2), never rounded."""\n'
     '    import fractions\n'
     '    f = fractions.Fraction(fps).limit_denominator(1000)\n'
     '    return f"{f.numerator}/{f.denominator}"\n'),
    # F4: must-arrive messages are queued in order and retried by the watchdog, never dropped
    ('''    def send(cam, message, droppable=True):
        try:
            if droppable:
                cam["inbox"].put_nowait(message)
            else:
                cam["inbox"].put(message, timeout=5)
            cam["queued"] += 1
            return True
        except queue.Full:
            cam["dropped"] += 1
            return False
''', '''    def send(cam, message, droppable=True):
        if not droppable and cam.get("must_send"):  # review fix F4: behind earlier must-arrive messages, in order
            cam["must_send"].append(message)
            return True
        try:
            if droppable:
                cam["inbox"].put_nowait(message)
            else:
                cam["inbox"].put(message, timeout=5)
            cam["queued"] += 1
            return True
        except queue.Full:
            if not droppable:  # review fix F4: kept and retried every second by the watchdog (resend_must)
                cam.setdefault("must_send", []).append(message)
                log(f"{cam['name']}: event process busy; a must-arrive message waits ({message[0]})")
                return True
            cam["dropped"] += 1
            return False

    def resend_must():
        for cam in cams:
            pending = cam.get("must_send")
            while pending:
                try:
                    cam["inbox"].put_nowait(pending[0])
                except queue.Full:
                    break
                pending.pop(0)
                cam["queued"] += 1
'''),
    # F4: the revision is read as bytes (its sha goes into the confirmation)
    ('''            workers = json.loads(Path(DESIRED).read_text(encoding="utf-8"))["cameras"]
        except (OSError, ValueError, KeyError):
            return  # being replaced: next check
        rev["mtime"] = mtime
''', '''            raw = Path(DESIRED).read_bytes()
            workers = json.loads(raw.decode("utf-8"))["cameras"]
        except (OSError, ValueError, KeyError):
            return  # being replaced: next check
        rev["mtime"] = mtime
        import hashlib
        rev["gen"] = rev.get("gen", 0) + 1  # review fix F4: this revision's generation, confirmed by each camera
        ack = {"sha": hashlib.sha256(raw).hexdigest(), "gen": rev["gen"], "wait": set(), "failed": [],
               "starting": {}, "retiring": {}, "deadline": time.monotonic() + 45}
'''),
    ('''                send(c, ("config", config), droppable=False)
                changed.append(f"{c['name']}: settings applied live")
''', '''                send(c, ("config", config, rev["gen"]), droppable=False)
                ack["wait"].add(c["name"])  # review fix F4: applied when the camera process confirms
                changed.append(f"{c['name']}: settings sent live")
'''),
    ('''        for c in [c for c in cams if c["name"] not in by_id]:
            remove_camera(c)
''', '''        for c in [c for c in cams if c["name"] not in by_id]:
            ack["retiring"][c["name"]] = c
            remove_camera(c)
'''),
    ('''                restart_events(c, "new revision: fps, source or embedding profiles changed")
''', '''                ack["starting"][c["name"]] = c
                if not c.get("proc_restarting"):
                    restart_events(c, "new revision: source or FPS changed")
'''),
    ('''                changed.append(f"{worker['camera_id']}: added ({add_camera(worker)})")
''', '''                changed.append(f"{worker['camera_id']}: added ({add_camera(worker)})")
                ack["starting"][worker["camera_id"]] = cams[-1]
'''),
    ('''        log(f"new revision applied per camera: {changed or 'no camera changed'}")
''', '''        log(f"new revision applied per camera: {changed or 'no camera changed'}")
        rev["ack"] = ack
        check_ack()

    def check_ack():
        """review fix F4: <cameras file>.applied.json once every camera that got new settings confirmed them (or one
        failed, or 45 s without an answer); dls_entrypoint.py reports the revision applied only after ok."""
        ack = rev.get("ack")
        if ack is None:
            return
        ok_i, fail_i = event_worker.STATS.index("cfg_ok"), event_worker.STATS.index("cfg_fail")
        ready_i = event_worker.STATS.index("ready_pid")
        by_name = {c["name"]: c for c in cams}
        for cam_name in list(ack["wait"]):
            c = by_name.get(cam_name)
            if c is None or c["stats"][fail_i] == ack["gen"]:
                ack["wait"].discard(cam_name)
                ack["failed"].append(cam_name)
            elif c["stats"][ok_i] == ack["gen"] and c["proc"].is_alive():
                ack["wait"].discard(cam_name)
        for cam_name, c in tuple(ack["starting"].items()):
            proc = c["proc"]
            if c["proc_restarting"]:
                continue
            if not proc.is_alive():
                ack["failed"].append(cam_name)
                del ack["starting"][cam_name]
            elif c["stats"][ready_i] == proc.pid:
                del ack["starting"][cam_name]
        ack["retiring"] = {name: c for name, c in ack["retiring"].items() if c["proc_restarting"]}
        waiting = ack["wait"] | ack["starting"].keys() | ack["retiring"].keys()
        if waiting and time.monotonic() < ack["deadline"]:
            return
        no_answer = sorted(waiting)
        out = {"sha": ack["sha"], "ok": not ack["failed"] and not no_answer, "failed": ack["failed"],
               "no_answer": no_answer, "at": time.time()}
        tmp = DESIRED + ".applied.json.tmp"
        try:
            Path(tmp).write_text(json.dumps(out), encoding="utf-8")
            os.replace(tmp, DESIRED + ".applied.json")
        except OSError as exc:
            log(f"revision confirmation not written: {exc}")
        rev["ack"] = None
        log(f"revision confirmation: {'all cameras applied it' if out['ok'] else out}")
'''),
    ('''    def watchdog():
        motion_gate.publish(cams)''', '''    def watchdog():
        if not ms_proc.is_alive():
            log(f"FATAL shared model server exited ({ms_proc.exitcode}); restarting with fresh model queues")
            status[0] = MODEL_SERVER_EXIT
            loop.quit()
            return False
        resend_must()  # review fix F4
        check_ack()
        motion_gate.publish(cams)'''),
    ('def _rate(fps):\n', 'MODEL_SERVER_EXIT = 7\n\n\ndef _rate(fps):\n'),
    ('''    for c in cams:
        try:
            c["inbox"].put(("stop",), timeout=5)
        except queue.Full:
            pass
    for c in cams:
        c["proc"].join(timeout=20)
''', '''    for c in cams:
        if status[0] == MODEL_SERVER_EXIT:
            # A model reply can never arrive. Let the supervisor rebuild the shared queues.
            c["proc"].terminate()
            continue
        try:
            c["inbox"].put(("stop",), timeout=5)
        except queue.Full:
            pass
    for c in cams:
        c["proc"].join(timeout=20)
'''),
    ('''    def start_events(c):
        """Start c's event process from c["proc_args"]; main loop thread only (PR_SET_PDEATHSIG follows the creating thread)."""
''', '''    def start_events(c):
        """Start c's event process from c["proc_args"]; main loop thread only (PR_SET_PDEATHSIG follows the creating thread)."""
        c["stats"][event_worker.STATS.index("ready_pid")] = 0
        c["must_send"] = []
'''),
    ('''            time.sleep(1)
            while True:
                try:
                    ms_responses[c["name"]].get_nowait()
                except queue.Empty:
                    break
            old = c["proc"]
            sys.argv[:] = _DLS_ARGV  # spawn re-runs this file in the child with the parent's current sys.argv
            c["proc"] = ctx.Process(target=contract_glue.child, name=old.name, daemon=True, args=c["proc_args"])
            c["proc"].start()
            if c["bin"] is not None and c["seen"]:
                send(c, ("status", "healthy", "none"), droppable=False)
''', '''            start_events(c)
'''),
    ('''            if now - max(cam["last"], cam["t0"]) > (TIMEOUT if cam["seen"] else cam["grace"]):
''', '''            timeout = max(TIMEOUT, 1 / cam["fps"] + 2) if cam["seen"] else cam["grace"]
            if now - max(cam["last"], cam["t0"]) > timeout:
'''),
    ('''        cg.creader_attach_in(cam["creader"], ctypes.c_void_p(hash(src)))  # frame counting in C
''', '''        ingress = cam["bin"].get_by_name("tail").get_static_pad("sink")
        cg.creader_attach_in(cam["creader"], ctypes.c_void_p(hash(ingress)))  # arrival before the leaky queue
'''),
    # F10
    ('''        for c in [c for c in cams if not c["proc"].is_alive() and not c.get("proc_restarting")]:
            c["restarts"] = c.get("restarts", 0) + 1
            if c["restarts"] > 5:
                log(f"FATAL event process of {c['name']} stopped again after 5 restarts")
                status[0] = 5
                loop.quit()
                return True
            log(f"{c['name']}: event process stopped (exit {c['proc'].exitcode}); restarting it ({c['restarts']}/5)")
''', '''        for c in [c for c in cams if not c["proc"].is_alive() and not c.get("proc_restarting")]:
            # review fix F10: one camera never stops the engine. Its count restarts after 10 min alive; after 5
            # crashes in a row it waits (60 s doubling to 10 min) and keeps trying; the other cameras run on.
            now_m = time.monotonic()
            if now_m < c.get("proc_retry_at", 0.0):
                continue
            if now_m - c.get("proc_started_at", 0.0) >= 600:
                c["restarts"] = 0
            c["restarts"] = c.get("restarts", 0) + 1
            if c["restarts"] > 5 and not c.get("proc_waited"):
                wait = min(600, 60 * 2 ** min(4, c["restarts"] - 6))
                c["proc_retry_at"], c["proc_waited"] = now_m + wait, True
                c["restarts"] -= 1  # counted when it really restarts
                log(f"{c['name']}: event process stopped {c['restarts']} times in a row (exit {c['proc'].exitcode}); "
                    f"next restart in {wait} s; the other cameras keep running")
                continue
            c["proc_waited"], c["proc_started_at"] = False, now_m
            log(f"{c['name']}: event process stopped (exit {c['proc'].exitcode}); restarting it ({c['restarts']} in a row)")
'''),
])

patch(WORKER, [
    # F25: retain the configured rate in tracking and health telemetry.
    ('fps = int(round(config["processing"]["fps"]))', 'fps = float(config["processing"]["fps"])'),
    # F4 confirmations + F3 counters in the shared stats
    ('"pix_gone_event_dropped"]', '"pix_gone_event_dropped", "cfg_ok", "cfg_fail", "fire_frame_exact", "fire_frame_later", "ready_pid"]'),
    ('''    t_ready, cpu_ready = time.monotonic(), sum(os.times()[:2])
''', '''    stats[s["ready_pid"]] = os.getpid()
    t_ready, cpu_ready = time.monotonic(), sum(os.times()[:2])
'''),
    ('                    v8.reconfigure(config)\n',
     '                    v8.reconfigure(config, authoritative=len(message) > 2)\n'),
    ('''                    print(f"{time.strftime('%T')} {name}: settings of revision {v8.config['config_revision']} applied live", flush=True)
''', '''                    print(f"{time.strftime('%T')} {name}: settings of revision {v8.config['config_revision']} applied live", flush=True)
                    if len(message) > 2:  # review fix F4: confirmed to the engine
                        stats[s["cfg_ok"]] = message[2]
'''),
    ('''                    print(f"{time.strftime('%T')} {name}: settings not applied: {type(exc).__name__}: {exc}", flush=True)
''', '''                    print(f"{time.strftime('%T')} {name}: settings not applied: {type(exc).__name__}: {exc}", flush=True)
                    if len(message) > 2:  # review fix F4: the engine reports the revision failed
                        stats[s["cfg_fail"]] = message[2]
'''),
    # F2
    ('''    latencies = []
    running = True
''', '''    latencies = collections.deque(maxlen=20000)  # review fix F2: the last ~40 min at 8 fps (was unbounded)
    running = True
'''),
    # F5
    ('''        quiet_now = int(H[100])  # T2 parity D''', '''        v8.health_tick(time.time())  # review fix F5: camera_health while unavailable, every 30 s
        quiet_now = int(H[100])  # T2 parity D'''),
    # F3
    ('''    def latest_pixels():
        if ondemand:  # newest held frame, copied on request
            before = max(int(slot_hdr(pix_off(i))[0]) for i in range(L["ps"]))
            request(-1)
            deadline = time.monotonic() + 0.08
            while time.monotonic() < deadline:
                for i in range(L["ps"]):
                    h = slot_hdr(pix_off(i))
                    if int(h[0]) > before:
                        return find_pixels(int(h[1]), 0)
                time.sleep(0.002)
            return None
        best, best_i = 0, -1
        for i in range(L["ps"]):
            n = int(slot_hdr(pix_off(i))[0])
            if n > best:
                best, best_i = n, i
        return find_pixels(int(slot_hdr(pix_off(best_i))[1]), 0) if best_i >= 0 else None
''', '''    def newest_pts():
        """Stream time of the newest held main frame (copied into the pix ring on request), or None."""
        if ondemand:
            before = max(int(slot_hdr(pix_off(i))[0]) for i in range(L["ps"]))
            request(-1)
            deadline = time.monotonic() + 0.08
            while time.monotonic() < deadline:
                for i in range(L["ps"]):
                    h = slot_hdr(pix_off(i))
                    if int(h[0]) > before:
                        return int(h[1])
                time.sleep(0.002)
            return None
        best, best_i = 0, -1
        for i in range(L["ps"]):
            n = int(slot_hdr(pix_off(i))[0])
            if n > best:
                best, best_i = n, i
        return int(slot_hdr(pix_off(best_i))[1]) if best_i >= 0 else None

    def fire_pixels(pts):
        """review fix F3: (frame, its pts) for a fire/smoke result at stream time pts - its own frame when the main
        branch still holds it, else the first held frame after it (a fire box opens the motion gate), waited for up
        to 2 s, else the newest held frame; (None, None) without pixels."""
        frame = find_pixels(pts)
        if frame is not None:
            add("fire_frame_exact", 1)
            return frame, pts
        deadline, got = time.monotonic() + 2.0, None
        while True:
            p = newest_pts()
            if p is not None:
                got = p
                if p >= pts:
                    break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        frame = find_pixels(got, 0) if got is not None else None
        if frame is None:
            return None, None
        add("fire_frame_later", 1)
        return frame, got
'''),
    ('''                    frame = latest_pixels() if needed else None
                    if needed and frame is None:
''', '''                    frame, frame_pts = fire_pixels(pts) if needed else (None, None)
                    if frame_pts is not None and frame_pts != pts:
                        observed += (frame_pts - pts) / 1e9  # review fix F3: event and picture carry the picture's time
                    if needed and frame is None:
'''),
])

patch(V8, [
    # F26
    ('''        self.last_health = 0.0
        self.health_state = "healthy"
''', '''        self.last_health = 0.0
        self.health_state = "healthy"
        self.unavailable_reason = "none"
        # review fix F26: frame ids "<camera>:<n>" stay within the schemas' 200 characters for long camera ids
        self.frame_base = (self.camera_id if len(self.camera_id) <= 150 else
                           f"{self.camera_id[:100]}~{hashlib.sha1(self.camera_id.encode()).hexdigest()[:16]}")
'''),
    ('f"{self.camera_id}:{index}")', 'f"{self.frame_base}:{index}")'),
    ('frame_id = f"{self.camera_id}:hazard:{packet.index}"', 'frame_id = f"{self.frame_base}:hazard:{packet.index}"'),
    ('frame_id = f"{self.camera_id}:{packet.index}"', 'frame_id = f"{self.frame_base}:{packet.index}"'),
    # F5
    ('''            self.health_state = "unavailable"
''', '''            self.health_state = "unavailable"
            self.unavailable_reason, self.last_health = reason, now  # review fix F5: repeated by health_tick
'''),
    ('''    def _event(self, event_type, now, frame_id''', '''    def health_tick(self, now: float) -> None:
        """review fix F5: while the camera is unavailable no frame arrives, so the frame-driven heartbeat stops; repeat
        camera_health "unavailable" every 30 s so management can tell a camera still down from a silent edge."""
        if self.health_state != "unavailable" or now - self.last_health < 30:
            return
        self.last_health = now
        self._persist(self._event("camera_health", now, None,
                                  state="unavailable", reason=self.unavailable_reason, as_of=utc(now),
                                  last_reliable_at=utc(self.last_reliable_at) if self.last_reliable_at is not None else None,
                                  sampling_gap_seconds=max(0.0, now - self.last_reliable_at) if self.last_reliable_at is not None else 0.0))

    def _event(self, event_type, now, frame_id'''),
    # B2
    ('''        return owner is not None and owner.get("app") in {
            "vehicle_presence", "person_presence",
        }
''', '''        return owner is not None and owner.get("app") in {  # review fix B2: every owner app of the contract
            "vehicle_presence", "person_presence", "person_identity", "anpr",
        }
'''),
    # B5
    ('''            affected_episodes = set(state["episodes"]) & changed_zones
''', '''            for use_case_id in [u for u in state.get("plate_attempts", {})
                                if (binding_by_id.get(u) or {}).get("app") != "anpr"]:
                state["plate_attempts"].pop(use_case_id, None)  # review fix B5: no outcome for a removed use case
            affected_episodes = set(state["episodes"]) & changed_zones
'''),
    # B9
    ('''            width_height = state.get("frame_size")
            if width_height is None:
                state["owner"] = replacement
                continue
''', '''            width_height = state.get("frame_size")
            if width_height is None or replacement is not None:
                state["owner"] = replacement  # review fix B9: stable while its binding stays enabled (contract)
                continue
'''),
    # B3
    ('''            self.hazards.clear()
''', '''            # review fix B3: open fire/smoke episodes stay open (their counters restart) so they can still be cleared
            self.hazards = {
                key: {"positive_samples": [], "last_bbox": None, "negative_started": None, "negative_count": 0,
                      "last_evaluated_at": None, "episode": value["episode"]}
                for key, value in self.hazards.items()
                if value.get("episode") is not None and (binding_by_id.get(key[0]) or {}).get("app") == "fire_smoke"
                and (key[1] is None or key[1] in self.zones)
            }
'''),
])
