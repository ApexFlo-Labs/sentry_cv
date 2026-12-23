"""V9-hos (design 5.3, 8.2): wiring of the fall and staff use cases into her engine and event process.
Part 1 (integrate9.py): every camera gets its own model-server line "<camera>#hos" (pose/staff worker), created with
the "#scene" line at start and on a live add, passed to the event process as paths["hos_server"], renewed on every
event-process start (contract_glue.LINES) and drained of leftovers like the others.
    python3 hospital_usecases_patch.py <integrate dir>"""
import sys
from pathlib import Path

from patchlib import patch

HOS_LINE = [(
    "    ms_responses.update(scene_windows.response_queues(ctx, cams))\n",
    "    ms_responses.update(scene_windows.response_queues(ctx, cams))\n"
    "    ms_responses.update({c[\"name\"] + \"#hos\": ctx.Queue() for c in cams})  # hospital_usecases_patch.py: pose/staff line\n"), (
    "            ms_requests.put((\"__add__\", c[\"name\"] + \"#scene\", contract_glue.ConnReply(writer_end)))\n",
    "            ms_requests.put((\"__add__\", c[\"name\"] + \"#scene\", contract_glue.ConnReply(writer_end)))\n"
    "        if c[\"name\"] + \"#hos\" not in ms_responses:  # hospital_usecases_patch.py: pose/staff line of a new camera id\n"
    "            reader_end, writer_end = ctx.Pipe(duplex=False)\n"
    "            ms_responses[c[\"name\"] + \"#hos\"] = contract_glue.ConnReply(reader_end)\n"
    "            ms_requests.put((\"__add__\", c[\"name\"] + \"#hos\", contract_glue.ConnReply(writer_end)))\n"), (
    "**scene_windows.worker_paths(c, ms_requests, ms_responses)",
    "**scene_windows.worker_paths(c, ms_requests, ms_responses), hos_server=(ms_requests, ms_responses[c[\"name\"] + \"#hos\"])",
    2), (
    "for k in (c[\"name\"] + \"#scene\",) if k in ms_responses]",
    "for k in (c[\"name\"] + \"#scene\", c[\"name\"] + \"#hos\") if k in ms_responses]")]

# Part 2 (v8_events.py): role on every event of a person inside a staff_classification area; Hospital.step after V8's
# per-person rules on each evaluated frame (same people, same time, same frame id).
RULES = [(
    '"source_frame_id": frame_id, **fields}',
    '"source_frame_id": frame_id, **fields,\n'
    '                **(self._hospital.role_fields(fields.get("presence_id"))  # hospital_usecases_patch.py: role\n'
    '                   if getattr(self, "_hospital", None) is not None and self._hospital.active and "presence_id" in fields\n'
    '                   else {})}'), (
    '        with self._measure("presence.loss_recovery"):\n',
    '        if getattr(self, "_hospital", None) is not None and self._hospital.active:  # hospital_usecases_patch.py\n'
    '            with self._measure("hospital.policy"):\n'
    '                self._hospital.step(packet, [d for d in detections if d.class_name == "pedestrian"], now, frame_id)\n'
    '        with self._measure("presence.loss_recovery"):\n'), (
    '            containing = {identifier for identifier, zone in self.zones.items() if inside(point, zone["poly"])}\n',
    '            containing = {identifier for identifier, zone in self.zones.items() if inside(point, zone["poly"])}\n'
    '            if kind == "person" and getattr(self, "_hospital", None) is not None and self._hospital.active:\n'
    '                self._hospital.note_point(state["id"], point)  # hospital_usecases_patch.py: this frame\'s staff area\n')]

# Part 3 (event_worker_shm.py): the camera's HosWorker on its "#hos" line, Hospital attached to her V8 pipeline,
# live reconfigure, the current frame and its pts for evidence and crops, the motion-gate hold (header slot 110,
# CLOCK_MONOTONIC ns, read by cmotion.c), worker counters in the camera's stats, worker stopped at the end.
WORKER = [(
    '"fire_frame_exact", "fire_frame_later", "ready_pid"]',
    '"fire_frame_exact", "fire_frame_later", "ready_pid",\n'
    '         "pose_req", "pose_skipped", "staff_req", "staff_skipped", "hos_dropped", "hos_stale", "hos_crop_gone"]'), (
    '    last_main, last_fire, frame_count = int(H[0]), int(H[1]), 0  # CONTRACT: no replay of a previous camera\'s messages\n',
    '    hospital = hos_worker = None  # hospital_usecases_patch.py: fall detection + staff classification (V9-hos)\n'
    '    hos_frame = [None]\n'
    '    HOS_STATS = {"pose_req": "pose_req", "pose_skipped": "pose_skipped", "staff_req": "staff_req",\n'
    '                 "staff_skipped": "staff_skipped", "dropped": "hos_dropped", "stale": "hos_stale", "crop_gone": "hos_crop_gone"}\n'
    '    if paths.get("hos_server") is not None:\n'
    '        import hos_worker as _hw\n'
    '        from hospital import Hospital\n'
    '        hos_worker = _hw.HosWorker(name, _hw.remote_factory(name, *paths["hos_server"]), _hw.nv12_crop(request_crop))\n'
    '        hos_worker.start()\n'
    '\n'
    '        def _hos_hold(until):  # motion gate stays active until this CLOCK_MONOTONIC time (cmotion.c)\n'
    '            H[110] = int(until * 1e9)\n'
    '        hospital = Hospital(v8, hos_worker, lambda: hos_frame[0], _hos_hold)\n'
    '        v8._hospital = hospital\n'
    '        print(f"{time.strftime(\'%T\')} {name}: hospital use cases: fall {bool(hospital.fall_bindings)}, "\n'
    '              f"staff {bool(hospital.staff_bindings)} (pose/staff via the #hos model-server line)", flush=True)\n'
    '    last_main, last_fire, frame_count = int(H[0]), int(H[1]), 0  # CONTRACT: no replay of a previous camera\'s messages\n'), (
    '                    v8.reconfigure(message[1])\n',
    '                    v8.reconfigure(message[1])\n'
    '                    if hospital is not None:  # hospital_usecases_patch.py\n'
    '                        hospital.reconfigure(v8.bindings, v8.zones)\n'), (
    '                    v8.reconfigure(config, authoritative=len(message) > 2)\n',
    '                    v8.reconfigure(config, authoritative=len(message) > 2)\n'
    '                    if hospital is not None:  # hospital_usecases_patch.py\n'
    '                        hospital.reconfigure(v8.bindings, v8.zones)\n'), (
    '                        v8.process(packet, faces)\n',
    '                        if hospital is not None:  # hospital_usecases_patch.py: frame + pts for evidence and crops\n'
    '                            packet.analytics_state["pts"] = pts\n'
    '                            hos_frame[0] = packet.frame\n'
    '                        v8.process(packet, faces)\n'
    '                        hos_frame[0] = None\n'), (
    '        _status.tick()\n',
    '        if hos_worker is not None:  # hospital_usecases_patch.py\n'
    '            for _k, _v in hos_worker.counters.items():\n'
    '                if _k in HOS_STATS:\n'
    '                    stats[s[HOS_STATS[_k]]] = _v\n'
    '        _status.tick()\n'), (
    '    if scene_worker is not None:\n        scene_worker.stop()\n',
    '    if hos_worker is not None:  # hospital_usecases_patch.py\n        hos_worker.stop()\n'
    '    if scene_worker is not None:\n        scene_worker.stop()\n')]

# Part 4 (sentinel_v8_handoff.py): fall events are critical deliveries, as fire was.
DELIVERY = [(
    'CRITICAL_EVENTS = {"fire_smoke_suspected", "fire_smoke_cleared"}',
    'CRITICAL_EVENTS = {"fire_smoke_suspected", "fire_smoke_cleared", "fall_detected", "fall_recovered"}  # hospital_usecases_patch.py'), (
    # final review I8: a fall_recovered is delivered only after its fall_detected was acknowledged by the Delivery
    # Agent (durable/duplicate); if that detection failed, the recovery is dropped (never an orphan recovery).
    "MAX_IN_FLIGHT = 4\n",
    "MAX_IN_FLIGHT = 4\n"
    "\n\n"
    "class FallOrder:  # hospital_usecases_patch.py (final review I8)\n"
    "    def __init__(self, wait_s=120.0):\n"
    "        self.cv, self.wait_s = threading.Condition(), wait_s\n"
    "        self.pending, self.failed = set(), set()\n"
    "\n"
    "    @staticmethod\n"
    "    def _fall(request):\n"
    "        obs = (request.get(\"manifest\") or {}).get(\"observation\") or {}\n"
    "        return obs.get(\"event_type\"), obs.get(\"fall_episode_id\")\n"
    "\n"
    "    def admitted(self, request):\n"
    "        kind, episode = self._fall(request)\n"
    "        if kind == \"fall_detected\" and episode:\n"
    "            with self.cv:\n"
    "                self.pending.add(episode)\n"
    "\n"
    "    def release(self, request):\n"
    "        kind, episode = self._fall(request)\n"
    "        if kind != \"fall_recovered\" or not episode:\n"
    "            return True\n"
    "        with self.cv:\n"
    "            self.cv.wait_for(lambda: episode not in self.pending, timeout=self.wait_s)\n"
    "            return episode not in self.pending and episode not in self.failed\n"
    "\n"
    "    def finished(self, request, ok):\n"
    "        kind, episode = self._fall(request)\n"
    "        if kind == \"fall_detected\" and episode:\n"
    "            with self.cv:\n"
    "                self.pending.discard(episode)\n"
    "                if not ok:\n"
    "                    self.failed.add(episode)\n"
    "                self.cv.notify_all()\n"
    "\n"
    "\n"
    "FALL_ORDER = FallOrder()\n"), (
    "            self.counters[\"admitted\"] += 1\n",
    "            self.counters[\"admitted\"] += 1\n"
    "            FALL_ORDER.admitted(request)  # hospital_usecases_patch.py (final review I8)\n"), (
    "                outcome = self._deliver(retained.request)\n",
    "                if not FALL_ORDER.release(retained.request):  # hospital_usecases_patch.py: its detection failed\n"
    "                    raise RuntimeError(\"fall_recovered dropped: its fall_detected was not delivered\")\n"
    "                outcome = self._deliver(retained.request)\n"), (
    "                if completion is not None:\n"
    "                    completion.set_result(result)\n",
    "                FALL_ORDER.finished(retained.request, result[\"ok\"])  # hospital_usecases_patch.py (final review I8)\n"
    "                if completion is not None:\n"
    "                    completion.set_result(result)\n")]

# Part 5 (integrate9.py): the motion gate gets the camera's hold slot as soon as the shared header exists (at start
# and for a branch built live; a reused idle branch keeps its header and its pointer).
HOLD = [(
    '        c["hdr"][:] = 0\n',
    '        c["hdr"][:] = 0\n'
    '        motion_gate.set_hold(c)  # hospital_usecases_patch.py: H[110] keeps a fall camera\'s gate active\n', 2)]

# Part 6 (integrate9.py, contract run 2026-12-23 C6): the leftover drain before a camera's event process starts must
# not raise on a torn reply (a stopped process can leave half of a large reply in its old pipe).
DRAIN = [(
    """            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        args = list(c["proc_args"])""",
    """            contract_glue.drain_leftovers(q)  # hospital_usecases_patch.py: a torn leftover ends the drain
        args = list(c["proc_args"])""")]

if __name__ == "__main__":
    root = Path(sys.argv[1])
    patch(root / "integrate9.py", HOS_LINE + HOLD + DRAIN)
    patch(root / "v8code/pipeline/v8_events.py", RULES)
    patch(root / "event_worker_shm.py", WORKER)
    patch(root / "v8code/pipeline/sentinel_v8_handoff.py", DELIVERY)
