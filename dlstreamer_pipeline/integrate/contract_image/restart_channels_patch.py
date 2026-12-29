"""C8 fix (2026-12-22): every camera event process gets its own model-server lines (request and reply).

Before: all cameras wrote requests into ONE shared queue, and each camera reused one reply queue across restarts.
1. a process killed while waiting for a reply kept the reply queue's read lock: the restarted camera never got a reply
   again ("healthy", frames in, no events) until the whole worker restarted.
2. a process killed half-way through writing a request left half a message in the shared queue: the model server
   waited for the rest forever, and EVERY camera stopped making events (still "healthy").
- integrate9: contract_glue.renew_reply_channels() for each camera's first event process and every restart (live-added
  cameras too: they start through start_events).
- model_server.serve: requests read per line by contract_glue.serve_lines (a broken line ends only its own reader);
  same models, devices and request handling, one submission at a time; a failing request still ends the server.
- model_server.Remote: request ids carry the process id, so a late reply meant for a killed process is ignored.
Usage: python3 restart_channels_patch.py <integrate dir of the build context>
"""
import sys
from pathlib import Path

from patchlib import patch

REMOTE = [
    ("        self.kind, self.cam, self.requests, self.response, self.rid = kind, cam, requests, response, 0\n",
     "        self.kind, self.cam, self.requests, self.response, self.rid = kind, cam, requests, response, 0\n"
     "        self.epoch = os.getpid() << 48  # restart_channels_patch.py: request ids unique per process\n"),
    ("        self.rid += 1\n"
     "        self.requests.put((self.cam, self.rid, self.kind, np.ascontiguousarray(inputs[0])))\n"
     "        while True:\n"
     "            rid, data = self.response.get(timeout=60)\n"
     "            if rid == self.rid:\n",
     "        self.rid += 1\n"
     "        want = self.epoch + self.rid  # a late reply for a killed earlier process of this camera never matches\n"
     "        self.requests.put((self.cam, want, self.kind, np.ascontiguousarray(inputs[0])))\n"
     "        while True:\n"
     "            rid, data = self.response.get(timeout=60)\n"
     "            if rid == want:\n"),
]

# model server: requests come on each process's private line (contract_glue.serve_lines); the work per request is the
# same as before (same models, devices, AsyncInferQueue of 4), one submission at a time under a lock.
SERVE = [
    ("            responses[cam].put((rid, np.array(request.get_output_tensor(0).data, copy=True)))\n",
     "            try:  # restart_channels_patch.py: the camera's line may be gone (process killed); never break the server\n"
     "                responses[cam].put((rid, np.array(request.get_output_tensor(0).data, copy=True)))\n"
     "            except (OSError, ValueError, KeyError):\n"
     "                pass\n"),
    ("    while True:\n"
     "        message = requests.get()\n"
     "        if message is None:\n"
     "            break\n"
     "        if message[0] == \"__add__\":  # reply channel of a camera added while running\n"
     "            responses[message[1]] = message[2]\n"
     "            continue\n"
     "        cam, rid, kind, tensor = message\n",
     "    import threading\n"
     "    import contract_glue\n"
     "\n"
     "    def handle(message):  # restart_channels_patch.py: one request, as one pass of the former loop\n"
     "        nonlocal action_unavailable, last\n"
     "        cam, rid, kind, tensor = message\n"),
    ("            if action_unavailable:\n"
     "                responses[cam].put((rid, None))\n"
     "                continue\n",
     "            if action_unavailable:\n"
     "                responses[cam].put((rid, None))\n"
     "                return\n"),
    ("    for q in queues.values():\n"
     "        q.wait_all()\n",
     "    contract_glue.serve_lines(requests, responses, handle, threading.Lock())\n"
     "    for q in queues.values():\n"
     "        q.wait_all()\n"),
]

# the first event process of each camera also gets its own lines (not only restarted ones)
FIRST_START = [
    ("                                      dict(paths, model_server=(ms_requests, ms_responses[c[\"name\"]]), model_info=model_info,\n"
     "                                           **scene_windows.worker_paths(c, ms_requests, ms_responses)), FACE_INTERVAL, c[\"shm\"].name))\n",
     "                                      contract_glue.renew_reply_channels(ctx, c[\"name\"], ms_requests, ms_responses,  # restart_channels_patch.py\n"
     "                                      dict(paths, model_server=(ms_requests, ms_responses[c[\"name\"]]), model_info=model_info,\n"
     "                                           **scene_windows.worker_paths(c, ms_requests, ms_responses))), FACE_INTERVAL, c[\"shm\"].name))\n"),
]

START_EVENTS = [
    ("        sys.argv[:] = _DLS_ARGV\n"
     "        c[\"proc\"] = ctx.Process(target=contract_glue.child, name=f\"events-{c['name']}\", daemon=True, args=c[\"proc_args\"])\n",
     "        args = list(c[\"proc_args\"])  # restart_channels_patch.py: new model-server reply channels (C8 fix)\n"
     "        args[8] = contract_glue.renew_reply_channels(ctx, c[\"name\"], ms_requests, ms_responses, args[8])\n"
     "        c[\"proc_args\"] = tuple(args)\n"
     "        sys.argv[:] = _DLS_ARGV\n"
     "        c[\"proc\"] = ctx.Process(target=contract_glue.child, name=f\"events-{c['name']}\", daemon=True, args=c[\"proc_args\"])\n"),
]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    patch(root / "model_server.py", REMOTE + SERVE)
    patch(root / "integrate9.py", FIRST_START + START_EVENTS)
    # Rebuild this source when its compressed-video tap changes; refresh the
    # event worker's copy of the ring capability on the same revision.
    patch(root / "integrate9.py", [
        ('            source_changed = url != c["url"] or fps != c["fps"]',
         '            clip_enabled = scene_windows.camera_clips({"config": config})\n'
         '            source_changed = (url != c["url"] or fps != c["fps"] or\n'
         '                              clip_enabled != scene_windows.camera_clips(c))'),
        ('            args[3] = config  #', '            args[8] = {**args[8], "scene_clips": clip_enabled}\n            args[3] = config  #'),
    ])
