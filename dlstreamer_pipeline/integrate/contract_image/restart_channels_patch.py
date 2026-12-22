"""C8 fix (2026-12-22): a restarted camera event process gets fresh model-server reply channels.

Before: every restart of a camera's event process reused the camera's model-server reply queue. A process killed while
waiting for a reply kept that queue's read lock, so the restarted process never got a reply again: the camera stayed
"healthy", frames came in, but no events were made or delivered until the whole worker restarted.
- integrate9.start_events: contract_glue.renew_reply_channels() before the new process starts.
- model_server.Remote: request numbers carry the process id, so a late reply meant for the killed process is ignored.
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
    patch(root / "model_server.py", REMOTE)
    patch(root / "integrate9.py", START_EVENTS)
