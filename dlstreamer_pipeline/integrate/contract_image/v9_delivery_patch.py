"""Apply V9 delivery recovery to the shared handoff source in the image build."""
import sys
from pathlib import Path

from patchlib import patch

patch(Path(sys.argv[1]) / "v8code/pipeline/sentinel_v8_handoff.py", [
    ('if event.get("trigger") == "interval":', 'if event.get("trigger") in ("interval", "window"):'),
    ('        self.last_error: str | None = None\n',
     '        self.last_error: str | None = None\n'
     '        self.status_write_failed = False\n'),
    ('        self.status_path.parent.mkdir(parents=True, exist_ok=True)\n', ''),
    ('        temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")\n'
     '        os.replace(temporary, self.status_path)\n',
     '        try:\n'
     '            self.status_path.parent.mkdir(parents=True, exist_ok=True)\n'
     '            temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")\n'
     '            os.replace(temporary, self.status_path)\n'
     '        except OSError as exc:\n'
     '            if not self.status_write_failed:\n'
     '                logger.warning("V9 handoff status write failed for %s: %s", self.status_path, exc)\n'
     '            self.status_write_failed = True\n'
     '        else:\n'
     '            self.status_write_failed = False\n'),
    ('REQUEST_TIMEOUT_SECONDS = 30.0\n',
     'REQUEST_TIMEOUT_SECONDS = 30.0\n'
     'ENROLLMENT_DELIVERY_TIMEOUT_SECONDS = 230.0  # Below enrollment_handoff.REPLY_TIMEOUT.\n'),
    ('        completion = Future()\n',
     '        completion = Future()\n'
     '        deadline = time.monotonic() + ENROLLMENT_DELIVERY_TIMEOUT_SECONDS\n'),
    ('"camera_id": observation["camera_id"], "completion": completion,',
     '"camera_id": observation["camera_id"], "completion": completion, "deadline": deadline,'),
    ('                return completion.result(timeout=.5)\n',
     '                remaining = deadline - time.monotonic()\n'
     '                if remaining <= 0:\n'
     '                    return {"status": 0, "ok": False, "reason": "delivery_handoff_timeout"}\n'
     '                return completion.result(timeout=min(.5, remaining))\n'),
    ('        for attempt in range(6):\n'
     '            if attempt:\n'
     '                self.stop_requested.wait(RETRY_DELAYS_SECONDS[attempt - 1])\n'
     '            connection = _UnixHTTPConnection(self.socket_path, REQUEST_TIMEOUT_SECONDS)\n',
     '        deadline = request.get("deadline", float("inf"))\n'
     '        for attempt in range(6):\n'
     '            if attempt:\n'
     '                delay = min(RETRY_DELAYS_SECONDS[attempt - 1], deadline - time.monotonic())\n'
     '                self.stop_requested.wait(delay)\n'
     '            remaining = deadline - time.monotonic()\n'
     '            if remaining <= 0:\n'
     '                raise RuntimeError("delivery_handoff_timeout")\n'
     '            connection = _UnixHTTPConnection(self.socket_path, min(REQUEST_TIMEOUT_SECONDS, remaining))\n'),
])
