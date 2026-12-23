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

if __name__ == "__main__":
    root = Path(sys.argv[1])
    patch(root / "integrate9.py", HOS_LINE)
