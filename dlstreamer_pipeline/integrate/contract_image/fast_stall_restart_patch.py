"""V9-hos (user 2026-12-23): the engine stops itself after 20 s with frames in and nothing out once it has produced output
(60 s before that), instead of always 60 s. Cause: an i915 GPU hang resets the shared detector's GPU context and the
engine never recovers in-process (stall-gdb11); the supervisor restart is the recovery, so it should come sooner.
Rule and reasons: contract_glue.stall_seconds. Keeps the stall check of t2_parity_patch.py (main + quiet frames under 5 %), only its 60 s limit changes.
Applied after apply_contract_patch.py (thread dump) and t2_parity_patch.py.
    python3 fast_stall_restart_patch.py <integrate dir>"""
import sys
from pathlib import Path

from patchlib import patch

WATCH = [(
    "    status, stalled = [0], [0]\n",
    "    status, stall_state = [0], {}  # fast_stall_restart_patch.py\n"), (
    "        stalled[0] = stalled[0] + 1 if total_in > 0 and main_rate + quiet_rate < 0.05 * sum(c[\"fps\"] for c in cams if c[\"bin\"] is not None) else 0\n"
    "        if stalled[0] >= 6:\n"
    '            log("FATAL frames go in but none come out for 60 s")\n'
    '            contract_glue.dump_threads("stall: nothing out for 60 s")\n',
    "        stuck = total_in > 0 and main_rate + quiet_rate < 0.05 * sum(c[\"fps\"] for c in cams if c[\"bin\"] is not None)\n"
    "        stall_s = contract_glue.stall_seconds(stall_state, stuck, main_rate, REPORT)  # fast_stall_restart_patch.py\n"
    "        if stall_s:\n"
    '            log(f"FATAL frames go in but none come out for {stall_s} s")\n'
    '            contract_glue.dump_threads(f"stall: nothing out for {stall_s} s")\n')]

if __name__ == "__main__":
    patch(Path(sys.argv[1]) / "integrate9.py", WATCH)
