#!/usr/bin/env python3
"""face_schedule_patch.py: a face the engine already found is always used (user request 2026-12-29).

Found on camera88 (high camera, people side-on), traced face by face (~/Documents/face-check-2026-12-28/trace):
in this image the C step runs SCRFD, head pose and AdaFace before Python sees a face (metadata-driven extractor).
face_samples.process still gated people by AdaptiveFaceScheduler.due(): every evaluated frame with a person but no
usable face (pose-rejected, too small) called observe(None) and pushed next_due_at to +0.6 s, +1.5 s after 10 s,
+5 s after 30 s. Faces arrive every 0.5 s (FACE_INTERVAL=5 at 10 fps), so the found face was dropped when the person
was not due: 5 of 7 embedded faces on a 4.5 min clip, 2 of 4 people with no face sample at all. The scheduler only
saved model work in the old Python face path; here the work is already done. The earlier fix (comment 'may fall
between face-inference intervals') covers frames the detector did not run on, not frames where the face was rejected.

Change, metadata-driven path only: due = eligible people that have a face candidate on this frame. scheduler.due()
is still called for every eligible person (its seen / recovery bookkeeping), and everything after is unchanged:
quality minimum, scheduler.observe() selection / acquired / improvement rules, one sample per person, cooldown,
clear-face gate. The pure Python face path (not metadata-driven) is unchanged.
Usage: face_schedule_patch.py <integrate dir>
"""
import sys
from pathlib import Path

from patchlib import patch

SAMPLES = [
    ("        due = [person for person in eligible\n"
     "               if self.adaptive_scheduler.due(int(person.metadata[\"track_id\"]), now)]\n",
     "        due = self._due_people(eligible, now, metadata_driven)  # face_schedule_patch.py\n"),
    ("    def process(self, packet, people: list) -> list[Any]:\n",
     "    def _due_people(self, eligible, now, metadata_driven):\n"
     "        \"\"\"face_schedule_patch.py: with faces from the engine (metadata-driven) a person is due when the engine\n"
     "        found a face for them on this frame; the scheduler's timing only limits the Python face path's own work.\"\"\"\n"
     "        due = [person for person in eligible\n"
     "               if self.adaptive_scheduler.due(int(person.metadata[\"track_id\"]), now)]\n"
     "        if not metadata_driven:\n"
     "            return due\n"
     "        found = self.extractor.candidate_track_ids()\n"
     "        return [person for person in eligible if int(person.metadata[\"track_id\"]) in found]\n"
     "\n"
     "    def process(self, packet, people: list) -> list[Any]:\n"),
]
BRIDGE = [
    ("    def prepare(self, evaluated: bool, candidates: list[DlsFaceCandidate]) -> None:\n",
     "    def candidate_track_ids(self) -> set[int]:\n"
     "        \"\"\"face_schedule_patch.py: tracks the engine found a face for on the current frame.\"\"\"\n"
     "        return {int(track_id) for track_id in self._candidates}\n"
     "\n"
     "    def prepare(self, evaluated: bool, candidates: list[DlsFaceCandidate]) -> None:\n"),
]

if __name__ == "__main__":
    root = Path(sys.argv[1]) / "v8code" / "pipeline"
    patch(root / "face_samples.py", SAMPLES)
    patch(root / "dlstreamer_bridge.py", BRIDGE)
