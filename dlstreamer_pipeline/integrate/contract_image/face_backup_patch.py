#!/usr/bin/env python3
"""face_backup_patch.py: a face looking down 25-30 degrees is kept as a BACKUP face (user decision 2026-12-30).

Why: on a high camera (camera88) a person's face is level with the camera (<= 25 down) for less than a second while
walking in; face checks run every 5th frame, so whether one check lands in that moment is luck. The 12:33 man of
camera88_2026-12-29_12-25 had close faces at 26.1 and 26.7 down (rejected) in one run and one at 23.7 (kept) in another.
Measured 2026-12-29, one video at a time (8 videos, 702 faces, 111 people; ~/Documents/face-check-2026-12-29/measure):
25-30 down faces still match their own person (own cos 0.58 vs 0.25 best other person; normal faces 0.67 vs 0.39).
Turned-sideways faces were the clustering problem (2026-12-29: about half matched the wrong person), so only DOWN
is widened; looking up, sideways and tilt limits are unchanged.

Rule, same for every camera:
- engine (C pose gate, both paths) and the Python pose check keep a face down <= HEAD_POSE_BACKUP_PITCH_DEGREES (30)
  if sideways/tilt are inside the normal limits; down > HEAD_POSE_MAX_PITCH_DEGREES (25) makes it a backup face.
  Its pose score for the down axis is 0, so its quality is lower than the same face looking level.
- a backup face is used only while the person has no normal face: a normal face always replaces a waiting backup
  (whatever the quality), a backup never replaces a normal one, no backup is sent once a normal face was sent, and a
  normal face is sent straight after a backup (no improvement / cooldown wait).
- backup faces are not used to reconnect tracks (face memory), only as the person's face sample.
- HEAD_POSE_BACKUP_PITCH_DEGREES <= HEAD_POSE_MAX_PITCH_DEGREES (e.g. 0) turns the backup off.
The contract is unchanged (same person_feature_sample event; quality carries the lower score).
Usage: face_backup_patch.py <integrate dir>
"""
import sys
from pathlib import Path

from patchlib import patch

OLD_LIMIT = "fabs(pitch) > max_pitch || fabs(yaw) > max_yaw || fabs(roll) > max_roll"
CGATES = [
    ("static double max_pitch = 25, max_yaw = 35, max_roll = 25, pose_context = 0.20;\n",
     "static double max_pitch = 25, max_yaw = 35, max_roll = 25, pose_context = 0.20;\n"
     "static double backup_pitch = 30;  /* face_backup_patch.py: down 25-30 kept as a backup face */\n"),
    ("    if ((e = getenv(\"HEAD_POSE_MAX_PITCH_DEGREES\"))) max_pitch = atof(e);\n",
     "    if ((e = getenv(\"HEAD_POSE_MAX_PITCH_DEGREES\"))) max_pitch = atof(e);\n"
     "    if ((e = getenv(\"HEAD_POSE_BACKUP_PITCH_DEGREES\"))) backup_pitch = atof(e);  /* face_backup_patch.py */\n"),
    (OLD_LIMIT,  # down is negative pitch (WHENet); up stays at max_pitch
     "pitch > max_pitch || pitch < -fmax(max_pitch, backup_pitch) || fabs(yaw) > max_yaw || fabs(roll) > max_roll", 2),
]
BRIDGE = [
    ("        self.max_roll = float(os.getenv(\"HEAD_POSE_MAX_ROLL_DEGREES\", \"25\"))\n",
     "        self.max_roll = float(os.getenv(\"HEAD_POSE_MAX_ROLL_DEGREES\", \"25\"))\n"
     "        self.backup_pitch = float(os.getenv(\"HEAD_POSE_BACKUP_PITCH_DEGREES\", \"30\"))  # face_backup_patch.py\n"),
    ("            if (abs(pitch) > self.max_pitch or abs(yaw) > self.max_yaw\n"
     "                    or abs(roll) > self.max_roll):\n",
     "            # face_backup_patch.py: down (negative pitch) up to backup_pitch is kept; v8_events treats it as a backup\n"
     "            if (pitch > self.max_pitch or pitch < -max(self.max_pitch, self.backup_pitch)\n"
     "                    or abs(yaw) > self.max_yaw or abs(roll) > self.max_roll):\n"),
]
EVENTS = [
    ("\nclass V8EventPipeline:\n",
     "\n_FACE_NORMAL_MAX_PITCH = float(os.getenv(\"HEAD_POSE_MAX_PITCH_DEGREES\", \"25\"))  # face_backup_patch.py\n"
     "\n\n"
     "def _face_is_backup(face):\n"
     "    \"\"\"face_backup_patch.py: a face looking down more than the normal limit (kept by the engine as a backup).\"\"\"\n"
     "    pitch = getattr(face, \"pitch_degrees\", None)\n"
     "    return pitch is not None and float(pitch) < -_FACE_NORMAL_MAX_PITCH\n"
     "\n\n"
     "class V8EventPipeline:\n"),
    # the face candidate's 6th value (sequence, unused for faces) carries the backup flag
    ("face.bbox, PROFILE if PROFILE in profiles else LEGACY_PROFILE, None))",
     "face.bbox, PROFILE if PROFILE in profiles else LEGACY_PROFILE, _face_is_backup(face)))"),
    ("            if not self._feature_due(state, kind, quality, now):\n"
     "                continue\n"
     "            if kind == \"face\":\n"
     "                self._offer_face_candidate(packet, state, binding, vector, quality, box, now, frame_id)\n"
     "                continue\n",
     "            if kind == \"face\":  # face_backup_patch.py: 6th value of a face candidate = backup (down 25-30)\n"
     "                if self._face_due(state, quality, now, bool(sequence)):\n"
     "                    self._offer_face_candidate(packet, state, binding, vector, quality, box, now, frame_id,\n"
     "                                               backup=bool(sequence))\n"
     "                continue\n"
     "            if not self._feature_due(state, kind, quality, now):\n"
     "                continue\n"),
    ("    def _offer_face_candidate(self, packet, state, binding, vector, quality, box, now, frame_id):\n"
     "        existing = self.face_candidates.get(state[\"id\"])\n"
     "        if existing is not None and quality <= existing[\"quality\"]:\n"
     "            return\n",
     "    def _face_due(self, state, quality, now, backup=False):\n"
     "        \"\"\"face_backup_patch.py: a backup face only while the person has no normal face sent; the first normal\n"
     "        face after a backup goes out at once; otherwise the usual improvement and cooldown rules.\"\"\"\n"
     "        if \"face\" not in state[\"last_feature\"]:\n"
     "            return True\n"
     "        backup_sent = bool(state.get(\"face_backup_sent\"))\n"
     "        if backup:\n"
     "            return backup_sent and self._feature_due(state, \"face\", quality, now)\n"
     "        return backup_sent or self._feature_due(state, \"face\", quality, now)\n"
     "\n"
     "    def _offer_face_candidate(self, packet, state, binding, vector, quality, box, now, frame_id, backup=False):\n"
     "        existing = self.face_candidates.get(state[\"id\"])\n"
     "        if existing is not None:  # face_backup_patch.py: normal beats backup, then higher quality wins\n"
     "            waiting_backup = bool(existing.get(\"backup\"))\n"
     "            if backup and not waiting_backup:\n"
     "                return\n"
     "            if backup == waiting_backup and quality <= existing[\"quality\"]:\n"
     "                return\n"),
    ("\"frame_id\": frame_id, \"captured_at\": now, \"deadline\": deadline,",
     "\"frame_id\": frame_id, \"captured_at\": now, \"deadline\": deadline, \"backup\": bool(backup),"),
    ("                state[\"last_feature\"][\"face\"] = (candidate[\"quality\"], candidate[\"captured_at\"])\n",
     "                state[\"last_feature\"][\"face\"] = (candidate[\"quality\"], candidate[\"captured_at\"])\n"
     "                state[\"face_backup_sent\"] = bool(candidate.get(\"backup\"))  # face_backup_patch.py\n"
     "            if candidate.get(\"backup\") and self.telemetry is not None:\n"
     "                self.telemetry.count(\"face_backup_sent\")\n"),
    ("        if face is None or getattr(face, \"embedding\", None) is None:\n"
     "            return None\n",
     "        if face is None or getattr(face, \"embedding\", None) is None:\n"
     "            return None\n"
     "        if _face_is_backup(face):  # face_backup_patch.py: backup faces do not reconnect tracks\n"
     "            return None\n"),
    ("                        and float(_f.quality) >= float(self.policy.section(\"identity\")[\"face_min_quality\"])):\n",
     "                        and float(_f.quality) >= float(self.policy.section(\"identity\")[\"face_min_quality\"])\n"
     "                        and not _face_is_backup(_f)):  # face_backup_patch.py: no backup faces in face memory\n"),
]

if __name__ == "__main__":
    root = Path(sys.argv[1])
    patch(root / "gatesc" / "cgates.c", CGATES)
    patch(root / "v8code" / "pipeline" / "dlstreamer_bridge.py", BRIDGE)
    patch(root / "v8code" / "pipeline" / "v8_events.py", EVENTS)
