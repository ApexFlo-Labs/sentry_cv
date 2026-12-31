"""Passage review for the entry-only dual-320 face pipeline."""
import logging
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
_last_cleanup = 0


def record(visit, summary):
    crossing = visit.get("crossing")
    if not crossing:
        return
    root = Path(os.environ.get("SENTINEL_FACE_REVIEW_DIR", "/run/face-passages"))
    path = root / "reviews.sqlite"
    global _last_cleanup
    try:
        root.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=.5)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS reviews (
                crossing TEXT PRIMARY KEY, zone_id TEXT, face_id TEXT, summary TEXT,
                zone_result TEXT, line_result TEXT, updated INTEGER NOT NULL)""")
            os.chmod(path, 0o640)
            db.execute("INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?,?,?)", (
                crossing, visit.get("zone_id"), visit.get("face_id"), summary,
                visit.get("zone_result"), visit.get("line_result"), int(time.time())))
            if time.time() - _last_cleanup > 86400:
                db.execute("DELETE FROM reviews WHERE updated < ?", (int(time.time())-90*86400,))
                _last_cleanup = time.time()
    except (sqlite3.Error, OSError):
        log.exception("Unable to store review for crossing %s", crossing)


def crossed(state, event, line_snap):
    visit = state.setdefault("photo_review", {})
    if visit.get("crossing") or visit.get("track") != state["track_id"]:
        visit.clear()
    visit.update(track=state["track_id"], crossing=event["observation_id"],
                 direction=event["direction"], line=line_snap)
    record(visit, "Entry recorded. No face-zone photo yet." if event["direction"]=="in"
           else "Exit recorded. Face identification is enabled for entries only.")


def observe(worker, packet, item, state, binding, now, frame_id, detections, bbox_normalized, utc):
    visit = state.setdefault("photo_review", {})
    if visit.get("track") != state["track_id"]:
        visit.clear()
        visit["track"] = state["track_id"]
    if visit.get("done") or now < visit.get("retry_at",0):
        return
    if binding and not visit.get("zone_id"):
        snap = worker._face_snap(packet, item, state, binding, now, frame_id, detections)
        if not snap:
            return
        # Persist the native full person bounding box. Only the foot point is tested against the polygon.
        image, bounds = worker._crop(packet.frame, item.bbox)
        h, w = packet.frame.shape[:2]
        event = worker._event("object_present",now,frame_id,binding["use_case_id"],
                              presence_id=state["id"],track_id=state["track_id"],object_type="person",
                              vehicle_type=None,reason="material_change",bbox_normalized=bbox_normalized(bounds,w,h),
                              confidence=float(np.clip(item.confidence,0,1)),first_seen_at=utc(state["first_seen"]),
                              zone_episodes=worker._episodes(state))
        media = worker._evidence(event,frame_id,image,"subject_crop",bounds,packet.frame.shape,now)
        event["evidence_ids"] = [media[0]["evidence_id"]]
        if not media[1] or not worker._persist(event,[media]):
            return
        visit.update(zone_id=media[0]["evidence_id"],zone=snap,binding=binding)
    if not (visit.get("zone_id") and visit.get("crossing")):
        return
    if visit["direction"] != "in":
        record(visit, "Exit recorded. Face identification is enabled for entries only.")
    else:
        for source in ("zone","line"):
            snap = visit.get(source)
            if not snap:
                visit[source+"_result"] = "Person photo unavailable."
                continue
            try:
                face, reason = worker._read_face_snap(state,visit["binding"],snap,visit["crossing"])
            except Exception as exc:
                log.exception("Face attempt failed for crossing %s",visit["crossing"])
                face, reason = None, "Face processing failed ("+type(exc).__name__+")."
            visit[source+"_result"] = reason
            if face:
                visit["face_id"] = face
                if source=="zone":
                    visit["line_result"] = "Skipped because the zone face qualified."
                record(visit, "Qualified face from the "+("face-zone" if source=="zone" else "line-crossing")+" photo.")
                break
            if reason == "Face delivery pending.":
                # A transport failure is not a rejection of this face.
                visit["retry_at"] = now + 5
                record(visit, reason)
                return
        else:
            record(visit, "Neither photo produced a qualifying face embedding.")
    visit["done"] = True
    for key in ("line","zone","binding"):
        visit.pop(key,None)
