"""Persist saved-photo recognition requests and return results on the camera handoff thread."""
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

from saved_plate_reader import SavedPlateReader
from pipeline.passage_events import bbox_normalized, plate_format_ok

log = logging.getLogger(__name__)


class SavedPlateJobs:
    def __init__(self, here, camera):
        directory = Path(os.getenv("SENTINEL_PLATE_JOB_DIR","/tmp/sentinel/saved-photo-jobs"))
        directory.mkdir(mode=0o700,parents=True,exist_ok=True)
        self.path = directory / (hashlib.sha256(camera.encode()).hexdigest() + ".sqlite")
        self.db = self.connect()
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS passage(id TEXT PRIMARY KEY, ended INTEGER DEFAULT 0,
                                               accepted INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS photo(
                passage TEXT REFERENCES passage(id) ON DELETE CASCADE,
                kind TEXT, state TEXT DEFAULT 'waiting', context TEXT, crop BLOB, frame BLOB,
                result TEXT, attempts INTEGER DEFAULT 0, after REAL DEFAULT 0,
                PRIMARY KEY(passage,kind));
            UPDATE passage SET ended=1;
        """)
        self.reader = SavedPlateReader(here)
        self.wake = threading.Event()
        self.stop = threading.Event()
        self.thread = None
        self.next_poll = 0
        if self.db.execute("SELECT 1 FROM passage LIMIT 1").fetchone():
            self.start()

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self.run, name="saved-photo-anpr", daemon=True)
            self.thread.start()
        self.wake.set()

    def save(self, passage, kind, context, crop, frame):
        if not crop or not frame:
            return False
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO passage(id) VALUES(?)", (passage,))
            self.db.execute("""
                INSERT OR IGNORE INTO photo(passage,kind,context,crop,frame)
                SELECT id,?,?,?,? FROM passage WHERE id=? AND accepted=0
            """, (kind,json.dumps(context),crop,frame,passage))
        self.start()
        return True

    def end(self, passage):
        with self.db:
            self.db.execute("UPDATE passage SET ended=1 WHERE id=?", (passage,))
        self.wake.set()

    def recognize_one(self, db):
        row = db.execute("""
            SELECT p.passage,p.kind,p.context,p.crop,p.attempts
            FROM photo p JOIN passage g ON g.id=p.passage
            WHERE p.state='waiting' AND p.after<=? AND g.accepted=0 AND
              (p.kind='zone' OR EXISTS(SELECT 1 FROM photo z WHERE z.passage=g.id AND z.kind='zone'
                                       AND z.state='unreadable')
               OR (g.ended AND NOT EXISTS(SELECT 1 FROM photo z WHERE z.passage=g.id AND z.kind='zone')))
            ORDER BY p.rowid LIMIT 1
        """, (time.time(),)).fetchone()
        if row is None:
            return False
        passage,kind,raw,crop,attempts = row
        meta = json.loads(raw)
        try:
            result = self.reader.read(dict(meta,crop=crop))
            if result:
                box,text,confidence = result
                if plate_format_ok(text) and confidence >= meta["ocr_minimum"]:
                    event = meta["event"]
                    event.update(plate_text=text,confidence=float(confidence),partial=False,
                                 plate_bbox_normalized=bbox_normalized(box,*meta["size"]))
                    with db:
                        db.execute("UPDATE photo SET state='ready',result=?,crop=NULL WHERE passage=? AND kind=?",
                                   (json.dumps(event),passage,kind))
                    log.info("Saved-photo ANPR accepted %s frame %s",kind,event["source_frame_id"])
                    return True
        except Exception:
            log.exception("Saved-photo ANPR model error for %s frame %s",kind,meta["event"]["source_frame_id"])
            if attempts < 2:
                with db:
                    db.execute("UPDATE photo SET attempts=attempts+1, after=? WHERE passage=? AND kind=?",
                               (time.time()+5*(attempts+1),passage,kind))
                return True
        with db:
            db.execute("UPDATE photo SET state='unreadable',crop=NULL,frame=NULL WHERE passage=? AND kind=?",
                       (passage,kind))
        log.info("Saved-photo ANPR unreadable %s frame %s",kind,meta["event"]["source_frame_id"])
        return True

    def run(self):
        with closing(self.connect()) as db:
            while not self.stop.is_set():
                try:
                    if self.recognize_one(db):
                        continue
                except Exception:
                    log.exception("Saved-photo ANPR queue iteration failed")
                self.wake.wait(1)
                self.wake.clear()

    def deliver(self, persist, now):
        if self.thread is None or now < self.next_poll:
            return
        self.next_poll = now + 1
        row = self.db.execute("SELECT passage,kind,context,result,frame FROM photo WHERE state='ready' ORDER BY rowid LIMIT 1").fetchone()
        if row:
            passage,kind,raw,result,frame = row
            context = json.loads(raw)
            if persist(json.loads(result), [(context["media"],frame)]):
                with self.db:
                    self.db.execute("UPDATE passage SET accepted=1 WHERE id=?", (passage,))
                    self.db.execute("DELETE FROM photo WHERE passage=?", (passage,))
        with self.db:
            self.db.execute("""DELETE FROM passage WHERE ended=1 AND NOT EXISTS
                            (SELECT 1 FROM photo WHERE passage=passage.id AND state!='unreadable')""")

    def close(self):
        with self.db:
            self.db.execute("UPDATE passage SET ended=1")
        self.stop.set()
        self.wake.set()
        if self.thread:
            self.thread.join(3)
        self.db.close()

