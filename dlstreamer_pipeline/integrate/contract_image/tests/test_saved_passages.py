"""Warehouse V9 source assembly, saved evidence selection and delivery."""
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from test_anpr_confidence import _R, events  # generates the image source with the production build steps
from test_gate_vehicle_photo import frame
from test_people_crossing_photo import camera as pedestrian_camera

from pipeline.passage_events import V8EventPipeline
from saved_plate_jobs import SavedPlateJobs
from saved_plate_reader import SavedPlateReader
from zone_face320 import ZoneFace320, TEMPLATE


def test_startup_and_restarts_use_warehouse_modules():
    engine = (_R / 'integrate9_passages.py').read_text()
    assert 'PLATE_INLINE = False' in engine
    assert 'from source_teardown import SourceTeardown' in engine
    assert '"event_worker_shm"' not in engine and '("passage_worker", "run"' in engine
    worker = (_R / 'passage_worker.py').read_text()
    assert 'from pipeline.passage_events import V8EventPipeline' in worker
    assert 'pipeline import v8_events as' not in worker
    assert 'face_pipeline.process(' not in worker


@pytest.mark.parametrize('zone_reads,gate_allowed,expected', [
    (True, True, 'zone'), (False, True, 'gate'), (False, False, None),
])
@pytest.mark.parametrize('direction', ['in', 'out'])
def test_zone_priority_and_line_fallback(tmp_path, monkeypatch, zone_reads, gate_allowed, expected, direction):
    from test_gate_vehicle_photo import setup_camera

    monkeypatch.setattr(events, 'V8EventPipeline', V8EventPipeline)
    monkeypatch.setenv('SENTINEL_PLATE_JOB_DIR', str(tmp_path))
    cam, sent = setup_camera()
    jobs = SavedPlateJobs(_R, cam.camera_id)
    monkeypatch.setattr(jobs, 'start', lambda: None)  # step the worker deterministically
    cam.photo_jobs, cam.gate_photo_fallback = jobs, gate_allowed
    trajectory = [.26]*7+[.41,.52,.64,.73] if direction=='in' else [.75]*7+[.64,.48,.35,.26]
    for i,y in enumerate(trajectory + [trajectory[-1]]*6):
        frame(cam,i,y,textured=True)
    crossing, = [e for e,_ in sent if e['event_type']=='line_cross']
    assert crossing['direction']==direction
    zone, = [e for e,_ in sent if e.get('reason')=='material_change']
    photos = {kind: json.loads(context) for kind,context in jobs.db.execute('SELECT kind,context FROM photo')}
    assert set(photos)==({'zone','gate'} if gate_allowed else {'zone'})
    assert photos['zone']['event']['source_frame_id']==zone['source_frame_id']
    if gate_allowed:
        assert photos['gate']['event']['source_frame_id']==crossing['source_frame_id']
    calls=[]
    def recognize(photo):
        origin = 'zone' if photo['event']['zone_id'] else 'gate'
        calls.append(origin)
        return ((55,65,99,75),'TS09AB1234',.96) if origin=='gate' or zone_reads else None
    jobs.reader.read = recognize
    while jobs.recognize_one(jobs.db):
        pass
    assert calls == (['zone','gate'] if expected=='gate' else ['zone'])
    jobs.close()
    # A camera restart after recognition must preserve the frame and the original event ID.
    jobs = SavedPlateJobs(_R,cam.camera_id)
    try:
        delivered=[]
        jobs.deliver(lambda ev,media: delivered.append((ev,media)) or False, 100)
        jobs.deliver(lambda ev,media: delivered.append((ev,media)) or True, 102)
        jobs.deliver(lambda ev,media: delivered.append((ev,media)) or True, 104)
        assert len(delivered)==(2 if expected else 0)
        if expected:
            ev,media = delivered[0]
            assert ev==delivered[1][0] and ev['source_frame_id']==photos[expected]['event']['source_frame_id']
            assert ev['presence_id']==crossing['presence_id'] and ev['plate_text']=='TS09AB1234'
            assert media[0][0]['evidence_id'] in ev['evidence_ids']
            assert cv2.imdecode(np.frombuffer(media[0][1],np.uint8),1).shape==(240,320,3)
    finally:
        jobs.close()


def test_second_plate_search_after_detector_miss_uses_original_ocr_pixels():
    reader = SavedPlateReader(_R)
    reader.models = Mock()
    reader.models.detect_plate.side_effect = [[],[dict(bbox=(4,5,44,16),confidence=.8)]]
    reader.models.read_plate.return_value = ('TS09AB1234',.96)
    crop = np.random.default_rng(1).integers(0,255,(40,95,3),np.uint8)
    jpg = cv2.imencode('.jpg',crop)[1]
    result = reader.read(dict(crop=jpg.tobytes(), bounds=(10,10,105,50),others=[],detector_minimum=.50))
    assert result[0]==(14,15,54,26) and reader.models.detect_plate.call_count==2
    assert reader.models.plate_confidence==.50
    assert np.array_equal(reader.models.read_plate.call_args.args[0],cv2.imdecode(jpg,1)[5:16,4:44])


@pytest.mark.parametrize('direction,zone_ok,line_ok,accepted,attempts', [
    ('in',True,False,'zone',1), ('in',False,True,'line',2),
    ('in',False,False,None,2), ('out',True,True,None,0),
])
def test_person_evidence(tmp_path, monkeypatch, direction, zone_ok, line_ok, accepted, attempts):
    monkeypatch.setattr(events,'V8EventPipeline',V8EventPipeline)
    monkeypatch.setenv('SENTINEL_ENTRY_FACES_ONLY','1')
    monkeypatch.setenv('SENTINEL_FACE_REVIEW_DIR',str(tmp_path))
    cam = pedestrian_camera()
    vector=np.ones(512,np.float32)/np.sqrt(512)
    def assess(image,bounds,others,width,confidence):
        good = zone_ok if detector.assess.call_count==1 else line_ok
        sample = SimpleNamespace(bbox=(58,bounds[1]+4,92,bounds[1]+38),quality=.9,embedding=vector)
        return (sample,'Qualified.') if good else (None,'Head turned more than 60 degrees.')
    detector=SimpleNamespace(uses_review_thresholds=True,assess=Mock(side_effect=assess))
    cam._crossing_face=detector
    trajectory = [.35]*8+[.48,.57,.68,.75] if direction=='in' else [.78]*8+[.70,.58,.46,.35]
    for i,y in enumerate(trajectory):
        foot=int(240*y)
        person=SimpleNamespace(model_name='vehicle',class_name='pedestrian',bbox=(40,foot-72,145,foot),
                               confidence=.94,metadata={'track_id':1})
        cam.process(SimpleNamespace(index=i,frame=np.full((240,320,3),100,np.uint8),
                    frame_observed_at=1000+i*.5, frame_received_at=1000+i*.5, detections=[person],analytics_state={}))
    calls=[c.args for c in cam.store.persist.call_args_list]
    cross,=[c for c in calls if c[0]['event_type']=='line_cross']
    zone,=[c for c in calls if c[0].get('reason')=='material_change']
    assert cross[0]['direction']==direction
    assert cv2.imdecode(np.frombuffer(zone[1][0][1],np.uint8),1).shape==(72,105,3)
    with sqlite3.connect(tmp_path/'reviews.sqlite') as db:
        zid,fid,summary=db.execute('SELECT zone_id,face_id,summary FROM reviews WHERE crossing=?',
                                   (cross[0]['observation_id'],)).fetchone()
    assert zid==zone[1][0][0]['evidence_id'] and detector.assess.call_count==attempts
    faces=[c for c in calls if c[0]['event_type']=='person_feature_sample']
    assert bool(fid)==bool(accepted) and len(faces)==int(bool(accepted))
    if accepted:
        event,media,emb=faces[0]
        assert event['source_frame_id']==(zone if accepted=='zone' else cross)[0]['source_frame_id']
        assert event['presence_id']==cross[0]['presence_id'] and fid==media[0][0]['evidence_id'] and len(emb)==1
    else:
        assert ('Neither' if direction=='in' else 'Exit') in summary


@pytest.mark.parametrize('yaw,accepted',[(60,True),(-60,True),(61,False),(float('nan'),False)])
def test_dual_320_pose_gate(yaw,accepted):
    pose=SimpleNamespace(estimate=lambda img:(0,yaw,0))
    detector=ZoneFace320('unused',lambda img:np.full(512,1/np.sqrt(512),np.float32),pose)
    detector._detect=Mock(return_value=[(.9,np.array([20,10,60,50]),TEMPLATE.copy())])
    face,reason=detector.assess(np.zeros((180,100,3),np.uint8),(0,0,100,180),[],24,.4)
    assert (face is not None)==accepted and reason
    assert [c.args[0].shape[:2] for c in detector._detect.call_args_list]==[(180,100),(90,100)]
