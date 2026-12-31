"""Exercise a second detector attempt without introducing a second gate event."""
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from test_gate_vehicle_photo import frame, setup_camera
from gate_plate_retry import CapturedPlateRetry


class RetryFixture:
    def __init__(self):
        self.photos = []
        self.results = []

    def submit(self, photo):
        self.photos.append(photo)
        return True

    def completed(self):
        ready, self.results = self.results, []
        return ready


@pytest.mark.parametrize('checks,expected', [
    ([{}]*18, 0),                                      # scheduler never ran
    ([{'2': False}]*18, 0),                            # another vehicle's miss
    ([{'1': True}]+[{'1':False}]*17, 0),              # initial hit, even with blank/no OCR
    ([{}]*10+[{'1':False}]*8, 1),                     # miss after capture
    ([{'1':False}]+[{}]*17, 1),                        # miss before capture
])
def test_only_confirmed_detection_miss_retries_a_saved_photo(checks,expected):
    cam, events = setup_camera()
    cam.photo_retry = RetryFixture()
    for i,check in enumerate(checks):
        frame(cam,i,.76,checks=check,textured=True)
    assert len(cam.photo_retry.photos)==expected
    if expected:
        photo=cam.photo_retry.photos[0]
        source,media=next((e,m) for e,m in events if e.get('reason')=='material_change')
        assert photo['crop']==media[0][1] and photo['frame_id']==source['source_frame_id']


def test_no_retry_for_outside_polygon_or_failed_photo_admission():
    cam,_=setup_camera()
    cam.photo_retry=RetryFixture()
    cam.store.persist.side_effect=lambda e,m,v:e.get('reason')!='material_change'
    for i in range(24):
        frame(cam,i,.3 if i<10 else .76,checks={'1':False})
    assert cam.photo_retry.photos==[]


def test_recovered_plate_uses_source_frame_polygon_and_existing_crossing():
    cam,events=setup_camera()
    cam.photo_retry=RetryFixture()
    for i,y in enumerate([.26]*7+[.40,.53,.62,.75]+[.76]*8):
        frame(cam,i,y,checks={'1':False},textured=True)
    photo,=cam.photo_retry.photos
    x,y=photo['bounds'][:2]
    cam.photo_retry.results=[(photo,((x+15,y+8,x+95,y+24),'TS09AB1234',.99))]
    for i in range(19,30):
        frame(cam,i,.76,checks={'1':False},textured=True)
    crossing,=[e for e,_ in events if e['event_type']=='line_cross']
    (plate,media),=[(e,m) for e,m in events if e['event_type']=='plate_read']
    assert plate['plate_text']=='TS09AB1234' and not plate['partial']
    assert plate['presence_id']==crossing['presence_id'] and plate['zone_id']=='inside'
    assert media[0][0]['evidence_type']=='frame' and plate['source_frame_id']==photo['frame_id']
    assert plate['plate_bbox_normalized']['x1']==pytest.approx((x+15)/320)
    assert len(cam.photo_retry.photos)==1


@pytest.mark.parametrize('scenario', ['revision','session','different_track','native_read'])
def test_late_result_cannot_change_another_visit_or_overwrite_native_read(scenario):
    cam,events=setup_camera()
    cam.photo_retry=RetryFixture()
    for i in range(15):
        frame(cam,i,.76,checks={'1':False},textured=True)
    photo,=cam.photo_retry.photos
    if scenario=='revision': cam.config['config_revision']+=1
    elif scenario=='session': cam.session_id='other'
    elif scenario=='different_track': cam.presences[photo['presence']]['track_id']='2'
    else: cam.presences[photo['presence']]['plates']['anpr']=('TS01AA9999','first',.99,1001,False)
    cam.photo_retry.results=[(photo,((60,175,130,190),'TS09AB1234',.99))]
    cam._finish_gate_retries()
    assert not cam.presences[photo['presence']]['plate_attempts']


def test_ocr_only_receives_a_plate_detected_on_the_saved_crop(tmp_path):
    retry=CapturedPlateRetry(tmp_path)
    retry.models=Mock()
    image=np.random.default_rng(1).integers(0,255,(80,160,3),np.uint8)
    photo=dict(crop=cv2.imencode('.jpg',image)[1].tobytes(),bounds=(50,80,210,160),others=[])
    retry.models.detect_plate.return_value=[]
    assert retry._read(photo) is None
    retry.models.read_plate.assert_not_called()
    retry.models.detect_plate.return_value=[dict(bbox=(8,10,80,30),confidence=.8)]
    retry.models.read_plate.return_value=('TS09AB1234',.97)
    assert retry._read(photo)==((58,90,130,110),'TS09AB1234',.97)
    decoded=cv2.imdecode(np.frombuffer(photo['crop'],np.uint8),1)
    np.testing.assert_array_equal(retry.models.read_plate.call_args.args[0],decoded[10:30,8:80])
    photo['others']=[(0,0,160,160)]
    assert retry._read(photo) is None
    assert retry.models.read_plate.call_count==1
    retry.close()


def test_async_retry_with_openvino_model_io(tmp_path, monkeypatch):
    """Exercise real OpenVINO preprocessing, inference and decoding with synthetic weights."""
    import time
    from pathlib import Path
    import openvino as ov
    from openvino import opset13 as ops
    from test_anpr_confidence import INTEGRATE

    monkeypatch.syspath_prepend(str(INTEGRATE.parents[1]))
    from edge_app.secondary import PlateModels

    def fixture_model(name, shape, output):
        param=ops.parameter(shape,np.float32)
        zero=ops.multiply(ops.reduce_mean(param,ops.constant(np.arange(4,dtype=np.int64)),False),
                          ops.constant(np.float32(0)))
        model=ov.Model([ops.add(ops.constant(output),zero)],[param])
        path=Path(tmp_path,name+'.xml')
        ov.save_model(model,path,compress_to_fp16=False)
        return str(path)

    boxes=np.zeros((1,300,6),np.float32)
    boxes[0,0]=[28,84,140,112,.98,0]  # letterboxed 160x80 source -> x20..100, y20..40
    logits=np.zeros((1,15,37),np.float32)
    alphabet='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_'
    for i,ch in enumerate('TS09AB1234'.ljust(15,'_')):
        logits[0,i,alphabet.index(ch)]=1
    runner=CapturedPlateRetry(tmp_path)
    runner.models=PlateModels(dict(plate_model=fixture_model('plate',[1,3,224,224],boxes),
                                   ocr_model=fixture_model('ocr',[1,3,64,128],logits),cache_dir=tmp_path/'cache'))
    try:
        photo=dict(frame_id='gate:5',bounds=(50,80,210,160),others=[],
                   crop=cv2.imencode('.jpg',np.full((80,160,3),150,np.uint8))[1].tobytes())
        assert runner.submit(photo)
        deadline=time.monotonic()+5
        result=[]
        while not result and time.monotonic()<deadline:
            result=list(runner.completed())
            if not result: time.sleep(.005)
        assert result==[(photo,((70,100,150,120),'TS09AB1234',1.0))]
    finally:
        runner.close()


def test_busy_or_failed_retry_does_not_block_or_repeat(tmp_path):
    from threading import Event
    runner=CapturedPlateRetry(tmp_path)
    release=Event()
    def failed(photo):
        release.wait(2)
        raise RuntimeError('test inference unavailable')
    runner._read=failed
    try:
        for i in range(4):
            assert runner.submit({'frame_id':str(i)})
        assert not runner.submit({'frame_id':'overflow'})
        release.set()
        from concurrent.futures import wait
        wait(list(runner.jobs),timeout=2)
        assert list(runner.completed())==[] and not runner.jobs
    finally:
        release.set()
        runner.close()


def test_camera_close_discards_pending_work_without_waiting_for_inference(tmp_path):
    from threading import Event, Thread
    runner = CapturedPlateRetry(tmp_path)
    entered, release, closed = Event(), Event(), Event()
    def slow_detector(photo):
        entered.set()
        release.wait()
    runner._read = slow_detector
    assert runner.submit({'frame_id': 'inference'})
    assert entered.wait(5)
    assert runner.submit({'frame_id': 'queued'})
    active, queued = runner.jobs
    def close_camera():
        runner.close()
        closed.set()
    closer = Thread(target=close_camera)
    closer.start()
    try:
        assert closed.wait(1)
        assert queued.cancelled() and not active.done()
        assert list(runner.completed()) == []
    finally:
        release.set()
        closer.join()
        active.result(timeout=5)


def test_stalled_optional_inference_does_not_hold_camera_process_on_exit():
    import subprocess
    import sys
    from pathlib import Path
    code = """
from threading import Event
from gate_plate_retry import CapturedPlateRetry
started = Event()
def blocked(photo):
    started.set()
    Event().wait()
runner = CapturedPlateRetry('.')
runner._read = blocked
assert runner.submit({'frame_id': 'stuck'})
assert started.wait(2)
runner.close()
print('closed', flush=True)
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2],
                            capture_output=True, text=True, timeout=5, check=True)
    assert result.stdout.strip() == "closed"
