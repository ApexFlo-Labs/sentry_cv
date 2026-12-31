"""Simulate real tracked frames on the build-patched V9 camera worker."""
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from test_anpr_confidence import events


def setup_camera():
    bindings = [
        dict(app='anpr', use_case_id='anpr', scope='geometry', geometry_ids=['inside'], object_types=['vehicle']),
        dict(app='vehicle_entry_exit_counts', use_case_id='gate', scope='geometry', geometry_ids=['line'], object_types=['vehicle']),
    ]
    geometry = dict(zones=[dict(id='inside', poly=[[0,.62],[1,.62],[1,1],[0,1]])],
                    counting_lines=[dict(id='line', a=[0,.5], b=[1,.5],
                                         direction_mapping={'left_to_right':'in','right_to_left':'out'})])
    config = dict(deployment_id='site', config_revision=1, bindings=bindings, geometry=geometry)
    store = Mock()
    sent = []
    def collect(event, evidence, embeddings):
        sent.append((event,evidence))
        return True
    store.persist.side_effect = collect
    store.metrics_summary.return_value={'outbox_bytes':0}
    camera=events.V8EventPipeline('gate-cam', {'analytics':{'v8_events':{'v8':config}}}, handoff_client=store)
    camera.last_health = 1000
    return camera, sent


def frame(camera, i, fraction=None, *, plate=False, textured=False, track=1, text='', start=1000, checks=None):
    pixels = np.full((240,320,3), 100, dtype=np.uint8)
    detections=[]
    if fraction is not None:
        y=int(fraction*240)
        detections.append(SimpleNamespace(model_name='vehicle', class_name='car', bbox=(50,y-20,210,y+20),
                           metadata={'track_id':track}, confidence=.95))
        if textured:
            pixels[y-20:y+20,50:210:2,:]=250
        if plate:
            detections.append(SimpleNamespace(model_name='license_plate',class_name='plate',bbox=(90,y,150,y+12),
                              parent_id=track,confidence=.99,metadata={'ocr_text':text,'ocr_confidence':.99}))
    packet=SimpleNamespace(index=i, frame=pixels, frame_observed_at=start+i*.5, frame_received_at=start+i*.5,
                           detections=detections,analytics_state={"plate_checks":checks or {}})
    camera.process(packet)


@pytest.mark.parametrize('direction,trajectory', [
    ('in',[.27]*7+[.39,.46,.55,.63,.70]),
    ('out',[.73]*7+[.64,.52,.43,.35,.29]),
])
def test_crossing_and_polygon_in_either_order(direction,trajectory):
    camera, sent=setup_camera()
    for i,y in enumerate(trajectory):
        frame(camera,i,y)
    crossings=[e for e,_ in sent if e['event_type']=='line_cross']
    photos=[(e,m) for e,m in sent if e.get('reason')=='material_change']
    assert [e['direction'] for e in crossings]==[direction]
    assert len(photos)==1
    event,media=photos[0]
    assert (event['observed_at']>crossings[0]['observed_at'])==(direction=='in')
    assert event['presence_id']==crossings[0]['presence_id']
    assert media[0][0]['evidence_type']=='subject_crop' and event['evidence_ids']==[media[0][0]['evidence_id']]
    assert cv2.imdecode(np.frombuffer(media[0][1],np.uint8),cv2.IMREAD_COLOR).shape==(40,160,3)
    assert not any(e['event_type']=='plate_read' for e,_ in sent)


def test_parked_vehicle_retains_first_and_improved_crop_without_gate_event():
    camera,sent=setup_camera()
    for i in range(35):
        frame(camera,i,.75,plate=i>=10,textured=i>=10)
    photos=[e for e,_ in sent if e.get('reason')=='material_change']
    assert len(photos)==2 and photos[0]['observed_at']<photos[1]['observed_at']
    assert not any(e['event_type'] in ('line_cross','plate_read') for e,_ in sent)


def test_track_loss_does_not_bridge_a_crossing_or_reuse_a_parked_photo():
    camera,sent=setup_camera()
    for i in range(10):
        frame(camera,i,.74)
    for i in range(10,40):
        frame(camera,i)
    for i in range(40,58):
        frame(camera,i,.26)
    assert not any(e['event_type']=='line_cross' for e,_ in sent)
    for i,y in enumerate([.40,.47,.58,.72],58):
        frame(camera,i,y)
    photos=[e for e,_ in sent if e.get('reason')=='material_change']
    cross=[e for e,_ in sent if e['event_type']=='line_cross']
    assert len(cross)==1 and len(photos)==2
    assert cross[0]['presence_id']==photos[1]['presence_id']!=photos[0]['presence_id']


def test_gate_confidence_does_not_change_anpr_zone_eligibility():
    camera, sent = setup_camera()
    camera.bindings[1]['minimum_confidence'] = .96
    for i,y in enumerate([.27]*7+[.39,.46,.55,.63,.70]):
        frame(camera,i,y)
    assert not any(e['event_type']=='line_cross' for e,_ in sent)
    assert any(e.get('reason')=='material_change' for e,_ in sent)


def test_new_crossing_frame_includes_the_same_tracks_vehicle_box():
    camera, sent = setup_camera()
    for i,y in enumerate([.27]*7+[.39,.46,.55,.63,.70]):
        frame(camera,i,y)
    event,media=next((e,m) for e,m in sent if e['event_type']=='line_cross')
    assert [m[0]['evidence_type'] for m in media]==['frame','subject_crop']
    assert all(m[0]['source_frame_id']==event['source_frame_id'] for m in media)
    assert media[1][0]['source_bbox_normalized']['x1']==pytest.approx(50/320)


@pytest.mark.parametrize("failure", ["encode", "missing_pixels"])
def test_optional_polygon_photo_failure_preserves_gate_event(failure):
    camera, sent = setup_camera()
    evidence = camera._evidence

    def fail_polygon(event, *args, **kwargs):
        if event.get("reason") == "material_change":
            if failure == "encode":
                raise cv2.error("JPEG encoder unavailable")
            return {"evidence_id": "missing", "_pixels_gone": True}, None
        return evidence(event, *args, **kwargs)

    camera._evidence = fail_polygon
    for i, y in enumerate([.73]*7 + [.64, .52, .43, .35, .29]):
        frame(camera, i, y)
    assert [e["direction"] for e, _ in sent if e["event_type"] == "line_cross"] == ["out"]
    assert not any(e.get("reason") == "material_change" for e, _ in sent)
