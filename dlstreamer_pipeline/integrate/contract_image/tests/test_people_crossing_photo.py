"""People passages on the same build-patched runtime as production."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_anpr_confidence import events


def camera():
    bindings = [
        dict(app='person_identity', use_case_id='face', scope='geometry', geometry_ids=['inside'],
             object_types=['person'], embedding_profile_ids=['adaface-ir101-v18.1']),
        dict(app='people_entry_exit_counts', use_case_id='gate', scope='geometry',
             geometry_ids=['line'], object_types=['person'], embedding_profile_ids=[]),
    ]
    config = dict(deployment_id='site', config_revision=1, bindings=bindings,
                  geometry=dict(zones=[dict(id='inside', poly=[[0,.65],[1,.65],[1,1],[0,1]])],
                                counting_lines=[dict(id='line', a=[0,.5], b=[1,.5],
                                             direction_mapping={'left_to_right':'in','right_to_left':'out'})]))
    store = Mock()
    store.persist.return_value = True
    store.metrics_summary.return_value = {'outbox_bytes':0}
    return events.V8EventPipeline('cam', {'analytics':{'v8_events':{'v8':config}}}, handoff_client=store)


@pytest.mark.parametrize('zone_face,crossing_face,reject_zone,probe_finds_face', [
    (False, False, False, False), (False, True, False, False), (True, True, False, False),
    (True, True, True, False), (False, False, False, True)])
@pytest.mark.parametrize('min_width', [None, 50, 51])
def test_exit_count_and_frame_survive_missing_face_and_zone_has_priority(zone_face,crossing_face,reject_zone,probe_finds_face,min_width):
    cv = camera()
    if min_width is not None:
        cv.bindings[0]['face_min_width_px'] = min_width
    cv.face_selection_window = 15
    pixels = np.full((240,320,3), 100, dtype=np.uint8)
    def face(y):
        return SimpleNamespace(track_id=1, bbox=(64,y-59,114,y-9), quality=.94,
                               pose_quality=1., embedding=np.ones(512, np.float32)/np.sqrt(512))
    def probe(crop,bounds,*_):
        in_zone=bounds[3]>=160
        return face(bounds[3]) if (probe_finds_face if in_zone else crossing_face) else None
    cv._crossing_face = Mock(side_effect=probe)
    cv._face_gate = SimpleNamespace(keep=lambda c: c['crossing'] or not reject_zone)
    for i,fraction in enumerate([.78]*8+[.70,.59,.47,.39]):
        y=int(240*fraction)
        person=SimpleNamespace(model_name='vehicle',class_name='pedestrian',bbox=(40,y-90,145,y),
                               confidence=.94,metadata={'track_id':1})
        packet=SimpleNamespace(index=i,frame=pixels,frame_observed_at=1000+i*.5,frame_received_at=1000+i*.5,
                               detections=[person],analytics_state={})
        cv.process(packet, [face(y)] if i==7 and zone_face else [])
    cv._flush_face_candidates(2000)
    saved=[c.args for c in cv.store.persist.call_args_list]
    crossings=[args for args in saved if args[0]['event_type']=='line_cross']
    assert len(crossings)==1 and crossings[0][0]['direction']=='out'
    assert crossings[0][1][0][0]['evidence_type']=='frame'
    if min_width is not None:
        assert all(call.args[3] == min_width for call in cv._crossing_face.call_args_list)
    assert cv._crossing_face.call_count == 2  # One probe on entering the face polygon and one at the line.
    photos=[args for args in saved if args[0]['event_type']=='object_present'
            and args[0].get('reason')=='material_change']
    assert len(photos)==1
    zone_event,zone_media,zone_vectors=photos[0]
    assert zone_event['presence_id']==crossings[0][0]['presence_id']
    assert zone_media[0][0]['evidence_type']=='subject_crop' and zone_media[0][1] and not zone_vectors
    features=[args for args in saved if args[0]['event_type']=='person_feature_sample']
    assert len(features)==int((zone_face or crossing_face or probe_finds_face) and min_width != 51)
    if features:
        event,media,vectors=features[0]
        assert event['presence_id']==crossings[0][0]['presence_id']
        assert (event['source_frame_id']==crossings[0][0]['source_frame_id'])==(not (zone_face or probe_finds_face) or reject_zone)
        assert media[0][0]['evidence_type']=='face_crop' and len(vectors)==1

        if (zone_face or probe_finds_face) and not reject_zone:
            assert [m[0]['evidence_type'] for m in media]==['face_crop','subject_crop']
            assert all(m[0]['source_frame_id']==event['source_frame_id'] for m in media)
        else:
            assert len(media)==1


def test_person_crossing_survives_lost_zone_pixels_and_retries_photo():
    cv = camera()
    original = cv._evidence
    photo_attempts = []

    def evidence(event, *args, **kwargs):
        if event.get("reason") == "material_change":
            photo_attempts.append(event["source_frame_id"])
            if len(photo_attempts) == 1:
                return {"evidence_id": "missing", "_pixels_gone": True}, None
        return original(event, *args, **kwargs)

    cv._evidence = evidence
    for i, fraction in enumerate([.78]*10 + [.70, .59, .47, .39]):
        y = int(240 * fraction)
        person = SimpleNamespace(model_name="vehicle", class_name="pedestrian", bbox=(40,y-90,145,y),
                                 confidence=.94, metadata={"track_id":1})
        cv.process(SimpleNamespace(index=i, frame=np.full((240,320,3),100,np.uint8),
                                   frame_observed_at=1000+i*.5, frame_received_at=1000+i*.5,
                                   detections=[person], analytics_state={}))
    assert len(photo_attempts) == 2
    saved = [call.args for call in cv.store.persist.call_args_list]
    zone, = [args for args in saved if args[0].get("reason") == "material_change"]
    crossing, = [args for args in saved if args[0]["event_type"] == "line_cross"]
    assert zone[0]["source_frame_id"] == photo_attempts[1] and zone[1][0][1]
    assert crossing[0]["direction"] == "out" and crossing[0]["presence_id"] == zone[0]["presence_id"]
