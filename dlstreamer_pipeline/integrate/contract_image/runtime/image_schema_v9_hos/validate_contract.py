"""Validate the self-contained V9-hos (hospital) target; does not qualify a runtime release."""

import base64
import copy
import hashlib
import json
import re
from uuid import UUID, uuid5

import yaml
from jsonschema import Draft202012Validator, ValidationError

from contract_tools import (
    ENROLLMENT_FACE_PROFILE, ENROLLMENT_SLOT_CAPACITY, ROOT, SCHEMAS, check,
    resolve_desired_state, validate_embedding, validate_enrollment_live,
    validate_enrollment_package, validate_recognition_package, validate_window,
)


def read(name):
    return json.loads((ROOT / name).read_text())


def rejects(fn, value):
    try:
        fn(value)
    except (ValueError, ValidationError):
        return
    raise AssertionError('invalid contract example was accepted')


def main():
    contract = yaml.safe_load((ROOT / 'sentry-v9-hos-contract.yaml').read_text())
    release = yaml.safe_load((ROOT / 'release.yaml').read_text())
    assert contract['name'] == release['contract'] == 'sentry-v9-hos'
    assert contract['schemaVersion'] == contract['wireSchemaVersion'] == '9.0'
    assert contract['delivery']['cvRuntimeHandoff']['version'] == '9.0'
    assert contract['migration']['sourceImageCompatible'] is False
    assert release['cv_image'] is None and release['cv_digest'] is None
    for key in ('schema_version', 'wire_schema_version', 'multi_box_delivery_contract', 'delivery_agent_protocol'):
        assert release[key] == '9.0'
    capabilities = {'hardware_profile': 'intel-285h', 'wire_schema_version': '9.0',
                    'multi_box_delivery': '9.0', 'delivery_agent_protocol': '9.0',
                    'face_enrollment': '1.0'}
    assert contract['imageRegistration']['contractVersion'] == '9.0'
    assert contract['imageRegistration']['capabilities'] == release['capabilities'] == capabilities
    assert all((ROOT / filename).is_file() for filename in contract['schemas'].values())
    for schema in SCHEMAS.values():
        Draft202012Validator.check_schema(schema)
        assert re.search(r'(?::9\.0(?:[:]|$)|/v9/)', schema['$id']), schema['$id']
        for version in ('7.0', '8.0', '1.0', '/v7/', '/v8/', '/v1/'):
            # Match version tokens without mistaking decimal bounds such as 1.001 for 1.0.
            pattern = re.escape(version)
            if not version.startswith('/'):
                pattern = rf'(?<![0-9.]){pattern}(?![0-9.])'
            assert not re.search(pattern, json.dumps(schema)), (schema['$id'], version)

    desired = resolve_desired_state(read('desired-state.example.json'))
    assert desired['contract'] == 'sentry-v9-hos'
    binding = next(b for b in desired['cameras'][0]['bindings'] if b['app'] == 'scene_windows')
    defaults = contract['sceneWindows']['defaults']
    assert defaults == {'window_seconds': 4, 'semantic_samples_per_window': 4, 'action_enabled': True}
    assert binding['scene_windows'] == {**defaults, 'semantic_samples_per_window': 1}  # example sets 1 explicitly
    minimal = copy.deepcopy(desired)
    del minimal['cameras'][0]['fps']
    for b in minimal['cameras'][0]['bindings']:
        if b['app'] == 'scene_windows':
            del b['scene_windows']
        if b['app'] == 'scene_search':
            del b['sample_interval_seconds']
    effective = resolve_desired_state(minimal)
    assert effective['cameras'][0]['fps'] == 8
    assert next(b for b in effective['cameras'][0]['bindings'] if b['app'] == 'scene_windows')['scene_windows'] == defaults
    assert next(b for b in effective['cameras'][0]['bindings'] if b['app'] == 'scene_search')['sample_interval_seconds'] == 2
    events = read('observation-examples.json')
    for event in events:
        check('observation.schema.json', event)
    # V9-hos: fire/smoke removed; fall_detection and staff_classification bindings; fall events; role.
    ward = next(c for c in desired['cameras'] if c['camera_id'] == 'ward-camera')
    assert {b['app'] for b in ward['bindings']} >= {'fall_detection', 'staff_classification'}
    for mutate in (lambda c: c['bindings'][0].update(app='fire_smoke', object_types=[]),
                   lambda c: c['bindings'][0].update(bed_geometry_ids=['no-such-zone']),
                   lambda c: c['bindings'][0].update(bed_geometry_ids=['bed-1', 'bed-1']),
                   lambda c: c['bindings'][1].update(bed_geometry_ids=['bed-1']),
                   lambda c: c['bindings'][0].update(object_types=['vehicle']),
                   lambda c: c['bindings'][1].update(embedding_profile_ids=['siglip2-base-v1'])):
        bad = copy.deepcopy(desired)
        mutate(next(c for c in bad['cameras'] if c['camera_id'] == 'ward-camera'))
        rejects(resolve_desired_state, bad)
    fall = next(e for e in events if e['event_type'] == 'fall_detected')
    recovered = next(e for e in events if e['event_type'] == 'fall_recovered')
    assert any(e.get('role') == 'staff' and e['event_type'] == 'zone_entry' for e in events)
    for base, change in ((fall, {'evidence_ids': []}), (fall, {'evidence_status': 'unavailable'}),
                         (fall, {'fall_type': 'slip'}), (fall, {'bed_context': 'under_bed'}),
                         (fall, {'role': 'unknown', 'role_confidence': 0.5}), (fall, {'role': 'doctor'}),
                         (recovered, {'down_seconds': -1}), (fall, {'hazard': 'smoke'}),
                         (fall, {'event_type': 'fire_smoke_suspected'})):
        rejects(lambda x: check('observation.schema.json', x), {**base, **change})
    bad = dict(fall); del bad['evidence_status']
    rejects(lambda x: check('observation.schema.json', x), bad)
    check('evidence.schema.json', read('evidence.example.json'))
    multi = read('multi-box-delivery.example.json')
    check('multi-box-delivery.schema.json', multi)
    for key in ('accepted_ack', 'duplicate_ack', 'skip_ack', 'stream_state'):
        check('acknowledgement.schema.json', multi[key])

    package = read('delivery-agent-package.example.json')
    manifest = package['manifest']
    check('delivery-agent-package.schema.json', manifest)  # resolves all child schemas
    ack = package['durable_acknowledgement']
    check('delivery-agent-acknowledgement.schema.json', ack)
    assert ack['package_id'] == manifest['package_id']
    assert ack['deployment_id'] == manifest['deployment_id'] == manifest['observation']['deployment_id']
    objects = [('observation', manifest['observation']['observation_id'])]
    for item in manifest['evidence']:
        metadata = item['metadata']
        assert metadata['observation_id'] == manifest['observation']['observation_id']
        assert metadata['evidence_id'] in manifest['observation']['evidence_ids']
        objects.append(('evidence', metadata['evidence_id']))
    objects += [('embedding', item['embedding_id']) for item in manifest['embeddings']]
    assert [(row['object_type'], row['object_id']) for row in ack['sequences']] == objects
    assert [r['sequence'] for r in ack['sequences']] == list(range(ack['sequences'][0]['sequence'], ack['sequences'][0]['sequence'] + len(objects)))
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode())
    digest.update(b'\0evidence_0\0example-evidence-bytes')
    assert digest.hexdigest() == '26c5da21f0dd5488a5c22d87f44ece92a53d140aa46e41469d7c6ce040fd590f'
    status = {
        'deployment_id': 'north-yard', 'outbox_used_bytes': 1024,
        'outbox_max_bytes': 2147483648,
        'states': {key: 0 for key in SCHEMAS['delivery-agent-status.schema.json']['properties']['states']['required']},
        'pending_record_count': 0, 'pending_package_count': 0,
        'oldest_pending_sequence': None, 'oldest_pending_age_seconds': None,
        'highest_contiguous_sequence': 43, 'highest_received_sequence': 43,
        'last_durable_package_at': None, 'last_upload_at': None,
        'connection_state': 'offline', 'last_error_code': None,
        'stream_id': 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb', 'delivery_paused': False,
    }
    check('delivery-agent-status.schema.json', status)
    for code in ('package_id_conflict', 'outbox_full', 'durability_unavailable'):
        check('delivery-agent-error.schema.json', {'error': {'code': code, 'message': code, 'retryable': code != 'package_id_conflict'}})

    window = read('scene-window.example.json')
    assert window['binding'] == binding
    validate_window(window['analysed'], binding)
    validate_window({'observation': window['skipped'], 'evidence': [], 'embeddings': []}, binding)
    fallback = copy.deepcopy(window['analysed'])
    fallback['evidence'] = [window['clip_fallback_frame_example']]
    fallback['observation']['evidence_ids'] = [fallback['evidence'][0]['evidence_id']]
    fallback['embeddings'][0]['evidence_id'] = fallback['evidence'][0]['evidence_id']
    del fallback['observation']['window']['clip_observation_id']
    validate_window(fallback, binding)
    no_action = copy.deepcopy(window['analysed'])
    del no_action['observation']['action']
    disabled = copy.deepcopy(binding)
    disabled['scene_windows']['action_enabled'] = False
    validate_window(no_action, disabled)
    rejects(lambda x: validate_window(x, disabled), window['analysed'])

    # Mutations cover semantic failures across schema and relational boundaries.
    for field, value in (('window_seconds', 5), ('start_interval_seconds', 1),
                         ('semantic_samples_per_window', 0), ('action_enabled', 'yes')):
        bad = copy.deepcopy(desired)
        bad['cameras'][0]['bindings'][-1]['scene_windows'][field] = value
        rejects(resolve_desired_state, bad)
    warehouse = copy.deepcopy(desired)
    warehouse_binding = next(b for b in warehouse['cameras'][0]['bindings'] if b['app'] == 'scene_windows')
    warehouse_binding['scene_windows']['warehouse_regions'] = [{'zone_id': 'parking-zone', 'kind': 'dock'}]
    rejects(resolve_desired_state, warehouse)
    warehouse_binding.update(scope='geometry', geometry_ids=['parking-zone'])
    assert resolve_desired_state(warehouse)['cameras'][0]['bindings'][-1]['scope'] == 'geometry'
    bad = copy.deepcopy(desired)
    next(b for b in bad['cameras'][0]['bindings'] if b['app'] == 'scene_search')['scene_windows'] = {}
    rejects(resolve_desired_state, bad)
    bad = copy.deepcopy(desired)
    bad['schema_version'] = '8.0'
    rejects(resolve_desired_state, bad)
    for mutate in (
        lambda b: b['observation'].update(schema_version='7.0'),
        lambda b: b['observation']['action'].update(scores=[0.2] * 5),
        lambda b: b['observation']['action'].update(scores=[0.5] * 174),
        lambda b: b['observation']['action'].update(model_version='unqualified'),
        lambda b: b['observation'].update(scope='geometry', zone_id='parking-zone'),
        lambda b: b['observation']['window'].update(clip_observation_id='aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'),
        lambda b: b['evidence'][0].update(clip_started_at='2026-12-01T10:00:07Z'),
        lambda b: b['evidence'][0].update(content_type='image/jpeg'),
        lambda b: b['evidence'][0].update(size_bytes=20971521),
        lambda b: b['embeddings'][0].update(captured_at='2026-12-01T10:00:09Z'),
        lambda b: b['embeddings'][0].update(model_version='unqualified'),
        lambda b: b['embeddings'][0].update(evidence_id='aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa'),
    ):
        bad = copy.deepcopy(window['analysed'])
        mutate(bad)
        rejects(lambda x: validate_window(x, binding), bad)
    scene_search = next(b for b in desired['cameras'][0]['bindings'] if b['app'] == 'scene_search')
    rejects(lambda x: validate_window(x, scene_search), window['analysed'])
    bad = {'observation': copy.deepcopy(window['skipped']), 'evidence': [], 'embeddings': []}
    bad['observation']['action'] = window['analysed']['observation']['action']
    rejects(lambda x: validate_window(x, binding), bad)
    labels = ROOT / contract['actionProfiles'][0]['labelsFile']
    assert hashlib.sha256(labels.read_bytes()).hexdigest() == contract['actionProfiles'][0]['labels'].split('sha256-')[1]
    assert sorted(map(int, json.loads(labels.read_text()))) == list(range(174))
    assert contract['retention']['edgeOutbox']['ageMeasuredFrom'] == 'durable_outbox_created_at'
    videos = contract['retention']['controlPlane']['videos']
    assert videos['maximumBytes'] == 4000000000 and videos['maximumAgeDays'] == 2
    assert 'configuredMaximumAggregateFPS' not in contract['retention']['physicalBox']  # no aggregate fps cap
    validate_enrollment_examples(contract, events, desired)
    print(f'PASS: {len(SCHEMAS)} V9 schemas, {len(events)} legacy-shape V9 observations, complete handoff/digest, defaults, scene windows/fallbacks and rejection checks')


def validate_enrollment_examples(contract, events, desired):
    extension = contract['faceEnrollment']
    assert extension['package']['slotCapacity'] == ENROLLMENT_SLOT_CAPACITY
    assert extension['profileId'] == ENROLLMENT_FACE_PROFILE
    assert extension['cameraHealth']['state'] in contract['managementCompatibility']['cameraHealthStates']
    profile = next(row for row in contract['embeddingProfiles'] if row['profile_id'] == ENROLLMENT_FACE_PROFILE)
    manifest = read(contract['schemas']['faceEnrollmentExample'])
    live = read(contract['schemas']['enrollmentLiveExample'])
    observation = manifest['observation']
    session = observation['enrollment']['session_id']
    status = live[0]
    candidates = {row['candidate_id']: row for row in live[1:]}
    for message in live:
        validate_enrollment_live(message)
    assert {slot['slot']: slot['capacity'] for slot in status['slots']} == ENROLLMENT_SLOT_CAPACITY
    assert {item['candidate_id'] for slot in status['slots'] for item in slot['candidates']
            if item['state'] == 'approved'} == set(candidates)

    parts = {}
    for item in manifest['evidence']:
        metadata = item['metadata']
        candidate = candidates[metadata['candidate_id']]
        assert candidate['session_id'] == session
        for key in ('slot', 'captured_at', 'source_frame_id', 'yaw', 'pitch', 'roll', 'quality'):
            assert candidate[key] == metadata[key]
        parts[item['part_name']] = base64.b64decode(candidate['crop_jpeg'], validate=True)
    for embedding in manifest['embeddings']:
        for yaml_key, wire_key in (('modelId', 'model_id'), ('modelVersion', 'model_version'),
                                   ('weightRevision', 'weight_revision'), ('preprocessingId', 'preprocessing_id'),
                                   ('normalization', 'normalization'), ('kind', 'kind')):
            assert profile[yaml_key] == embedding[wire_key]
        assert profile['dim'] == len(embedding['vector']) == 512

    state = copy.deepcopy(desired)
    state['revision'] = observation['config_revision']
    camera = state['cameras'][0]
    camera['enrollment'] = {'session_id': session, 'expires_at': '2026-12-11T10:10:00Z'}
    identity = next(binding for binding in camera['bindings'] if binding['app'] == 'person_identity')
    identity['embedding_profile_ids'] = [ENROLLMENT_FACE_PROFILE]
    assert resolve_desired_state(state)['cameras'][0]['enrollment'] == camera['enrollment']
    for key, invalid in (('expires_at', '2026-12-11T10:10:00+00:00'), ('session_id', 'bad'), ('name', 'Alice')):
        bad = copy.deepcopy(state)
        bad['cameras'][0]['enrollment'][key] = invalid
        rejects(resolve_desired_state, bad)
    bad = copy.deepcopy(state)
    other = copy.deepcopy(camera)
    other['camera_id'] = 'another-camera'
    bad['cameras'].append(other)
    rejects(resolve_desired_state, bad)
    del other['enrollment']
    resolve_desired_state(bad)

    health = copy.deepcopy(next(event for event in events if event['event_type'] == 'camera_health'))
    health.update(state='enrolling', reason='enrollment_session')
    check('observation.schema.json', health)
    rejects(lambda value: check('observation.schema.json', value), dict(health, reason='other'))
    rejects(lambda value: check('observation.schema.json', value), dict(health, state='degraded'))

    for key in ('captured_at', 'source_frame_id'):
        bad = copy.deepcopy(live[1])
        del bad[key]
        rejects(validate_enrollment_live, bad)
    rejects(validate_enrollment_live, dict(live[1], source_frame_id='camera:123'))
    for mutate in (
        lambda slots: slots[0].update(capacity=1),
        lambda slots: slots[0].update(candidates=[*slots[0]['candidates'], slots[1]['candidates'][0]]),
        lambda slots: slots[4].update(slot=slots[5]['slot']),
        lambda slots: slots[4].update(candidates=slots[0]['candidates'][:1]),
        lambda slots: slots[4].update(state='empty'),
    ):
        bad = copy.deepcopy(status)
        mutate(bad['slots'])
        rejects(validate_enrollment_live, bad)

    def validate_final(value):
        validate_enrollment_package(value, parts, state)

    validate_final(manifest)
    for key in ('stream_session_id', 'use_case_id', 'started_at', 'ended_at'):
        bad = copy.deepcopy(manifest)
        del bad['observation'][key]
        rejects(validate_final, bad)
    for key in ('source_frame_id', 'presence_id', 'stream_session_id', 'use_case_id'):
        bad = copy.deepcopy(manifest)
        bad['observation'][key] = session if key not in ('source_frame_id', 'presence_id') else None
        rejects(validate_final, bad)
    for mutate in (
        lambda package: package.update(deployment_id='wrong'),
        lambda package: package['observation'].update(camera_id='wrong'),
        lambda package: package['observation']['enrollment'].update(session_id=manifest['package_id']),
        lambda package: package['observation']['enrollment'].update(slots=['left_30', 'right_30', 'left_60']),
        lambda package: package['observation']['enrollment'].update(crop_count=5),
        lambda package: package['observation']['enrollment'].update(crop_count=7),
        lambda package: package['observation']['enrollment'].update(crop_count=10),
        lambda package: package['evidence'][3]['metadata'].update(slot='front'),
        lambda package: package['evidence'][4]['metadata'].update(slot='left_30'),
        lambda package: package['evidence'][0]['metadata'].pop('candidate_id'),
        lambda package: package['evidence'][0]['metadata'].pop('quality'),
        lambda package: package['evidence'][0]['metadata'].update(content_type='image/png'),
        lambda package: package['evidence'][0]['metadata'].update(source_frame_id='camera:123'),
        lambda package: package['evidence'][0]['metadata'].update(
            candidate_id=package['evidence'][1]['metadata']['candidate_id']),
        lambda package: package['evidence'][0]['metadata'].update(
            source_frame_id=package['evidence'][1]['metadata']['source_frame_id']),
        lambda package: package['evidence'][0]['metadata'].update(
            sha256=package['evidence'][1]['metadata']['sha256']),
        lambda package: package['embeddings'][0].update(evidence_id=package['embeddings'][1]['evidence_id']),
        lambda package: package['embeddings'][0].update(source_frame_id=package['embeddings'][1]['source_frame_id']),
        lambda package: package['embeddings'][0].update(captured_at=package['embeddings'][1]['captured_at']),
        lambda package: package['embeddings'][0].update(enrollment_session_id=manifest['package_id']),
        lambda package: package['embeddings'][0].update(presence_id=None),
        lambda package: package['embeddings'][0].update(use_case_id='person-search'),
        lambda package: package['embeddings'][0].update(vector=[0.0] * 512),
        lambda package: package['embeddings'][0].update(vector=[float('nan')] + [0.0] * 511),
        lambda package: package['embeddings'][0]['vector'].pop(),
    ):
        bad = copy.deepcopy(manifest)
        mutate(bad)
        rejects(validate_final, bad)
    rejects(lambda value: validate_enrollment_package(manifest, value, state),
            dict(parts, evidence_0=b'wrong'))
    rejects(lambda value: validate_enrollment_package(manifest, value, state),
            {name: raw for name, raw in parts.items() if name != 'evidence_0'})

    # Extend the six-crop example to all nine positions, using unique JPEG comments.
    full = copy.deepcopy(manifest)
    full_parts = parts.copy()
    full_observation = full['observation']
    for index, slot in enumerate(('right_60', 'up', 'down'), 6):
        item = copy.deepcopy(manifest['evidence'][0])
        embedding = copy.deepcopy(manifest['embeddings'][0])
        new_ids = {key: str(uuid5(UUID(session), f'{key}-{index}'))
                   for key in ('candidate_id', 'evidence_id', 'source_frame_id', 'embedding_id')}
        name = f'evidence_{index}'
        jpeg = parts['evidence_0']
        raw = jpeg[:2] + b'\xff\xfe\x00\x03' + bytes([index]) + jpeg[2:]
        item['part_name'] = name
        item['metadata'].update(
            {key: new_ids[key] for key in ('candidate_id', 'evidence_id', 'source_frame_id')},
            slot=slot, size_bytes=len(raw), sha256='sha256:' + hashlib.sha256(raw).hexdigest(),
        )
        embedding.update({key: new_ids[key] for key in ('embedding_id', 'evidence_id', 'source_frame_id')})
        full['evidence'].append(item)
        full['embeddings'].append(embedding)
        full_parts[name] = raw
        full_observation['evidence_ids'].append(new_ids['evidence_id'])
        full_observation['embedding_ids'].append(new_ids['embedding_id'])
        full_observation['enrollment']['slots'].append(slot)
    full_observation['enrollment']['crop_count'] = 9
    validate_enrollment_package(full, full_parts, state)
    validate_normal_face(events, manifest)
    print('PASS: enrollment schemas, live status and candidates, 6/9-crop manifests, rejected malformed packages, and normal face associations')


def validate_normal_face(events, enrollment_manifest):
    observation = copy.deepcopy(next(event for event in events if event['event_type'] == 'person_feature_sample'))
    example = copy.deepcopy(enrollment_manifest)
    example['observation'] = observation
    example['evidence'] = example['evidence'][:1]
    item = example['evidence'][0]['metadata']
    for key in ('candidate_id', 'slot', 'quality', 'yaw', 'pitch', 'roll'):
        del item[key]
    item.update({key: observation[key] for key in ('observation_id', 'source_frame_id')},
                evidence_id=observation['evidence_ids'][0])
    example['embeddings'] = example['embeddings'][:1]
    embedding = example['embeddings'][0]
    del embedding['enrollment_session_id']
    embedding.update({key: observation[key] for key in ('observation_id', 'source_frame_id', 'use_case_id', 'presence_id')},
                     evidence_id=item['evidence_id'], embedding_id=observation['embedding_ids'][0])
    observation['profile_id'] = ENROLLMENT_FACE_PROFILE
    validate_recognition_package(example)
    validate_embedding(embedding)
    for key, wrong in (('model_id', 'other'), ('model_version', 'v18.1'),
                       ('weight_revision', 'other'), ('preprocessing_id', 'other'), ('normalization', 'none')):
        rejects(validate_embedding, dict(embedding, **{key: wrong}))
    for scale in (0.999, 1.001):
        validate_embedding(dict(embedding, vector=[scale] + [0.0] * 511))
    for scale in (0.9989, 1.0011, float('inf')):
        rejects(validate_embedding, dict(embedding, vector=[scale] + [0.0] * 511))

    legacy = copy.deepcopy(example)
    legacy['observation']['profile_id'] = 'adaface-ir101-v18.1'
    legacy_embedding = legacy['embeddings'][0]
    del legacy_embedding['weight_revision']
    legacy_embedding.update(profile_id='adaface-ir101-v18.1', model_version='v18.1', preprocessing_id='adaface-112-aligned')
    validate_recognition_package(legacy)
    for normal in (example, legacy):
        for section, key in (('observation', 'source_frame_id'), ('observation', 'presence_id'),
                             ('embeddings', 'presence_id'), ('embeddings', 'use_case_id')):
            bad = copy.deepcopy(normal)
            target = bad[section] if section == 'observation' else bad[section][0]
            del target[key]
            rejects(validate_recognition_package, bad)
        for target in ('evidence', 'embeddings'):
            bad = copy.deepcopy(normal)
            item = bad[target][0]['metadata'] if target == 'evidence' else bad[target][0]
            item['source_frame_id'] = 'wrong-frame'
            rejects(validate_recognition_package, bad)
    bad = copy.deepcopy(example)
    bad['embeddings'] = [enrollment_manifest['embeddings'][0]]
    rejects(lambda value: check('delivery-agent-package.schema.json', value), bad)
    bad = copy.deepcopy(example)
    bad['evidence'] = [enrollment_manifest['evidence'][0]]
    rejects(lambda value: check('delivery-agent-package.schema.json', value), bad)


if __name__ == '__main__':
    main()
