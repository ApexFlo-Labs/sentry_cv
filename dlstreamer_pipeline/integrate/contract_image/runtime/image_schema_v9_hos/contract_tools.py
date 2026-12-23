"""Reference validation/default resolution for the V9 target, not runtime support."""

import copy
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker, RefResolver

ROOT = Path(__file__).resolve().parent
SCHEMAS = {p.name: json.loads(p.read_text()) for p in ROOT.glob('*.schema.json')}
FORMATS = FormatChecker()


def check(name, value):
    store = {}
    for filename, item in SCHEMAS.items():
        # Localize URN IDs so older jsonschema releases can resolve relative
        # cross-file and fragment references without network access.
        item = copy.deepcopy(item)
        uri = (ROOT / filename).as_uri()
        item['$id'] = uri
        store[uri] = item
    schema = store[(ROOT / name).as_uri()]
    resolver = RefResolver(base_uri=ROOT.as_uri() + '/', referrer=schema, store=store)
    Draft202012Validator(schema, resolver=resolver, format_checker=FORMATS).validate(value)


def resolve_desired_state(value):
    """Materialize effective values; JSON Schema defaults alone do not apply them."""
    state = copy.deepcopy(value)
    window_schema = SCHEMAS['desired-state.schema.json']['$defs']['sceneWindows']
    for camera in state.get('cameras', []):
        camera.setdefault('fps', 8)
        for binding in camera.get('bindings', []):
            if binding.get('app') == 'scene_search':
                binding.setdefault('sample_interval_seconds', 2)
            if binding.get('app') == 'scene_windows':
                config = binding.setdefault('scene_windows', {})
                if not isinstance(config, dict):
                    raise ValueError('scene_windows must be an object')
                for key, spec in window_schema['properties'].items():
                    if 'default' in spec:
                        config.setdefault(key, copy.deepcopy(spec['default']))
    check('desired-state.schema.json', state)
    cameras = set()
    for camera in state['cameras']:
        if camera['camera_id'] in cameras:
            raise ValueError('duplicate camera_id')
        cameras.add(camera['camera_id'])
        if sum(b['app'] == 'scene_windows' for b in camera['bindings']) > 1:
            raise ValueError('one scene_windows binding per camera')
        bindings = set()
        for binding in camera['bindings']:
            if binding['use_case_id'] in bindings:
                raise ValueError('duplicate use_case_id')
            bindings.add(binding['use_case_id'])
            beds = binding.get('bed_geometry_ids', [])  # V9-hos: bed zones of a fall_detection binding
            zones = {z['id'] for z in camera.get('geometry', {}).get('zones', [])}
            if any(z not in zones for z in beds):
                raise ValueError('bed_geometry_ids must reference zones of the same camera')
            if binding['app'] == 'scene_windows':
                config = binding['scene_windows']
                regions = config.get('warehouse_regions', [])
                ids = [r['zone_id'] for r in regions]
                if len(ids) != len(set(ids)) or any(z not in binding['geometry_ids'] for z in ids):
                    raise ValueError('warehouse regions must reference unique zones in this binding')
                if regions and binding['scope'] != 'geometry':
                    raise ValueError('warehouse monitoring requires zone-scoped embeddings')
                if config.get('start_interval_seconds', config['window_seconds']) < config['window_seconds']:
                    raise ValueError('overlapping windows are forbidden')
    return state


def utc(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00'))


def validate_window(bundle, binding):
    """Validate relations JSON Schema cannot express within one window package."""
    observation = bundle['observation']
    check('observation.schema.json', observation)
    if binding['app'] != 'scene_windows' or observation['use_case_id'] != binding['use_case_id']:
        raise ValueError('window must reference its scene_windows binding')
    if observation['event_type'] != 'scene_sample' or observation['trigger'] != 'window':
        raise ValueError('not a scene window')
    if 'scope' in binding and observation['scope'] != binding['scope']:
        raise ValueError('window scope differs from its binding')
    if 'geometry_ids' in binding and observation['scope'] == 'geometry' and observation.get('zone_id') not in binding['geometry_ids']:
        raise ValueError('window zone is not in its binding')
    window = observation['window']
    start, end = utc(window['started_at']), utc(window['ended_at'])
    config = {k: v['default'] for k, v in SCHEMAS['desired-state.schema.json']['$defs']['sceneWindows']['properties'].items() if 'default' in v}
    config.update(binding.get('scene_windows', {}))
    if not 0 < (end - start).total_seconds() <= config['window_seconds'] <= 4:
        raise ValueError('invalid analysis window duration')
    if utc(observation['observed_at']) != end:
        raise ValueError('window observed_at must equal ended_at')
    evidence = bundle.get('evidence', [])
    embeddings = bundle.get('embeddings', [])
    evidence_ids = [item['evidence_id'] for item in evidence]
    embedding_ids = [item['embedding_id'] for item in embeddings]
    if len(set(evidence_ids)) != len(evidence_ids) or evidence_ids != observation['evidence_ids']:
        raise ValueError('evidence IDs must match observation exactly')
    if len(set(embedding_ids)) != len(embedding_ids) or embedding_ids != observation['embedding_ids']:
        raise ValueError('embedding IDs must match observation exactly')
    if window['status'] == 'skipped_pressure':
        if evidence or embeddings:
            raise ValueError('skipped window cannot carry media or embeddings')
        return
    if len(evidence) != 1:
        raise ValueError('one clip or fallback frame per window')
    media = evidence[0]
    check('evidence.schema.json', media)
    if media['evidence_type'] not in ('clip', 'frame', 'scene_region_crop'):
        raise ValueError('full-frame clip or JPEG fallback required')
    if media['evidence_type'] == 'clip':
        if not utc(media['clip_started_at']) <= start < end <= utc(media['clip_ended_at']):
            raise ValueError('clip must cover complete window')
        if utc(media['captured_at']) != utc(media['clip_started_at']):
            raise ValueError('clip captured_at must equal actual clip start')
        if window.get('clip_observation_id') != observation['observation_id']:
            raise ValueError('clip owner must reference itself')
    else:
        if not start <= utc(media['captured_at']) <= end:
            raise ValueError('fallback frame outside window')
        if window.get('clip_observation_id') == observation['observation_id']:
            raise ValueError('fallback window cannot claim to own a clip')
    if len(embeddings) != config['semantic_samples_per_window']:
        raise ValueError('semantic sample count differs from effective configuration')
    for child in [media, *embeddings]:
        if child['observation_id'] != observation['observation_id']:
            raise ValueError('child observation ownership mismatch')
        if child['source_frame_id'] != observation['source_frame_id']:
            raise ValueError('child source frame mismatch')
    for embedding in embeddings:
        check('embedding.schema.json', embedding)
        if embedding['kind'] != 'semantic' or embedding['profile_id'] != 'siglip2-base-v1':
            raise ValueError('window requires semantic SigLIP2 vectors')
        if embedding['use_case_id'] != binding['use_case_id'] or embedding['evidence_id'] != media['evidence_id']:
            raise ValueError('embedding binding/evidence mismatch')
        if embedding['presence_id'] is not None:
            raise ValueError('window embedding cannot claim a subject presence')
        if (embedding['model_id'], embedding['model_version'], embedding['preprocessing_id']) != (
            'google/siglip2-base-patch16-224', '75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2',
            'scene-window-224h-squash224-v1',
        ):
            raise ValueError('incompatible semantic model/preprocessing')
        if not start <= utc(embedding['captured_at']) <= end:
            raise ValueError('embedding timestamp outside window')
        if not all(math.isfinite(v) for v in embedding['vector']) or abs(sum(v*v for v in embedding['vector']) - 1) > 1e-6:
            raise ValueError('semantic vector must be finite and L2 normalized')
    action = observation.get('action')
    if action and not config['action_enabled']:
        raise ValueError('action disabled by deployment')
    if action:
        if not start <= utc(action['frames_started_at']) <= utc(action['frames_ended_at']) <= end:
            raise ValueError('action frames outside window')
        if not all(math.isfinite(v) for v in action['scores']) or abs(sum(action['scores']) - 1) > 1e-6:
            raise ValueError('action scores must sum to one')


ENROLLMENT_FACE_PROFILE = 'adaface-ir101-int8-v1'
ENROLLMENT_SLOT_CAPACITY = {
    'front': 3, 'left_30': 1, 'right_30': 1, 'left_60': 1, 'right_60': 1, 'up': 1, 'down': 1,
}


def validate_embedding(embedding):
    """Validate the V9 embedding and the INT8 face profile's numeric norm."""
    check('embedding.schema.json', embedding)
    _validate_face_norm(embedding)


def _validate_face_norm(embedding):
    if embedding['profile_id'] == ENROLLMENT_FACE_PROFILE:
        norm = math.hypot(*embedding['vector'])
        # Compare directly to the endpoints to include the stated tolerance.
        if not 0.999 <= norm <= 1.001:
            raise ValueError('INT8 face vector must be finite and unit length within 0.001')


def _require_unique(values, label):
    if len(values) != len(set(values)):
        raise ValueError(f'duplicate {label}')


def validate_enrollment_live(message):
    """Validate one live message, including session-wide IDs in a status snapshot."""
    json.dumps(message, allow_nan=False)
    check('enrollment-live.schema.json', message)
    if message['type'] == 'enrollment_status':
        slots = message['slots']
        _require_unique([row['slot'] for row in slots], 'status slot')
        _require_unique([
            item['candidate_id'].lower() for row in slots for item in row['candidates']
        ], 'status candidate ID')


def validate_enrollment_package(manifest, parts, desired_state):
    """Validate a final manifest and its raw parts against the owning enrollment revision.

    The supplied desired state is the snapshot that authorized capture. Approval
    history, the physical-camera lease and the Finish transition are owned by
    the session implementation.
    """
    json.dumps(manifest, allow_nan=False)
    check('delivery-agent-package.schema.json', manifest)
    observation = manifest['observation']
    if observation['event_type'] != 'face_enrollment':
        raise ValueError('not a face enrollment package')

    state = resolve_desired_state(desired_state)
    enrollment = observation['enrollment']
    camera = next((camera for camera in state['cameras']
                   if camera['camera_id'] == observation['camera_id']), {})
    owner = camera.get('enrollment')
    if (manifest['deployment_id'] != observation['deployment_id']
            or state['deployment_id'] != observation['deployment_id']
            or state['revision'] != observation['config_revision']
            or not owner or owner['session_id'].lower() != enrollment['session_id'].lower()):
        raise ValueError('package does not belong to the configured camera enrollment session')

    start, end = utc(observation['started_at']), utc(observation['ended_at'])
    if not start <= end <= utc(observation['observed_at']):
        raise ValueError('invalid enrollment observation time range')
    capture_deadline = min(end, utc(owner['expires_at']))

    evidence = manifest['evidence']
    embeddings = manifest['embeddings']
    media = [item['metadata'] for item in evidence]
    if len(media) != enrollment['crop_count'] or len(embeddings) != len(media):
        raise ValueError('enrollment crop count must match evidence and embeddings')
    for items, key, listed in (
        (media, 'evidence_id', observation['evidence_ids']),
        (embeddings, 'embedding_id', observation['embedding_ids']),
    ):
        ids = [item[key].lower() for item in items]
        listed_ids = [item.lower() for item in listed]
        _require_unique(ids, key)
        _require_unique(listed_ids, key)
        if set(ids) != set(listed_ids):
            raise ValueError(f'{key} values must match the observation')

    counts = Counter(item['slot'] for item in media)
    if set(counts) != set(enrollment['slots']) or any(
        count > ENROLLMENT_SLOT_CAPACITY[slot] for slot, count in counts.items()
    ):
        raise ValueError('enrollment slots must match crops and respect capacities')
    _require_unique([item['candidate_id'].lower() for item in media], 'candidate ID')
    _require_unique([item['source_frame_id'].lower() for item in media], 'source frame')
    _require_unique([item['sha256'] for item in media], 'crop SHA-256')

    names = [item['part_name'] for item in evidence]
    _require_unique(names, 'multipart part name')
    if set(names) != set(parts):
        raise ValueError('multipart parts must match manifest exactly')
    for name, item in zip(names, media):
        raw = parts[name]
        if (len(raw) != item['size_bytes']
                or 'sha256:' + hashlib.sha256(raw).hexdigest() != item['sha256']):
            raise ValueError('crop byte size or SHA-256 does not match')
        if not start <= utc(item['captured_at']) <= capture_deadline:
            raise ValueError('crop captured outside enrollment interval')

    parent_id = observation['observation_id'].lower()
    if any(item['observation_id'].lower() != parent_id for item in [*media, *embeddings]):
        raise ValueError('child observation ownership mismatch')
    _require_unique([item['evidence_id'].lower() for item in embeddings], 'embedding evidence link')
    media_by_id = {item['evidence_id'].lower(): item for item in media}
    for embedding in embeddings:
        item = media_by_id.get(embedding['evidence_id'].lower())
        if (item is None or embedding['enrollment_session_id'].lower() != owner['session_id'].lower()
                or embedding['source_frame_id'].lower() != item['source_frame_id'].lower()
                or utc(embedding['captured_at']) != utc(item['captured_at'])):
            raise ValueError('embedding must match its crop, capture time, frame and enrollment session')
        _validate_face_norm(embedding)


def validate_recognition_package(manifest):
    """Validate a normal face feature sample and its V9 analytics associations."""
    check('delivery-agent-package.schema.json', manifest)
    observation = manifest['observation']
    if observation['event_type'] != 'person_feature_sample' or observation['kind'] != 'face':
        raise ValueError('not a normal face feature sample')
    media = {item['metadata']['evidence_id']: item['metadata'] for item in manifest['evidence']}
    embeddings = manifest['embeddings']
    if (manifest['deployment_id'] != observation['deployment_id']
            or len(media) != len(manifest['evidence'])
            or set(media) != set(observation['evidence_ids'])
            or len(embeddings) != len(observation['embedding_ids'])
            or {item['embedding_id'] for item in embeddings} != set(observation['embedding_ids'])):
        raise ValueError('feature sample package IDs must match the observation')
    for item in media.values():
        if (item['observation_id'] != observation['observation_id']
                or item['source_frame_id'] != observation['source_frame_id']
                or item['evidence_type'] != 'face_crop'):
            raise ValueError('face evidence must match the feature observation and source frame')
    for embedding in embeddings:
        if (embedding['evidence_id'] not in media or any(
            embedding[key] != observation[key]
            for key in ('observation_id', 'source_frame_id', 'presence_id', 'use_case_id', 'profile_id', 'kind')
        )):
            raise ValueError('face embedding must match the feature observation and its evidence')
        _validate_face_norm(embedding)
