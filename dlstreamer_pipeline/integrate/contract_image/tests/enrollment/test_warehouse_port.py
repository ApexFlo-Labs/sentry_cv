from types import SimpleNamespace

import pytest
import scene_windows as sw


@pytest.mark.parametrize('context,video', [(False, False), (True, False), (False, True), (True, True)])
def test_warehouse_binding(configured_binding, monkeypatch, context, video):
    monkeypatch.setattr(sw, 'ENGINE_V9', True)
    b = configured_binding
    b['scene_windows'].update(include_full_frame=context, video_enabled=video)
    pipeline = SimpleNamespace(bindings=[b], config={'config_revision': 57}, session_id='test',
                               zones={'bay': {'poly': [[.1,.1],[.6,.1],[.6,.8],[.1,.8]]}})
    plan = sw.v9_plan(pipeline)
    assert [s[0] for s in plan.scopes] == ([None, 'bay'] if context else ['bay'])
    assert plan.synchronized is context
    assert (plan.duration_ns, plan.interval_ns, plan.sample_count) == (2_000_000_000, 2_000_000_000, 1)
    cam = {'config': {'analytics': {'v8_events': {'v8': {'bindings': [b]}}}}}
    assert ('parsebin' in sw.clip_source('source ! decodebin3', cam)) is video
    assert bool(sw._clip_tail(cam)) is video


@pytest.fixture
def configured_binding():
    return {'app': 'scene_windows', 'scope': 'geometry', 'use_case_id': 'dock',
            'geometry_ids': ['bay'], 'scene_windows': {'warehouse_regions': [{'kind': 'dock', 'zone_id': 'bay'}],
            'window_seconds': 2, 'start_interval_seconds': 2, 'semantic_samples_per_window': 1, 'action_enabled': False}}
