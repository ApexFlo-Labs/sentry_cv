from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import usecase_gates
from face_profile import LEGACY_PROFILE, PROFILE


@pytest.mark.parametrize("profile", [PROFILE, LEGACY_PROFILE])
def test_face_gate_applies_and_revises_supported_identity_profile(monkeypatch, profile):
    monkeypatch.setattr(usecase_gates, "ENABLED", True)
    bindings = [
        {"app": "fire_smoke"},
        {"app": "anpr", "embedding_profile_ids": [profile]},
        {"app": "scene_windows"},
        {"app": "person_identity", "embedding_profile_ids": ["unrelated"]},
    ]
    camera = {"n": 4, "config": {"analytics": {"v8_events": {"v8": {"bindings": bindings}}}}}
    detector = Mock()
    pipeline = SimpleNamespace(get_by_name=Mock(return_value=detector))

    def apply(faces, interval):
        usecase_gates.apply(camera, pipeline, 5, Mock())
        pipeline.get_by_name.assert_called_with("sdet4")
        detector.set_property.assert_called_with("inference-interval", interval)
        assert list(camera["ugates"]) == [0, 1, faces, 1, 0, 0]  # V9-hos: fire removed; fall, staff appended (off here)

    apply(0, usecase_gates.NEVER)
    bindings[-1]["embedding_profile_ids"].append(profile)
    apply(1, 5)
    del bindings[-1]
    apply(0, usecase_gates.NEVER)
