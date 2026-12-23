"""V9-hos: the runtime accepts the hospital contract (sentry-v9-hos) and its apps, and rejects fire_smoke and bad beds."""
import copy
import json
import sys
from pathlib import Path

import pytest

CI = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CI / "runtime"))
from traffic_pilot_runtime import desired_state as ds  # noqa: E402

EXAMPLE = json.loads((CI / "runtime/image_schema_v9_hos/desired-state.example.json").read_text())


@pytest.fixture
def state(tmp_path, monkeypatch):
    # the secret files live under /run/secrets in the image; only that file check is stubbed here
    monkeypatch.setattr(ds.DesiredStateValidator, "_validate_source", lambda self, camera_id, value: None)
    return copy.deepcopy(EXAMPLE), ds.DesiredStateValidator(tmp_path)


def test_contract_is_hospital():
    assert ds.CONTRACT == "sentry-v9-hos" and ds.SCHEMA_VERSION == "9.0"
    assert ds.SCHEMA_PATH.parent.name == "image_schema_v9_hos"


def test_hospital_example_accepted_and_passed_to_v8(state, tmp_path):
    data, validator = state
    validator.validate(data)
    path = tmp_path / "desired.json"
    path.write_text(json.dumps(data))
    loaded = validator.load(path)
    ward = next(c for c in loaded.cameras if c.camera_id == "ward-camera")
    assert "fire_smoke_detection" not in {a for c in loaded.cameras for a in c.apps}
    fall = next(b for b in ward.config["v8"]["bindings"] if b["app"] == "fall_detection")
    assert fall["bed_geometry_ids"] == ["bed-1"]


@pytest.mark.parametrize("change", [
    lambda b: b.update(app="fire_smoke", object_types=[]),
    lambda b: b.update(bed_geometry_ids=["no-such-zone"]),
    lambda b: b.update(geometry_ids=["no-such-zone"]),
])
def test_rejected(state, change):
    data, validator = state
    change(next(c for c in data["cameras"] if c["camera_id"] == "ward-camera")["bindings"][0])
    with pytest.raises(ValueError):
        validator.validate(data)
