"""Fall/staff use-case switches (V9-hos design 5.3)."""
import usecase_gates as ug


def test_needs_fall_and_staff():
    want = ug.needs([{"app": "fall_detection"}, {"app": "staff_classification"}, {"app": "fire_smoke"}])
    assert want["fall"] and want["staff"]
    assert want["fire"] is False  # V9-hos: fire/smoke removed - the fire branch never gets a frame
    want = ug.needs([{"app": "person_presence"}])
    assert not want["fall"] and not want["staff"] and not want["fire"]


def test_steps_appended_only():
    assert ug.STEPS[:4] == ("fire", "plates", "faces", "scene")
    assert ug.STEPS[4:] == ("fall", "staff")


def test_flags_one_int_per_step():
    cam = {}
    assert len(ug.flags(cam)) == len(ug.STEPS)
