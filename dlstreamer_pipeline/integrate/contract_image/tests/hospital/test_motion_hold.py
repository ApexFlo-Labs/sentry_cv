"""V9-hos: the engine gives each camera's motion gate the hold slot of its shared header (H[110], set by Hospital)."""
import ctypes

import numpy as np

import motion_gate


class FakeCg:
    def __init__(self):
        self.calls = []

        class Fn:
            argtypes = None

            def __call__(fn, gate, ptr):
                self.calls.append((gate, ptr))
        self.cmotion_set_hold = Fn()


def test_set_hold_points_at_header_slot_110(monkeypatch):
    monkeypatch.setattr(motion_gate, "ENABLED", True)
    cg = FakeCg()
    hdr = np.zeros(128, np.int64)
    gate = ctypes.c_void_p(1234)
    motion_gate.set_hold({"motion": gate, "motion_cg": cg, "hdr": hdr})
    assert len(cg.calls) == 1
    assert cg.calls[0][0] is gate and cg.calls[0][1].value == hdr.ctypes.data + 110 * 8


def test_set_hold_without_gate_is_noop(monkeypatch):
    monkeypatch.setattr(motion_gate, "ENABLED", True)
    motion_gate.set_hold({"hdr": np.zeros(128, np.int64)})
    monkeypatch.setattr(motion_gate, "ENABLED", False)
    cg = FakeCg()
    motion_gate.set_hold({"motion": ctypes.c_void_p(1), "motion_cg": cg, "hdr": np.zeros(128, np.int64)})
    assert cg.calls == []
