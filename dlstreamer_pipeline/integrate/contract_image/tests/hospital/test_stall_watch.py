"""Engine stall watchdog (user 2026-12-23): after a GPU hang the shared detector never recovers in-process, so the
worker must stop itself sooner than 60 s once the detector has worked; at cold start it keeps 60 s."""
import contract_glue
from patched_tree import build  # noqa: F401  (same fixture style as test_hospital_patches)

REPORT = 10


def run(windows):
    """windows: (frames_in_per_s, main_out_per_s) per 10 s report, stuck = frames in and nothing out (the engine's own
    check also counts motion-gate-quiet frames as out); returns the first stall seconds, or 0."""
    state = {}
    for rate_in, rate_out in windows:
        s = contract_glue.stall_seconds(state, rate_in > 0 and rate_out == 0, rate_out, REPORT)
        if s:
            return s
    return 0


def test_after_output_was_seen_twenty_seconds_of_nothing_stops_the_worker():
    assert run([(72, 72)] * 5 + [(72, 0), (72, 0)]) == 20


def test_one_empty_report_after_output_does_not_stop_it():
    assert run([(72, 72), (72, 0), (72, 30), (72, 0), (72, 72)]) == 0


def test_cold_start_keeps_sixty_seconds_before_the_first_output():
    assert run([(72, 0)] * 5) == 0
    assert run([(72, 0)] * 6) == 60


def test_no_input_is_never_a_stall():
    assert run([(72, 72)] + [(0, 0)] * 20) == 0


def test_engine_uses_the_rule(tmp_path):
    src = (build(tmp_path) / "integrate/integrate9.py").read_text()
    assert "contract_glue.stall_seconds(stall_state, stuck, main_rate, REPORT)" in src
    assert "stuck = total_in > 0 and main_rate + quiet_rate < 0.05 * sum(" in src  # V9's stall check kept
    assert "if stalled[0] >= 6:" not in src
    assert 'contract_glue.dump_threads(f"stall: nothing out for {stall_s} s")' in src
