"""Run with the system Python and GStreamer GI bindings."""
import sys
import threading
import time
import unittest
from pathlib import Path

import gi
gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from source_teardown import SourceTeardown


class ReconnectTest(unittest.TestCase):
    def test_blocked_query_during_reconnect(self):
        Gst.init(None)
        pipeline = Gst.Pipeline.new(None)
        retirement = SourceTeardown(pipeline, self.fail_on_error)
        independent = Gst.parse_bin_from_description(
            "videotestsrc is-live=true ! fakesink name=monitor sync=false async=false", False)
        pipeline.add(independent)
        sibling_frames = []
        independent.get_by_name("monitor").get_static_pad("sink").add_probe(
            Gst.PadProbeType.BUFFER,
            lambda *_: sibling_frames.append(time.monotonic()) or Gst.PadProbeReturn.OK)
        downstream = Gst.parse_bin_from_description(
            "queue leaky=downstream max-size-buffers=4 ! clocksync ts-offset=30000000000 "
            "! fakesink async=false sync=false", True)
        pipeline.add(downstream)
        sink = downstream.get_static_pad("sink")
        pipeline.set_state(Gst.State.PLAYING)
        try:
            for i in range(9):
                entered, returned = threading.Event(), threading.Event()
                source = Gst.parse_bin_from_description("videotestsrc is-live=true ! queue name=tail", False)
                ghost = Gst.GhostPad.new("src", source.get_by_name("tail").get_static_pad("src"))
                source.add_pad(ghost)
                pipeline.add(source)
                self.assertEqual(ghost.link(sink), Gst.PadLinkReturn.OK)
                frames = []
                def query(pad, info):
                    frames.append(True)
                    if len(frames) == 3:
                        entered.set()
                        pad.peer_query(Gst.Query.new_drain())
                        returned.set()
                    return Gst.PadProbeReturn.OK
                ghost.add_probe(Gst.PadProbeType.BUFFER, query)
                source.sync_state_with_parent()
                self.assertTrue(entered.wait(2))
                self.assertFalse(returned.wait(.08))
                cam = {"n": 7, "name": "test-camera", "bin": source}
                sibling_before = len(sibling_frames)
                if i == 0:
                    # Exercise the old order in a separate thread so this test can
                    # release it. NULL waits on the in-flight serialized query.
                    stopped = threading.Event()
                    def old_stop():
                        source.set_state(Gst.State.NULL)
                        stopped.set()
                    old = threading.Thread(target=old_stop, daemon=True)
                    old.start()
                    try:
                        self.assertFalse(stopped.wait(.25))
                    finally:
                        sink.send_event(Gst.Event.new_flush_start())
                    self.assertTrue(stopped.wait(2))
                    old.join()
                    ghost.unlink(sink)
                    sink.send_event(Gst.Event.new_flush_stop(False))
                    pipeline.remove(source)
                    continue
                retirement.begin(cam)
                retirement.begin(cam)  # same source may post several bus errors
                self.assertTrue(retirement.owns(source.get_by_name("tail")))
                deadline = time.monotonic() + 2
                while retirement.busy(cam) and time.monotonic() < deadline:
                    GLib.MainContext.default().iteration(False)
                    time.sleep(.005)
                self.assertFalse(retirement.busy(cam))
                self.assertTrue(returned.is_set())
                self.assertIsNone(source.get_parent())
                self.assertFalse(sink.is_linked())
                self.assertTrue(sibling_frames)
                time.sleep(.05)
                self.assertGreater(len(sibling_frames), sibling_before)
        finally:
            pipeline.set_state(Gst.State.NULL)

    def test_simultaneous_sources_flush_all_outputs_and_resume(self):
        Gst.init(None)
        pipeline = Gst.Pipeline.new(None)
        retirement = SourceTeardown(pipeline, self.fail_on_error)
        targets = {}
        for slot in (2, 7):
            for port in ("src", "fire", "scene"):
                sink = Gst.parse_bin_from_description(
                    "queue leaky=downstream max-size-buffers=4 ! fakesink name=out sync=false async=false", True)
                pipeline.add(sink)
                hits = threading.Event()
                def see_frame(pad, info, ready):
                    ready.set()
                    return Gst.PadProbeReturn.OK
                sink.get_by_name("out").get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, see_frame, hits)
                targets[(slot, port)] = (sink.get_static_pad("sink"), hits)
        pipeline.set_state(Gst.State.PLAYING)
        try:
            for cycle in range(3):
                cameras = []
                for slot in (2, 7):
                    source = Gst.parse_bin_from_description(
                        "videotestsrc is-live=true ! tee name=t t. ! queue name=mainout "
                        "t. ! queue name=fireout t. ! queue name=sceneout", False)
                    pipeline.add(source)
                    for port, elem in (("src","mainout"),("fire","fireout"),("scene","sceneout")):
                        pad = Gst.GhostPad.new(port, source.get_by_name(elem).get_static_pad("src"))
                        source.add_pad(pad)
                        sink, ready = targets[(slot,port)]
                        ready.clear()
                        self.assertEqual(pad.link(sink), Gst.PadLinkReturn.OK)
                    source.sync_state_with_parent()
                    cameras.append({"bin":source,"n":slot,"name":f"cam-{slot}"})
                for _, ready in targets.values():
                    self.assertTrue(ready.wait(2))
                for c in cameras:
                    retirement.begin(c)
                deadline = time.monotonic()+2
                while retirement.pending and time.monotonic()<deadline:
                    GLib.MainContext.default().iteration(False)
                    time.sleep(.005)
                self.assertFalse(retirement.pending)
                self.assertTrue(all(not pad.is_linked() for pad,_ in targets.values()))
        finally:
            pipeline.set_state(Gst.State.NULL)

    @staticmethod
    def fail_on_error(message):
        if "detached in" not in message:
            raise AssertionError(message)


if __name__ == "__main__":
    unittest.main()
