"""Close one camera without blocking the GLib thread shared by all inputs."""
import threading
import time

from gi.repository import GLib, Gst


class SourceTeardown:
    def __init__(self, pipeline, log):
        self.pipeline = pipeline
        self.log = log
        self.pending = {}  # slot -> source bin; accessed only on the GLib thread

    def busy(self, cam):
        return cam["n"] in self.pending

    def owns(self, element):
        return any(element == source or element.has_as_ancestor(source)
                   for source in self.pending.values())

    def begin(self, cam):
        source = cam["bin"]
        if source is None:
            return
        slot, name = cam["n"], cam["name"]
        self.pending[slot] = source
        cam["bin"] = cam["sink"] = cam["fsink"] = None
        cam.pop("ssink", None)
        # Capture the main, fire and optional scene peers before the slot can be reused.
        peers = [(pad, pad.get_peer()) for pad in source.srcpads if pad.is_linked()]
        started = time.monotonic()
        delay = 1

        def retry(action, reason):
            nonlocal delay
            self.log(f"{name}: {reason}; retrying teardown of slot {slot} in {delay}s")
            GLib.timeout_add_seconds(delay, action)
            delay = min(30, delay * 2)

        def finish():
            if source.get_parent() == self.pipeline and not self.pipeline.remove(source):
                retry(finish, "could not detach stopped source")
                return False
            del self.pending[slot]
            self.log(f"{name}: camera source detached in {time.monotonic() - started:.3f}s")
            return False

        def stop():
            try:
                # A queued serialized query can wait for downstream inference. NULL
                # first would join that streaming thread before anything unblocks it.
                for _, sink in peers:
                    sink.send_event(Gst.Event.new_flush_start())
                if source.set_state(Gst.State.NULL) == Gst.StateChangeReturn.FAILURE:
                    raise RuntimeError("source failed to enter NULL")
                for pad, sink in peers:
                    if pad.get_peer() == sink and not pad.unlink(sink):
                        raise RuntimeError("camera pad could not be unlinked")
                # The next stream uses the same sinks and the same pipeline clock.
                for _, sink in peers:
                    sink.send_event(Gst.Event.new_flush_stop(False))
            except Exception as exc:
                GLib.idle_add(retry, start_worker, f"camera teardown failed ({exc})")
                return
            GLib.idle_add(finish)

        def start_worker():
            threading.Thread(target=stop, daemon=True, name=f"source-stop-{slot}").start()
            return False

        start_worker()
