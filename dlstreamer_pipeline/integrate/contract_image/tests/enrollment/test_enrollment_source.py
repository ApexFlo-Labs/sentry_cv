from pathlib import Path
from shutil import copyfile
from threading import Event

import pytest

from enrollment import __main__ as enrollment


@pytest.fixture
def gst():
    gi = pytest.importorskip("gi")
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init([])
    return Gst


def element(gst, factory):
    result = gst.ElementFactory.make(factory)
    if result is None:
        pytest.skip(f"GStreamer element unavailable: {factory}")
    return result


def test_packaged_live_source_policy(gst, monkeypatch, tmp_path):
    root = tmp_path / "home" / "chandana_optimization"
    integrate = root / "integrate"
    integrate.mkdir(parents=True)
    copyfile(Path(enrollment.__file__).resolve().parents[1] / "contract_glue.py",
             integrate / "contract_glue.py")
    monkeypatch.setenv("DLS_INTEGRATE_ROOT", str(root))
    glue_path, gates_path = enrollment._live_gst_paths()
    assert gates_path == integrate / "gatesc" / "cgates.so"
    setup = enrollment._load_source_setup(glue_path)

    decoder = element(gst, "uridecodebin")
    decoder.connect("source-setup", setup)
    rtsp = element(gst, "rtspsrc")
    decoder.emit("source-setup", rtsp)
    assert set(rtsp.get_property("protocols").value_nicks) - {"unknown"} == {"tcp"}
    assert int(rtsp.get_property("tls-validation-flags")) == 0
    for media in ("video", "audio", "application"):
        caps = gst.Caps.from_string(f"application/x-rtp,media=(string){media}")
        assert rtsp.emit("select-stream", 0, caps) == (media == "video")

    http = element(gst, "souphttpsrc")
    decoder.emit("source-setup", http)
    assert http.get_property("ssl-strict") is False
    decoder.emit("source-setup", element(gst, "filesrc"))


@pytest.mark.parametrize("uri", ["https://example.invalid/camera", "tcp://127.0.0.1:1234"])
def test_decoder_repairs_missing_pts_before_videorate(gst, monkeypatch, uri):
    _, gates_path = enrollment._live_gst_paths()
    if not gates_path.is_file():
        pytest.skip(f"Build the live cgates.so or point DLS_INTEGRATE_ROOT at its image layout: {gates_path}")
    for factory in ("appsrc", "identity", "videorate", "appsink"):
        element(gst, factory)

    # Keep the production source setup and rate stages, but drive system-memory
    # frames directly through an identity in place of the VA postprocessor.
    parse_launch = gst.parse_launch

    def launch(description):
        assert description == enrollment.PIPELINE.format(
            source=("tcpclientsrc name=src timeout=30 ! tsdemux ! decodebin3"
                    if uri.startswith("tcp:") else "uridecodebin name=src"), fps=8
        )
        source_description, _ = description.split(" ! vapostproc", 1)
        pipe = parse_launch(
            "appsrc name=feed is-live=true format=time "
            "caps=video/x-raw,format=BGRx,width=2,height=2,framerate=8/1 "
            "! identity name=srcpp ! videorate name=rate ! video/x-raw,framerate=8/1 "
            "! appsink name=sink sync=false max-buffers=2 drop=true"
        )
        source = parse_launch(source_description.split(" ! ", 1)[0])
        real_set_state = pipe.set_state

        def set_state(state):
            if state == gst.State.PLAYING:
                if uri.startswith("tcp:"):
                    assert source.get_property("host") == "127.0.0.1"
                    assert source.get_property("port") == 1234
                else:
                    assert source.get_property("uri") == uri
                    http = element(gst, "souphttpsrc")
                    source.emit("source-setup", http)
                    assert http.get_property("ssl-strict") is False
            return real_set_state(state)

        real_get_by_name = pipe.get_by_name
        pipe.get_by_name = lambda name: source if name == "src" else real_get_by_name(name)
        pipe.set_state = set_state
        pipes.append(pipe)
        return pipe

    pipes = []
    monkeypatch.setattr(gst, "parse_launch", launch)
    monkeypatch.setattr(enrollment, "_sample_to_bgr", lambda sample: sample.get_buffer().pts)
    monkeypatch.setattr(enrollment, "PULL_TIMEOUT", 0.1)
    frames = enrollment.gst_frames(uri, 8)
    try:
        assert next(frames) is None
        pipe = pipes[0]
        feed = pipe.get_by_name("feed")
        before_repair, before_rate = [], []
        reached_rate = Event()

        def observe(_pad, info, timestamps):
            timestamps.append(info.get_buffer().pts)
            if timestamps is before_rate and len(timestamps) == 3:
                reached_rate.set()
            return gst.PadProbeReturn.OK

        pipe.get_by_name("srcpp").get_static_pad("sink").add_probe(
            gst.PadProbeType.BUFFER, observe, before_repair
        )
        pipe.get_by_name("rate").get_static_pad("sink").add_probe(
            gst.PadProbeType.BUFFER, observe, before_rate
        )
        # appsrc supplies zero for a missing first timestamp, so prime it with a valid frame.
        for pts in (0, gst.CLOCK_TIME_NONE, gst.SECOND):
            buf = gst.Buffer.new_allocate(None, 16, None)
            buf.pts = pts
            assert feed.emit("push-buffer", buf) == gst.FlowReturn.OK
        assert reached_rate.wait(2)
        output = next(frames)
        assert output not in (None, gst.CLOCK_TIME_NONE)
        assert before_repair == [0, gst.CLOCK_TIME_NONE, gst.SECOND]
        assert 0 < before_rate[1] < gst.SECOND
        assert (before_rate[0], before_rate[2]) == (0, gst.SECOND)
    finally:
        frames.close()
