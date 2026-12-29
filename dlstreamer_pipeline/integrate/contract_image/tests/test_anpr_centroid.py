"""Exercise the native pre-OCR selector and the build-patched event worker on the same geometry."""
import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from test_anpr_confidence import B, events, pipeline
import numpy as np
import usecase_gates

UPPER = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.6), (0.2, 0.6)]
LOWER = [(0.2, 0.7), (0.8, 0.7), (0.8, 0.95), (0.2, 0.95)]
BOX = (40, 10, 160, 80)  # 200x100 frame: center (.5, .45), bottom center (.5, .80)
PLATE = (80, 72, 120, 78)


def binding(zones, scope='geometry'):
    return dict(app='anpr', use_case_id='plate', object_types=['vehicle'], scope=scope, geometry_ids=zones)


class AnprCentroidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if events is None:
            raise RuntimeError('The image worker dependencies are required for this test.')
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        src = Path(cls.tmp.name) / 'gate.c'
        src.write_text('''#include "plate_zones.h"
static PlateZones gate;
void *init(void) { plate_zones_init(&gate); return &gate; }
int cplate_set_zones(PlateZones *g, const PlateVertex *v, int size) { return plate_zones_replace(g, v, size); }
int accepts(int x1, int y1, int x2, int y2, int w, int h) { return plate_zone_accepts(&gate,x1,y1,x2,y2,w,h); }
''')
        so = src.with_suffix('.so')
        subprocess.run(['cc', '-shared', '-fPIC', '-Wall', '-Werror', '-pthread', '-I', str(B.parent/'gatesc'),
                        str(src), '-o', str(so)], check=True)
        cls.native = ctypes.CDLL(str(so))
        cls.native.init.restype = ctypes.c_void_p
        cls.selector = cls.native.init()

    def configure(self, bindings):
        self.p = pipeline(None)
        self.p.zones = {name: {'id': name, 'poly': points} for name, points in [('upper', UPPER), ('lower', LOWER)]}
        self.p.bindings = bindings
        config = dict(bindings=bindings, geometry={'zones': list(self.p.zones.values())})
        cam = {'plate_selector': self.selector, 'config': {'analytics': {'v8_events': {'v8': config}}}}
        usecase_gates.configure_plate_zones(self.native, cam)

    def check_read(self, eligible, width=200, height=100, box=BOX, plate_bbox=PLATE):
        self.assertEqual(bool(self.native.accepts(*box, width, height)), eligible)
        track = dict(confirmed=True, box=box, plate_attempts={}, plate_outcomes=set(), plates={}, id='p', track_id='1')
        self.p.tracks = {('vehicle', '1'): track}
        self.p.presences = {}
        self.p.policy.observe_plate = Mock()
        self.p._plate_candidate_ready = lambda attempt, previous, now: attempt['candidates'][-1]
        detection = SimpleNamespace(model_name='license_plate', parent_id=1, bbox=plate_bbox, confidence=.95,
                                    metadata={'ocr_text': 'TS07GC6481'})
        self.p._plates(SimpleNamespace(frame=np.zeros((height,width,3),np.uint8), detections=[detection]), 10, 'frame')
        self.assertEqual(bool(track['plate_attempts']), eligible)
        self.assertEqual([e['event_type'] for e in self.p.sent], ['plate_read'] if eligible else [])

    def test_centroid_in_and_plate_and_bottom_out(self):
        self.configure([binding(['upper'])])
        self.check_read(True)
        self.assertEqual(self.p.sent[0]['zone_id'], 'upper')

    def test_bottom_and_plate_in_but_centroid_out(self):
        self.configure([binding(['lower'])])
        self.check_read(False)

    def test_multizone_fullframe_and_live_reconfiguration(self):
        for ids, scope, eligible in [(['lower', 'upper'], 'geometry', True), (['lower'], 'geometry', False),
                                     ([], 'full_frame', True), ([], 'geometry', False)]:
            with self.subTest(ids=ids, scope=scope):
                self.configure([binding(ids, scope)])
                self.check_read(eligible)
        self.configure([])
        self.check_read(False)

    def test_resolution_and_horizontal_center(self):
        self.configure([binding(['upper'])])
        self.check_read(True, 400, 200, (80, 20, 320, 160), (160, 144, 240, 156))
        self.configure([binding(['upper'])])
        self.check_read(False, box=(0, 10, 60, 80), plate_bbox=(43, 40, 55, 46))

    def test_presence_owner_keeps_footpoint(self):
        presence = dict(binding(['lower']), app='vehicle_presence', use_case_id='presence')
        self.configure([binding(['upper']), presence])
        self.assertEqual(self.p._owner('vehicle', {'lower'}, BOX, 200, 100), presence)
        self.configure([binding(['upper'])])
        self.assertEqual(self.p._owner('vehicle', {'lower'}, BOX, 200, 100)['app'], 'anpr')


if __name__ == '__main__':
    unittest.main()
