"""Local integration checks. All media are synthetic and temporary."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'skills' / 'trackmini' / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from delivery import FF, can_flatten, check_time, probe, raw, unchanged
from landing import marked_segments


class Checks(unittest.TestCase):
    def test_yuv_outside_alpha(self):
        mask = np.zeros((4, 4), bool)
        mask[1, 0] = True
        frame = np.zeros(24, np.uint8)
        for i in range(24):
            test = frame.copy()
            test[i] = 1
            self.assertEqual(unchanged(frame, test, mask), i in (4, 16, 20))
        self.assertTrue(unchanged(frame, frame, mask))

    def test_hops_in_camera_space(self):
        mats = np.tile(np.eye(3), (12, 1, 1))
        mats[:, 0, 2] = np.arange(12)
        opts = dict(hops=[dict(apex=[4, 8, 1], land=[6, 12, 3])], roll=[[9, 17, 3]])
        hop, roll = marked_segments(opts, [2, 3], 2, mats, 0, (20, 10))
        np.testing.assert_allclose(hop[2][::16], [[2, 3], [4, 1], [6, 3]])
        np.testing.assert_allclose(roll[2][[0, -1]], [[6, 3], [8, 3]])
        opts['roll'] = [[6, 12, 3]]
        with self.assertRaises(ValueError):
            marked_segments(opts, [2,3], 2, mats, 0, (20, 10))


class Render(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.video = cls.root/'source.mp4'
        rng = np.random.default_rng(10)
        frame = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        subprocess.run([FF, '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                        '-s', '320x240', '-r', '24', '-i', '-', '-f', 'lavfi', '-i',
                        'sine=frequency=440:duration=1', '-c:a', 'aac', '-c:v', 'libx264',
                        '-vf', 'scale=out_color_matrix=bt709:out_range=tv,setsar=1,setparams=color_primaries=bt709:color_trc=bt709',
                        '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_range', 'tv',
                        '-color_primaries', 'bt709', '-color_trc', 'bt709', str(cls.video)],
                       input=frame.tobytes()*24, check=True)
        cls.marks = dict(start=3, tee=[140,200], pin=[180,100],
                         anchors=[[5,145,120],[7,155,50],[11,175,110]],
                         club=dict(frames=[[0,10,10],[2,150,200]]))
        cls.bounce = dict(hops=[dict(apex=[13,180,80],land=[15,188,106]),
                               dict(apex=[16,190,100],land=[17,193,105])],
                         roll=[[20,200,104],[23,204,104]])

    def render(self, name, config):
        marks = self.root/'marks.json'
        marks.write_text(json.dumps(config))
        out = self.root/name
        subprocess.run(['sh', str(SCRIPTS/'render.sh'), str(self.video), str(out),
                        '--ball-only', '--config', str(marks)], check=True,
                       env=dict(os.environ, TRACKMINI_PYTHON=sys.executable), stdout=subprocess.PIPE)
        check_time(probe(self.video), probe(out))
        return out, json.loads(Path(str(out)+'.track.json').read_text())

    def test_small_preflight(self):
        jpg = self.root/'review.jpg'
        result = json.loads(subprocess.check_output([
            sys.executable, str(SCRIPTS/'inspect_clip.py'), str(self.video),
            '--start','3','--landing','11','--sheet',str(jpg)]))
        self.assertTrue(result['sdr_eligible'])
        self.assertEqual(result['frames'],24)
        self.assertIn(11, result['sample_frames'])
        self.assertLessEqual(len(result['sample_frames']),12)
        self.assertGreater(jpg.stat().st_size,0)

    def test_sdr_and_two_hops(self):
        _, report = self.render('verified.mp4', dict(self.marks, bounce=self.bounce, lock_marks=True))
        self.assertTrue(report['lock_marks'])
        np.testing.assert_allclose(report['frames'][4]['xy'], [155,50], atol=.05)
        self.assertEqual(report['delivery']['frames_checked'], 24)
        self.assertEqual(report['delivery']['outside_mask_differences'], 0)
        self.assertEqual(report['bounce']['source'], 'marked_interpolation')
        self.assertEqual({v['phase'] for v in report['bounce']['frames']},
                         {'bounce_1','bounce_2','roll'})

    def test_no_club_or_implicit_bounce(self):
        layer, report = self.render('layer.mov', self.marks)
        self.assertNotIn('bounce', report)
        with raw(layer, True) as pipe:
            alpha = np.frombuffer(pipe.read(), np.uint8).reshape(24,240,320)
        self.assertFalse(alpha[:4].any())
        self.assertTrue(alpha[4:].any())
        np.testing.assert_array_equal(alpha[11], alpha[-1])

    def test_simulation(self):
        cfg = dict(self.marks, anchors=[], completion=dict(
            landing_frame=15, landing=[200,110], apex_height=80))
        _, report = self.render('simulation.mov', cfg)
        self.assertEqual(report['shape'], 'SIMULATION')
        self.assertEqual(report['frames'][-1]['source'], 'simulation')

    def test_unsupported_color_and_retiming(self):
        info, times = probe(self.video)
        self.assertTrue(can_flatten(info))
        for change in (dict(pix_fmt='yuv420p10le'), dict(color_transfer='arib-std-b67'),
                       dict(color_primaries=None),dict(color_range='pc'),
                       dict(side_data_list=[{'side_data_type':'DOVI configuration record'}])):
            self.assertFalse(can_flatten(dict(info, **change)))
        with self.assertRaises(RuntimeError):
            check_time((info,times), (info,times[:-1]+[times[-1]+1]))


if __name__ == '__main__':
    unittest.main()
