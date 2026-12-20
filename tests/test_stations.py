"""Synthetic checks for distance at retained track vertices."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scrolljoin.crossing_check import _bracket, _indices
from scrolljoin.crossing_index import _layout
from scrolljoin.ribbon import _Section
from scrolljoin.station_check import _anchors, _interpolate, _paths, _project, _station_rules
from scrolljoin.stations import vertex_stations


class TestStations(unittest.TestCase):
    def test_invariance_and_original_input(self):
        p = np.array([[0, 0], [0, 2], [2, 4], [2, 6], [2, 8], [4, 10]], dtype=np.uint16)
        before = p.copy()
        xyz = np.column_stack([p + 500, np.full(len(p), 32)])
        for method in ('raw', 'sliding29', 'guide', 'projected'):
            s = vertex_stations(p, method=method)
            self.assertEqual(len(p), len(s))
            self.assertEqual(s[0], 0.)
            self.assertTrue(np.all(np.diff(s) > 0))
            other = vertex_stations(xyz[::-1], method=method)
            np.testing.assert_allclose(other, s[-1] - s[::-1], atol=1e-9)
        np.testing.assert_array_equal(before, p)

    def test_empty_single_and_invalid(self):
        self.assertEqual(len(vertex_stations(np.empty((0, 3)))), 0)
        np.testing.assert_array_equal(vertex_stations([[3., 5.]]), [0.])
        for p in ([1, 2], [[0]], [[1, 1], [1, 1]], [[1, 2], [1, np.inf]]):
            with self.assertRaises(ValueError):
                vertex_stations(p)
        with self.assertRaises(ValueError):
            vertex_stations([[0, 1]], method='other')

    def test_relative_drift_and_scale_cancellation(self):
        x = np.arange(513) * 2
        # Identical progress per step, extra transverse jitter in the first half.
        y = (x < 512) * (x % 4)
        p = np.column_stack([x, y])
        rules = _station_rules(p.astype(float))
        errors = _interpolate(x, {**rules, 'scaled': .95*rules['raw']})
        self.assertGreater(errors['raw'][0], 60.)
        self.assertLess(errors['projected'][0], .2)
        self.assertAlmostEqual(errors['scaled'][0], errors['raw'][0])
        self.assertLess(errors['projected'][1], .2)

    def test_real_bend_can_be_shortened(self):
        x = np.arange(513) * 2
        p = np.column_stack((np.minimum(x, 512), np.maximum(0, x-512)))
        self.assertEqual(vertex_stations(p, method='raw')[-1], 1024.)
        self.assertLess(vertex_stations(p)[-1], 1020.)
        paths = _paths(p, _station_rules(p.astype(float)), 1024)
        self.assertTrue(paths['projected'][1])
        np.testing.assert_array_equal(paths['projected'][0], p[::2])

    def test_brackets_exclude_ends_and_other_mesh_components(self):
        x = np.arange(1101)
        p = np.column_stack([x, np.zeros_like(x)]).astype(float)
        sec = _Section([p, p + [0., 4.]])
        good = np.arange(24, 1090, 2)
        target = _anchors(sec, 24, p[good])
        np.testing.assert_array_equal(target, np.arange(0, 1025, 2))
        switched = p[good].copy()
        switched[80:, 1] = 4
        self.assertIsNone(_anchors(sec, 24, switched))
        d, u = _project(sec, np.array([[35.25, .5]]))
        self.assertEqual(d[0], .5)
        self.assertEqual(u[0], 35.25)
        rules = _station_rules(p[good])
        ids = [40, 60, 120]
        target[:20] = 99
        target[260:] = 1400
        scores = _bracket(p[good], target, ids, rules, None)
        for worst, rms in scores.values():
            self.assertLess(worst, 1e-9)
            self.assertLess(rms, 1e-9)
        self.assertIsNone(_bracket(p[good], target, [8, 9], rules, None))

    def test_partial_zip_and_crossing_validation(self):
        buffer = io.BytesIO()
        data = dict(source_ids=np.arange(20000, dtype='<u8'), offsets=np.arange(20001),
                    self_local=np.array([0, 1, 2]), partners=np.array([1, 2, 3]),
                    positions=np.array([0., 2., 4.]))
        np.savez(buffer, **data)
        archive = buffer.getvalue()

        class Reader:
            def read(self, folder, name, span):
                return archive[slice(*span)]

        layout = _layout(Reader(), 'example', len(archive))
        for key, (offset, n, dtype) in layout.items():
            np.testing.assert_array_equal(np.frombuffer(archive, dtype, n, offset), data[key])
        with TemporaryDirectory() as dirname:
            f = Path(dirname) / 'index.npz'
            line = np.array([[0, 0], [0, 2], [0, 4]])
            np.savez(f, first=4, offsets=[0, 2], local=[0, 2], positions=[0., 4.])
            idx = _indices(f, [line], [4], {'all': []})
            np.testing.assert_array_equal(idx[0], [0, 2])
            with self.assertRaises(ValueError):
                _indices(f, [line*2], [4], {'all': []})


if __name__ == '__main__':
    unittest.main()
