import unittest
from unittest.mock import patch

import numpy as np

from scrolljoin.raw_track import LENGTH, OFFSETS, METRICS, compare, follow, _summary


class RawTrackTest(unittest.TestCase):
    def test_arc_spacing_and_abstention(self):
        # The track bends, repeats a sample and has exactly the required span.
        line = np.array([[0., 0.], [0., 3.], [0., 3.], [LENGTH-3., 3.]])
        result = follow(line, 0, 1)
        self.assertEqual(len(result), len(OFFSETS))
        np.testing.assert_allclose(result[1], [1., 3.])
        np.testing.assert_allclose(result[-1], line[-1])
        np.testing.assert_allclose(follow(line, 3, -1), result[::-1])
        self.assertIsNone(follow(line, 1, 1))
        self.assertIsNone(follow(line, 0, -1))
        with self.assertRaises(ValueError):
            follow(line, 0, 0)

    def test_calibration_retains_original_zigzag(self):
        # A block of eight edges advances sixteen voxels along X.
        i = np.arange(513)
        line = np.column_stack([2.*(i % 2), 2.*i])
        line[1::8, 0] = 1.
        raw = follow(line, 0, 1)
        calibrated = follow(line, 0, 1, calibrated=True)
        self.assertLess(raw[-1, 1], LENGTH)
        np.testing.assert_allclose(calibrated[-1], line[-1])
        # Point 1 remains on the original third edge, outside the chord.
        self.assertGreater(calibrated[1, 0], 0.)
        self.assertAlmostEqual(calibrated[1, 0], calibrated[1, 1]-4.)
        self.assertIsNone(follow(line[:-1], 0, 1, calibrated=True))

    def test_abstentions_never_enter_pairs(self):
        valid = np.array([True, True, False, True])
        long = np.array([True, False, False, True])
        gate = np.array([False, True, True, True])
        raw = {k: np.ones(4, bool) for k in METRICS}
        ribbon = {k: np.array([False, True, True, True]) for k in METRICS}
        row = _summary(valid, long, gate, raw, ribbon)
        self.assertEqual(row['overall']['raw']['attempts'], 2)
        self.assertEqual(row['overall']['raw_on_gate']['attempts'], 1)
        self.assertEqual(row['overall']['within6'],
                         dict(both=1, raw_only=1, ribbon_only=0, neither=0))
        self.assertEqual(row['too_short']['gate']['landed'], 1)
        self.assertEqual(row['too_short']['raw']['attempts'], 0)
        self.assertEqual(sum(row['too_short']['within6'].values()), 0)

    def test_reversed_row_and_disconnected_continuation(self):
        line = np.column_stack([np.zeros(560), 2.*np.arange(560)])
        for lines, available in [([line[::-1]], 1), ([line[:380], line[380:]], 0)]:
            slab = [(8*z, lines, np.arange(len(lines))) for z in range(5)]
            with patch('scrolljoin.raw_track.intersect', return_value=[line]):
                row = compare(slab, [None])
            self.assertEqual(row['arc'], row['calibrated'])
            row = row['calibrated']
            self.assertEqual(row['eligible'], 1)
            self.assertEqual(row['long'], available)
            self.assertEqual(row['overall']['raw']['landed'], available)
            self.assertEqual(row['overall']['ribbon']['landed'], 1)


if __name__ == '__main__':
    unittest.main()
