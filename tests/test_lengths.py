"""Length sensitivity checks on synthetic tracks only."""
import unittest
from unittest.mock import patch

import numpy as np

from scrolljoin.lengths import LENGTHS, _compare, _matched, _summarize
from scrolljoin.ribbon import _Section


class TestLengths(unittest.TestCase):
    def test_no_overlap_or_cross_component_extension(self):
        lines = [np.array([[y, 0.], [y, length]])
                 for y, length in [(0, 5000), (8, 2000), (16, 2100)]]
        # The short middle line has a valid 1024 seed but no 2048 seed.
        np.testing.assert_array_equal(_matched(_Section(lines)), [24, 2200, 7024])

    def test_fixed_seeds_and_distance_specific_padding(self):
        x = np.arange(0., 2300., 2.)
        line = np.column_stack([np.zeros_like(x), x])
        slab = [(8 * j, [line], [0]) for j in range(5)]
        with patch('scrolljoin.lengths.intersect', return_value=[line]):
            record = _compare(slab, [None])
        report = _summarize([record])
        self.assertEqual(report['requested'], 1)
        self.assertEqual(report['eligible'], 1)
        for length in LENGTHS:
            row = report['lengths'][str(length)]
            self.assertEqual(row['common_arc'], 1)
            self.assertEqual(row['smoothed_rows'], 1)
            for method in ('original', 'smoothed'):
                self.assertEqual(row[method]['strict'], 1)
                self.assertAlmostEqual(row[method]['median_signed_error'], 0)


if __name__ == '__main__':
    unittest.main()
