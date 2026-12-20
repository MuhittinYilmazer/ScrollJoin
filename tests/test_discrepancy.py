import unittest

import numpy as np

from scrolljoin.discrepancy import Windows, choose, windows
from scrolljoin.reference import Reference


class DiscrepancyTest(unittest.TestCase):
    def test_open_curve_and_competing_pass(self):
        observed = np.column_stack([np.zeros(60), 2.*np.arange(60)])
        ref = Reference([observed])
        w = windows([observed], ref)
        self.assertEqual(len(w.row), 26)
        self.assertFalse(w.distant.any())
        self.assertTrue((w.grade == 3).all())
        competing = Reference([observed, observed + [5., 0.]])
        self.assertTrue((windows([observed], competing).grade == 2).all())
        self.assertEqual(len(windows([observed], Reference([])).row), 0)

    def test_cross_turn_on_one_polyline(self):
        # Two nearby parallel passes of one long section. A machine trace
        # moves between them through an unexamined 17-sample interval.
        ref = Reference([np.array([[0., -400.], [0., 400.], [10., 400.], [10., -400.]])])
        line = np.column_stack([np.clip(np.arange(60)-24., 0., 10.), 2.*np.arange(60)-60.])
        w = windows([line], ref)
        hit = (w.pos == 20) & w.distant & (w.grade == 3)
        self.assertEqual(hit.sum(), 1)
        broken = Reference([np.array([[0., -400.], [0., 400.]]),
                            np.array([[10., -400.], [10., 400.]])])
        self.assertFalse(windows([line], broken).distant.any())

    def test_enrichment_respects_surviving_lengths(self):
        plane = (0, [np.zeros((60, 2))], np.array([25]))
        w = Windows(np.zeros(4, int), np.array([18, 19, 20, 23]),
                    np.array([True, False, True, True]), np.array([3, 3, 1, 3]))
        self.assertEqual(choose(plane, w, np.random.default_rng(1)), {0: 2})


if __name__ == '__main__':
    unittest.main()
