import unittest

import numpy as np

from scrolljoin.ribbon import TraceField
from scrolljoin.seed_stability import observed


class StabilityTest(unittest.TestCase):
    def test_direction_and_track_boundaries(self):
        # Even adjacent rows of a collinear broken track must not be joined.
        line = np.column_stack([np.zeros(40), np.arange(40)*2.])
        lines = [line[:20], line[20:]]
        field = TraceField([(8*z, lines, np.arange(2)) for z in range(5)])
        tip = np.array([[1., 33.], [1., 42.], [1., 44.], [7., 34.]])
        tail = tip - np.array([[0., 16.], [0., 16.], [0., -16.], [0., 16.]])
        t, p, valid = observed(field, lines, tip, tail)
        np.testing.assert_array_equal(valid, [True, False, True, False])
        np.testing.assert_allclose(t[valid]-p[valid], [[0., -16.], [0., 16.]])
        np.testing.assert_allclose(t[~valid], tail[~valid])
        np.testing.assert_allclose(p[~valid], tip[~valid])


if __name__ == '__main__':
    unittest.main()
