"""Synthetic geometry for the five-plane flow. No scans or reference meshes."""
import unittest

import numpy as np

from scrolljoin.flow import flow
from scrolljoin.progress import smooth_walk
from scrolljoin.ribbon import TraceField


def gap_field():
    x = np.arange(0., 400., 2.)
    target = np.column_stack((np.zeros_like(x), x))
    # At x=80..198 every plane loses the target. A different parallel
    # layer remains visible eight voxels away throughout the gap.
    lines = [target[:40], target[100:], target + [8., 0.]]
    return TraceField([(8 * i, lines, [0, 1, 2]) for i in range(5)])


class TestFlow(unittest.TestCase):
    def test_parallel_layer_at_gap(self):
        field = gap_field()
        tip = np.array([[0., 24.], [0., 280.]])
        tail = np.array([[0., 8.], [0., 296.]])
        out = flow(field, tail, tip, 256)
        self.assertEqual(out.shape, (2, 65, 2))
        np.testing.assert_array_equal(out[:, 0], tip)
        np.testing.assert_allclose(out[:, :, 0], 0., atol=.1)
        np.testing.assert_allclose(out[:, -1], tip[::-1], atol=.1)
        # The original walk is drawn onto the continuous line. Both
        # methods get identical smoothing and extra travel.
        raw, _ = field._walk(tail, tip, 'ribbon', length=320)
        before = smooth_walk(raw, 256)
        self.assertTrue((before[:, :, 0].max(axis=1) > 7.).all())

    def test_depth_varying_tilt(self):
        x = np.arange(0., 1200., 2.)
        planes = []
        for i in range(5):
            y = (i - 2) * (1.5 + .002 * x)
            line = np.column_stack((y, x))
            lines = [line] if i != 2 else [line[:100], line[400:]]
            planes.append((8 * i, lines, list(range(len(lines)))))
        result = flow(TraceField(planes), [[0., 8.]], [[0., 24.]])
        self.assertEqual(result.shape, (1, 257, 2))
        np.testing.assert_allclose(result[0, :, 0], 0., atol=.1)
        np.testing.assert_allclose(result[0, :, 1], 24. + 4 * np.arange(257), atol=.1)

    def test_invalid_chord_and_length(self):
        field = gap_field()
        for tip in ([[0., 8.]], [[np.nan, 24.]], [[0., 24., 0.]]):
            with self.assertRaises(ValueError):
                flow(field, [[0., 8.]], tip)
        for length in (0, -4, 257, 8.5):
            with self.assertRaises(ValueError):
                flow(field, [[0., 8.]], [[0., 24.]], length)
