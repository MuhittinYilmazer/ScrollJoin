"""Synthetic tests of denoised arclength and the same-line control."""
import unittest

import numpy as np

from scrolljoin.progress import smooth_track, smooth_walk
from scrolljoin.raw_track import follow


class TestProgress(unittest.TestCase):
    def test_straight_and_reversed_walks(self):
        # Requested lengths do not affect the four-voxel output spacing.
        p = np.column_stack((np.full(273, 7.), np.arange(273) * 4.))
        batch = np.stack([p, p[::-1]])
        before = batch.copy()
        for length in (256, 1024):
            out, ok = smooth_walk(batch, length=length, return_mask=True)
            self.assertTrue(ok.all())
            np.testing.assert_allclose(out, batch[:, :length // 4 + 1], atol=1e-10)
        np.testing.assert_array_equal(before, batch)

    def test_denoising_restores_straight_progress(self):
        # Each step is four voxels. Oscillation makes the raw endpoint lag.
        i = np.arange(273)
        p = np.column_stack((0.6 * (i % 2), np.sqrt(16 - 0.6**2) * i))
        self.assertLess(p[256, 1], 1018)
        out = smooth_walk(p[None])[0]
        np.testing.assert_array_equal(p[0], out[0])
        self.assertAlmostEqual(out[-1, 1], 1024, delta=0.02)
        self.assertLessEqual(np.linalg.norm(np.diff(out, axis=0), axis=1).max(), 4 + 1e-10)

    def test_no_extrapolation_or_cross_row_effects(self):
        x = np.arange(273)
        folded = np.column_stack((np.zeros_like(x), 4 * (x % 2)))
        other = np.column_stack((x * 4, np.full_like(x, 8)))
        out, ok = smooth_walk([folded, other], return_mask=True)
        self.assertEqual(ok.tolist(), [False, True])
        np.testing.assert_array_equal(out[0], folded[:257])
        np.testing.assert_allclose(out[1], other[:257])

    def test_center_control_preserves_eligibility(self):
        i = np.arange(513)
        line = np.column_stack((2. * (i % 2), 2. * i))
        self.assertIsNone(smooth_track(line[:-1], 0, 1))
        result = smooth_track(line, 0, 1)
        np.testing.assert_allclose(result, follow(line, 0, 1, calibrated=True), atol=1e-10)
        np.testing.assert_allclose(result, smooth_track(line[::-1], 512, -1))
        self.assertIsNone(smooth_track(line, 0, -1))

    def test_padding_and_inputs(self):
        p = np.zeros((1, 273, 2))
        with self.assertRaises(ValueError):
            smooth_walk(p[:, :-1])
        with self.assertRaises(ValueError):
            smooth_walk(p, length=33)
        with self.assertRaises(ValueError):
            smooth_track(p[0], 1, 0)
        p[0, 268] = np.nan
        with self.assertRaises(ValueError):
            smooth_walk(p)
        # Samples beyond the declared padding are not accessed.
        self.assertEqual(smooth_walk(p, length=256).shape, (1, 65, 2))


if __name__ == '__main__':
    unittest.main()
