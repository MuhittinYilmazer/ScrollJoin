"""Synthetic CPU checks. No data, Villa source or pretrained model required."""

import math
import unittest

import numpy as np
from numpy.testing import assert_allclose

from repair import (
    HI,
    LO,
    NA,
    NR,
    RK,
    Correction,
    H,
    N,
    design,
    equations,
    fit_corrections,
    limit_slopes,
    polar,
)


def spiral_yx(turns, winding, dr=12.0):
    angle = np.asarray(turns) * (2 * math.pi)
    radius = (winding + np.asarray(turns)) * dr
    return np.column_stack([np.sin(angle) * radius, np.cos(angle) * radius])


class RadialCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(712)
        self.map = Correction(limit_slopes(self.rng.normal(size=N) * 10.0), 12.0)

    def test_monotonic_at_knots_and_intermediate_angles(self):
        angles = (np.arange(NA) + 0.37) / NA
        values = self.map.remap(angles[:, None], RK)
        slopes = np.diff(values, axis=1) / H
        self.assertGreaterEqual(slopes.min(), LO - 1e-12)
        self.assertLessEqual(slopes.max(), HI + 1e-12)
        assert_allclose(values[:, 0], 0.0)
        assert_allclose(values[:, -1], RK[-1])

    def test_inverse_and_periodicity(self):
        a = self.rng.random(50000)
        r = self.rng.random(len(a)) * 170.0
        y = self.map.remap(a, r)
        assert_allclose(self.map.remap(a, y, back=True), r, rtol=0, atol=1e-10)
        assert_allclose(self.map.remap(a + 2, r), y, rtol=0, atol=1e-10)
        assert_allclose(self.map.remap([0.0, 1.0], 30.0), self.map.remap(0.0, 30.0))
        assert_allclose(
            self.map.remap(0.0, RK, back=True), self.map.remap(1.0, RK, back=True)
        )

    def test_design_matches_deployed_mapping(self):
        turns = self.rng.random(1000)
        radii = self.rng.random(1000) * 155.0
        B = design(turns, radii)
        assert_allclose(
            B @ self.map.grid.ravel() + radii,
            self.map.remap(turns, radii),
            rtol=0,
            atol=1e-12,
        )

    def test_cartesian_round_trip_and_axis(self):
        points = self.rng.normal(size=(20, 30, 3)) * 500.0
        points[0, 0] = [3.0, 0.0, 0.0]
        points[0, 1] = [0.0, 0.0, 3000.0]
        pristine = points.copy()
        edited = self.map.apply_zyx(points)
        assert_allclose(points, pristine)
        assert_allclose(edited[0, :2], points[0, :2])
        assert_allclose(edited[..., 0], points[..., 0])
        assert_allclose(
            self.map.apply_zyx(edited, back=True), points, rtol=0, atol=1e-9
        )

    def test_seam_signed_pairs_and_disconnected_tracks(self):
        first = spiral_yx([0.98, 1.0, 1.02], 18)
        second = spiral_yx([-0.03, -0.01, 0.02, 0.03], 87)
        plus = spiral_yx([0.98, 1.01], np.array([53, 56]))
        pairs = np.stack([plus, plus[::-1]])
        _, _, eq = equations(
            np.vstack([first, second]), [3, 4], 12.0, pairs, [3.0, -3.0]
        )
        self.assertEqual(eq.A.shape, (5, N))
        assert_allclose(eq.y, 0.0, atol=1e-11)
        assert_allclose(eq.w, [1, 1, 1, 2, 2])

    def test_recovery_on_smooth_distortion(self):
        turns = np.linspace(0.94, 1.06, 64)
        offsets = 0.16 * np.cos(2 * np.pi * (turns - 1.0) / 0.12)
        tracks = [spiral_yx(turns, k + offsets) for k in range(24, 36)]
        yx = np.vstack(tracks)
        names = dict(fit_corrections(yx, [len(turns)] * len(tracks), 12.0))
        self.assertEqual(list(names), ["differences", "coupled"])
        points = np.column_stack([np.zeros(len(yx)), yx])
        edited = names["coupled"].apply_zyx(points)
        a, r = polar(edited[:, 1:], 12.0)
        errors = np.abs(r - a - np.rint(r - a))
        self.assertLess(errors.mean(), np.mean(np.abs(offsets)) * 0.5)
        nearest = dict(
            fit_corrections(yx, [len(turns)] * len(tracks), 12.0, coupled=False)
        )
        self.assertEqual(list(nearest), ["nearest"])

    def test_bad_inputs(self):
        bad = np.zeros((NA, NR))
        bad[0, 2] = -8
        with self.assertRaises(ValueError):
            Correction(bad, 12.0)
        with self.assertRaises(ValueError):
            Correction(np.zeros(N), 0.0)
        with self.assertRaises(ValueError):
            equations(np.zeros((5, 2)), [4], 12.0)
        with self.assertRaises(ValueError):
            equations(np.full((2, 2), np.nan), [2], 12.0)
        with self.assertRaises(ValueError):
            equations(np.zeros((3, 2)), [3], 12.0, np.zeros((2, 2, 2)), [1.0])


if __name__ == "__main__":
    unittest.main()
