"""Guarded selection, historical reproduction and artificial-cut accounting."""
import unittest

import numpy as np

from scrolljoin.benchmark import recovery
from scrolljoin.core import Plane, audit, candidates


def straight(start, end, y=0, step=2):
    x = np.arange(start, end + 1, step)
    return np.stack((np.full_like(x, y), x), axis=1)


def plane(z, *lines):
    return z, list(lines), np.arange(len(lines))


def supported(center, neighbors, **options):
    slab = [plane(z, *neighbors) for z in (0, 8, 24, 32)]
    slab.insert(2, plane(16, *center))
    return sum(all(near) for _, near, _ in audit(slab, **options))


class FailureModes(unittest.TestCase):
    def test_competing_sheets_abstain(self):
        # The two center fragments terminate on different parallel sheets.
        center = [straight(0, 60), straight(90, 150, 4)]
        neighbors = [straight(0, 150), straight(0, 150, 4)]
        self.assertEqual(supported(center, neighbors, legacy=True), 1)
        self.assertEqual(supported(center, neighbors), 0)

    def test_unequal_support_still_ambiguous(self):
        # One trace is strictly closer, yet both could explain the full corridor.
        center = [straight(0, 60), straight(90, 150)]
        neighbors = [straight(0, 150), straight(0, 150, 4)]
        for order in (neighbors, neighbors[::-1]):
            self.assertEqual(supported(center, order), 0)

    def test_partial_competitor_at_anchor(self):
        center = [straight(0, 60), straight(90, 150)]
        # The second trace only reaches the far anchor at x=100.
        neighbors = [straight(0, 150, 3), straight(100, 150)]
        self.assertEqual(supported(center, neighbors, legacy=True), 1)
        self.assertEqual(supported(center, neighbors), 0)

    def test_witness_cannot_hide_detour(self):
        # A U-shaped detour exits the tube between two nearest samples.
        p = candidates([straight(0, 60), straight(100, 160)])[0]
        detour = np.array([[2, 78], [4, 78], [6, 78], [8, 78],
                           [8, 80], [6, 80], [4, 80], [2, 80]])
        path = np.vstack([straight(0, 78), detour, straight(80, 160)])
        self.assertLess(Plane([path]).witness(p, legacy=True).error, 1)
        self.assertIsNone(Plane([path]).witness(p))

    def test_tie_does_not_depend_on_row_orientation(self):
        p = candidates([straight(0, 60), straight(100, 160)])[0]
        # Two terminal samples are equidistant from the last anchor.
        path = straight(50, 110)
        path[1:26:2, 0] = 2
        path[-1, 0] = 2
        self.assertEqual(bool(Plane([path]).witness(p)),
                         bool(Plane([path[::-1]]).witness(p)))

    def test_crossing_suggestions_do_not_coexist(self):
        # The two proposed paths cross each other in an unobserved region.
        a, b = straight(0, 60, 80), straight(100, 160, 80)
        x = straight(0, 160, 80)
        center = [a, b, a[:, ::-1], b[:, ::-1]]
        neighbors = [x, x[:, ::-1]]
        self.assertEqual(supported(center, neighbors, legacy=True), 2)
        self.assertEqual(supported(center, neighbors), 0)

    def test_reserved_outer_measure_is_unchanged(self):
        center = [straight(0, 60), straight(90, 150)]
        path = straight(0, 150)
        slab = [plane(0, path, path), plane(8, path), plane(16, *center),
                plane(24, path), plane(32, path, path)]
        _, near, outer = audit(slab)[0]
        self.assertTrue(all(near))
        self.assertTrue(all(outer))
        self.assertEqual(outer, audit(slab, legacy=True)[0][2])

    def test_distractor_is_failed_recovery(self):
        # A labeled left tip is linked to a natural tip. Its actual mate survives.
        intact = straight(250, 480)
        intact[:, 0] = np.clip(intact[:, 1] - 338, 0, 18)
        mid = plane(8, intact, straight(358, 480))
        three = [plane(0, straight(250, 480)), mid, plane(16, straight(250, 480))]
        stats = recovery(three, 1, 18)
        self.assertEqual(stats['pairs'], 1)
        strict = stats['both']
        self.assertEqual((strict['attempted'], strict['exact'], strict['failed']), (1, 0, 1))
        old = recovery(three, 1, 18, legacy=True)['both']
        self.assertEqual(old, dict(n=0, exact=0, unscored=1, orphan_tips_used=0))

    def test_four_voxel_grid_and_mask_phase(self):
        for offset in range(4):
            line = straight(offset, 550, step=4)
            for order in (line, line[::-1]):
                planes = [plane(z, order) for z in (0, 8, 16)]
                for width in (18, 36):
                    with self.subTest(offset=offset, width=width):
                        stats = recovery(planes, 1, width, grid_step=4)
                        self.assertEqual(stats['pairs'], 1)
                        self.assertEqual(stats['both']['exact'], 1)
                        self.assertEqual(stats['both']['attempted'], 1)
                        self.assertEqual(stats['both']['failed'], 0)
        with self.assertRaises(ValueError):
            recovery(planes, 1, 18, grid_step=3)

    def test_grid_does_not_allow_discontinuous_witness(self):
        center = [straight(0, 60, step=4), straight(92, 148, step=4)]
        continuous = straight(0, 148, step=4)
        self.assertEqual(supported(center, [continuous], grid_step=4), 1)
        broken = np.delete(continuous, 19, axis=0)
        self.assertEqual(supported(center, [broken], grid_step=4), 0)


if __name__ == '__main__':
    unittest.main()
