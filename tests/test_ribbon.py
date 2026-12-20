"""All examples are synthetic. No scan downloads are needed."""
import unittest

import numpy as np
from scipy.spatial import cKDTree

from scrolljoin.ribbon import LENGTH, STEP, TraceField, _Section, review_gate


def slab():
    x = np.arange(0, 1200, 2)
    return [(100+8*i, [np.column_stack((np.full_like(x, 32), x))], [11]) for i in range(5)]


class TestRibbon(unittest.TestCase):
    def test_forward_and_reverse(self):
        field = TraceField(slab())
        for mode in ('center', 'flat', 'ribbon'):
            p, rev, support = field.grow([[32, 8]], [[32, 24]], mode)
            np.testing.assert_allclose(p[0, :, 0], 32)
            np.testing.assert_allclose(p[0, :, 1], 24+np.arange(0, LENGTH+1, STEP))
            self.assertLess(float(rev[0]), 1e-9)
            self.assertTrue(review_gate(rev, support)[0])

    def test_abstain_when_straight_but_unsupported(self):
        field = TraceField(slab())
        _, rev, support = field.grow([[160, 8]], [[160, 24]])
        self.assertLess(float(rev[0]), 1e-9)
        self.assertFalse(review_gate(rev, support)[0])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            TraceField(slab()[:3])
        field = TraceField(slab())
        with self.assertRaises(ValueError):
            field.grow([[0, 0]], [[0, 0]])
        with self.assertRaises(ValueError):
            field.grow([[0, 0]], [[np.nan, 8]])

    def test_close_neighbor_veto(self):
        # One connected folded line, opposite legs just four voxels apart.
        line = np.array([[0., 0.], [0., 1100.], [4., 1100.], [4., 32.]])
        ref = _Section([line])
        order = ref.seeds[:, None]+np.arange(0, LENGTH+1, STEP)
        path = ref.tree.data[order]
        center = cKDTree(ref.tree.data)
        self.assertTrue(ref.measure(path, center)[0, 0])
        # One step to the other leg defeats even a four-voxel distance check.
        path[0, 80, 0] += 4.
        hit, strict, veto, _ = ref.measure(path, center)[0]
        self.assertFalse(hit or strict)
        self.assertTrue(veto)

    def test_center_interruption_is_diagnostic_only(self):
        ref = _Section([np.array([[0., 0.], [0., 1100.]])])
        path = ref.tree.data[ref.seeds[:, None]+np.arange(0, LENGTH+1, STEP)]
        center = cKDTree(np.vstack([ref.tree.data[:300], ref.tree.data[360:]]))
        self.assertEqual(ref.measure(path, center)[0].tolist(), [True, True, False, True])


class TestRibbonChecks(unittest.TestCase):
    def test_progress_error_and_hidden_middle(self):
        from scrolljoin.ribbon_checks import _landing
        target = np.array([[[0., i*4.] for i in range(18)]])
        path = target.copy()
        path[0, 8:12, 0] += 12.
        end, covered = _landing(path, target)
        self.assertTrue(end[0])
        self.assertFalse(covered[0])
        short = target.copy()
        short[0, -2:] = short[0, -3]
        end, covered = _landing(short, target)
        self.assertFalse(end[0] or covered[0])

    def test_bracketed_interruption(self):
        from scrolljoin.ribbon_checks import _bracketed
        distances = np.array([[4, 7, 7, 7, 7, 7, 4],
                              [4, 7, 7, 7, 7, 7, 5],
                              [4, 7, 7, 6, 7, 7, 4]])
        self.assertEqual(_bracketed(distances).tolist(), [True, False, False])
