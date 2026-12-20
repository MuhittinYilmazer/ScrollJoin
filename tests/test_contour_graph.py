"""Synthetic tests for the observed-start, center-plane comparison."""
import unittest

import numpy as np

from scrolljoin.contour_graph import FragmentGraph


def line(a, b, y=0):
    x = np.arange(a, b+1, 2)
    return np.column_stack((np.full_like(x, y), x))


class TestContourGraph(unittest.TestCase):
    def test_dense_trace_in_both_directions(self):
        graph = FragmentGraph([line(0, 1120)])
        path, ok, cost = graph.grow([[0, 0], [0, 1120]], [[0, 16], [0, 1104]])
        self.assertEqual(path.shape, (2, 257, 2))
        self.assertTrue(ok.all())
        self.assertTrue((cost == 0).all())
        np.testing.assert_allclose(path[:, :, 0], 0.)
        np.testing.assert_allclose(path[0, :, 1], np.arange(16, 1041, 4))
        np.testing.assert_allclose(path[1, :, 1], np.arange(1104, 79, -4))

    def test_cross_two_gaps_and_ignore_a_parallel_trace(self):
        tracks = [line(0, 100), line(140, 250)[::-1], line(286, 400), line(130, 450, y=24)]
        graph = FragmentGraph(tracks)
        path, ok, cost = graph.grow([[0, 44]], [[0, 60]], length=300)
        self.assertTrue(ok[0])
        self.assertGreater(cost[0], 0.)
        self.assertTrue(np.isfinite(cost[0]))
        np.testing.assert_allclose(path[0, :, 0], 0.)
        np.testing.assert_allclose(path[0, :, 1], np.arange(60, 361, 4))

    def test_shared_tip_uses_the_measured_chord(self):
        # One row starts at another's last sample. A chord identifies the row.
        graph = FragmentGraph([line(100, 260), line(0, 100)])
        path, ok, cost = graph.grow([[0, 84]], [[0, 100]], length=120)
        self.assertTrue(ok[0])
        self.assertGreater(cost[0], 0.)
        np.testing.assert_allclose(path[0, :, 1], np.arange(100, 221, 4))

    def test_ambiguity_and_exhaustion_abstain(self):
        for tracks in ([line(0, 200), line(0, 220)], [line(0, 40), line(160, 360)]):
            graph = FragmentGraph(tracks)
            path, ok, cost = graph.grow([[0, 0]], [[0, 16]], length=120)
            self.assertFalse(ok[0])
            self.assertTrue(np.isposinf(cost[0]))
            self.assertTrue(np.all(path == [0, 16]))

    def test_invalid_requests(self):
        graph = FragmentGraph([line(0, 100)])
        with self.assertRaises(ValueError):
            graph.grow([[0, 0]], [[0, 16]], length=5)
        with self.assertRaises(ValueError):
            graph.grow([0, 0], [0, 16])
        with self.assertRaises(ValueError):
            graph.grow([[0, 0]], [[np.nan, 16]])
        _, ok, _ = graph.grow([[1, 0]], [[0, 16]], length=40)
        self.assertFalse(ok[0])
