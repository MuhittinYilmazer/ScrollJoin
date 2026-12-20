"""Synthetic tests for natural-end selection and fixed-count flow ranking."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


from scrolljoin import natural


def _slab(track):
    return [(z, [track.copy()], np.array([i]))
            for i, z in enumerate((0, 8, 16, 24, 32))]


def _reference(length=1400):
    x = np.arange(length + 1, dtype=float)
    return np.column_stack((np.zeros_like(x), x))


def _track(y=1.0):
    x = np.arange(0., 18., 2.)
    return np.column_stack((np.full_like(x, y), x))


class TestNatural(unittest.TestCase):
    def test_duplicate_patch_lines_emit_one_endpoint(self):
        line = _reference()
        patches = [SimpleNamespace(name='first'), SimpleNamespace(name='second')]
        with patch.object(natural, 'intersect', return_value=[line]):
            starts = natural.collect(_slab(_track()), patches)

        self.assertEqual(starts.coverage['natural_endpoints'], 2)
        self.assertEqual(starts.coverage['eligible'], 1)
        self.assertEqual(starts.coverage['unique_reference_lines'], 1)
        self.assertEqual(starts.endpoint_id.tolist(), [[0, 1]])
        np.testing.assert_allclose(starts.tail, [[1., 0.]])
        np.testing.assert_allclose(starts.tip, [[1., 16.]])
        np.testing.assert_allclose(starts.target[0, [0, -1]], [[0., 16.], [0., 1040.]])

    def test_short_tracks_remain_in_denominator_without_seed_chord(self):
        short = _track()[:8]
        with patch.object(natural, 'intersect', return_value=[_reference()]):
            starts = natural.collect(_slab(short), [SimpleNamespace(name='mesh')])
        self.assertEqual(starts.coverage['natural_endpoints'], 2)
        self.assertEqual(starts.coverage['eight_sample_seed'], 0)
        self.assertEqual(starts.coverage['eligible'], 0)

    def test_reversed_reference_is_oriented_outward(self):
        line = _reference()[::-1]
        with patch.object(natural, 'intersect', return_value=[line]):
            starts = natural.collect(_slab(_track()), [SimpleNamespace(name='reverse')])

        self.assertEqual(starts.coverage['eligible'], 1)
        self.assertEqual(int(starts.reference_sign[0]), -1)
        self.assertGreater(starts.target[0, -1, 1], starts.tip[0, 1])
        self.assertAlmostEqual(starts.target[0, -1, 1], 1040.)

    def test_incoming_chord_rejects_switch_to_nearer_layer(self):
        x = np.arange(1401, dtype=float)
        first_y = np.where(x < 16., (16. - x) / 20., 0.)
        second_y = np.where(x <= 16., x / 40., 0.4)
        first = np.column_stack((first_y, x))
        second = np.column_stack((second_y, x))
        with patch.object(natural, 'intersect', return_value=[first, second]):
            starts = natural.collect(_slab(_track(y=0.0)), [SimpleNamespace(name='layers')])

        # The endpoint chooses the first line, but the previous samples are
        # nearer the second line, so they cannot establish one consistent layer.
        self.assertGreater(starts.coverage['reference_has_1024_forward'], 0)
        self.assertEqual(starts.coverage['eligible'], 0)

    def test_native_lines_can_supplement_or_replace_patches(self):
        line = _reference()
        slab = _slab(_track())
        starts = natural.collect(slab, native_lines=[('native-surface', line)])
        self.assertEqual(starts.coverage['eligible'], 1)
        self.assertEqual(starts.references[0].patch, 'native-surface')

        with patch.object(natural, 'intersect', return_value=[line]):
            both = natural.collect(slab, [SimpleNamespace(name='mesh')],
                                   [('native-surface', line)])
        self.assertEqual(both.coverage['unique_reference_lines'], 1)
        self.assertEqual(both.coverage['eligible'], 1)

    def test_original_gate_sets_equal_flow_ranking_budget(self):
        line = _reference()
        with patch.object(natural, 'intersect', return_value=[line]):
            starts = natural.collect(_slab(_track()), [SimpleNamespace(name='mesh')])
        target = starts.target.copy()

        class Field:
            def grow(self, tail, tip, mode='ribbon'):
                self.assert_seed(tail, tip, mode)
                return target.copy(), np.array([0.5]), np.array([0.8])

            @staticmethod
            def assert_seed(tail, tip, mode):
                assert mode == 'ribbon'
                assert tail.shape == tip.shape == (1, 2)

        with patch.object(natural, 'review_walk',
                          return_value=(target.copy(), np.array([2.0]), np.array([0.1]))), \
                patch.object(natural, 'score', return_value=np.array([0.75])):
            record = natural.compare(Field(), starts)
        report = natural.summarize(record)

        self.assertEqual(record['slots'], 1)
        self.assertTrue(record['original_gate'].all())
        self.assertTrue(record['flow_reverse_rank'].all())
        self.assertTrue(record['flow_learned_rank'].all())
        self.assertEqual(report['original_gate']['strict'], 1)
        self.assertEqual(report['flow_reverse']['strict'], 1)
        self.assertEqual(report['flow_learned']['strict'], 1)

    def test_rank_is_stable_and_respects_direction(self):
        mask = np.ones(4, bool)
        np.testing.assert_array_equal(natural._rank(mask, np.array([2., 1., 1., 3.]), 2),
                                      [False, True, True, False])
        np.testing.assert_array_equal(
            natural._rank(mask, np.array([.2, .9, .9, .3]), 2, higher_first=True),
            [False, True, True, False])


if __name__ == '__main__':
    unittest.main()
