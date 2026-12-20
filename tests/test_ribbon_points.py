import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from scrolljoin.ribbon_points import candidates, collection


def straight_path():
    return np.column_stack([np.zeros(257), np.arange(257) * 4.0])


def field_from_points(points, tangents=None):
    field = SimpleNamespace(trees=[None, None, cKDTree(np.asarray(points, dtype=float))])
    if tangents is not None:
        field.tangents = [None, None, np.asarray(tangents, dtype=float)]
    return field


class CandidateTests(unittest.TestCase):
    def test_samples_every_eight_path_indices_and_returns_observed_yx(self):
        measured = np.asarray([[1.0, i * 32.0] for i in range(33)])
        tangents = np.tile([0.0, 1.0], (len(measured), 1))

        result = candidates(field_from_points(measured, tangents), straight_path())

        self.assertEqual([row['index'] for row in result], list(range(0, 257, 8)))
        self.assertEqual((result[3]['y'], result[3]['x']), (1.0, 96.0))

    def test_omits_unsupported_sample(self):
        measured = [[1.0, i * 32.0] for i in range(33) if i != 10]
        result = candidates(field_from_points(measured), straight_path())

        self.assertNotIn(80, [row['index'] for row in result])
        self.assertEqual(len(result), 32)

    def test_rejects_ambiguous_parallel_tracks(self):
        measured = [[y, i * 32.0] for i in range(33) for y in (-0.75, 0.75)]
        tangents = np.tile([0.0, 1.0], (len(measured), 1))

        result = candidates(field_from_points(measured, tangents), straight_path())

        self.assertEqual(result, [])

    def test_requires_expected_path_shape(self):
        with self.assertRaises(ValueError):
            candidates(field_from_points([[0.0, 0.0]]), np.zeros((256, 2)))


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {'index': 16, 'y': 3.5, 'x': 20.0},
            {'index': 24, 'y': 3.75, 'x': 52.0},
        ]

    def test_requires_explicit_checked_approval(self):
        with self.assertRaisesRegex(ValueError, 'Manual approval'):
            collection(self.rows, 42, checked=False)

    def test_emits_one_v1_collection_in_xyz_order_without_wind_a(self):
        result = collection(
            self.rows,
            42,
            checked=True,
            name='Ribbon center points',
            uuid='12345678-1234-5678-1234-567812345678',
        )

        self.assertEqual(result['vc_pointcollections_json_version'], '1')
        self.assertEqual(set(result['collections']), {'1'})
        row = result['collections']['1']
        self.assertEqual(row['name'], 'Ribbon center points')
        self.assertEqual(row['uuid'], '12345678-1234-5678-1234-567812345678')
        self.assertEqual(row['metadata'], {'winding_is_absolute': False})
        self.assertEqual(row['points'], {
            '1': {'p': [20.0, 3.5, 42.0]},
            '2': {'p': [52.0, 3.75, 42.0]},
        })
        self.assertNotIn('wind_a', row)

    def test_rejects_gaps_and_reversed_groups(self):
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            collection([self.rows[0], {**self.rows[1], 'index': 32}], 42, checked=True)
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            collection(list(reversed(self.rows)), 42, checked=True)

    def test_rejects_single_point(self):
        with self.assertRaisesRegex(ValueError, 'at least two'):
            collection(self.rows[:1], 42, checked=True)


if __name__ == '__main__':
    unittest.main()
