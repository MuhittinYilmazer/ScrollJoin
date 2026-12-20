"""Reject malformed slabs and repeated experimental units."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scrolljoin.benchmark import evaluate
from scrolljoin.blind import score
from scrolljoin.source import unpack_slab


def slab():
    return dict(z=8 * np.arange(5), counts=np.ones(5, int), lengths=np.full(5, 2),
                keys=np.arange(5), yx=np.tile([[10, 20], [0, -2]], (5, 1)))


class IntegrityTests(unittest.TestCase):
    def test_bad_layout(self):
        data = slab()
        for field, bad in [
            ('counts', [2, 1, -1, 2, 1]),  # right sum, overlapping slices
            ('counts', [[1]] * 5),
            ('counts', np.full(5, 1.0)),
            ('z', np.array([0, 8, 7, 24, 32], dtype=np.uint32)),
            ('z', np.arange(5)[:, None]),
            ('lengths', np.array([2**64 - 1, 2, 2, 2, 5], dtype=np.uint64)),
            ('lengths', [2, 2, 3, 2, 2]),
            ('keys', np.arange(5)[:, None]),
            ('yx', np.zeros((10, 3), int)),
            ('yx', np.zeros(10, int)),
        ]:
            with self.subTest(field=field, value=bad), self.assertRaises(ValueError):
                unpack_slab({**data, field: bad})
        del data['keys']
        with self.assertRaises(ValueError):
            unpack_slab(data)

    def test_empty_plane_and_unsigned_lengths(self):
        data = slab()
        data['counts'] = np.array([2, 0, 1, 1, 1], dtype=np.uint64)
        data['lengths'] = data['lengths'].astype(np.uint64)
        planes = unpack_slab(data)
        self.assertEqual([len(tracks) for _, tracks, _ in planes], [2, 0, 1, 1, 1])
        np.testing.assert_array_equal(planes[2][1][0], [[10, 20], [10, 18]])

    def test_depth_comes_from_data_and_is_per_volume(self):
        with tempfile.TemporaryDirectory() as d:
            a, duplicate, b = [Path(d) / name for name in ('A-16.npz', 'A-99.npz', 'B-16.npz')]
            for path in (a, duplicate, b):
                np.savez(path, **slab())
            with self.assertRaisesRegex(ValueError, 'Duplicate center'):
                evaluate([a, duplicate])
            self.assertEqual(evaluate([a, b])['total']['sections'], 10)

    def test_reject_ambiguous_blind_groups_even_with_distinct_ids(self):
        with tempfile.TemporaryDirectory() as d:
            key, votes = Path(d) / 'key.json', Path(d) / 'votes.json'
            votes.write_text(json.dumps(dict(queue='q', choices={})))
            for z in (16, '16', False, None, 16.5):
                groups = [dict(z=16, strict=['a'], geometry=['b']),
                          dict(z=z, strict=['c'], geometry=['d'])]
                key.write_text(json.dumps(dict(queue='q', groups=groups)))
                with self.subTest(z=z), self.assertRaisesRegex(ValueError, 'depth'):
                    score(key, votes)
