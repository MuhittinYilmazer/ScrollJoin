"""Small synthetic controls for the cross-volume ranking experiment."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scrolljoin.core import proposal, screen
from scrolljoin.review import synthetic
from scrolljoin.transfer import (FEATURES, Batch, choose, cut, examples, features,
                                 fit, inputs, natural, outcome, score, train)


def plane():
    line = np.c_[np.zeros(90, dtype=int), np.arange(90) * 2]
    return 16, [line + [i * 25, 0] for i in range(20)], np.arange(20)


class TransferTests(unittest.TestCase):
    def test_cut_independent_intervals_and_missing_sides(self):
        a, tags, pairs, orphans = cut(plane(), 128, 0)
        b, other, m, n = cut(plane(), 128, 1)
        self.assertEqual((pairs, orphans, m, n), (20, 0, 0, 20))
        self.assertEqual(len(tags), 40)
        self.assertEqual({k[1] for k in other}, {0, 1})
        self.assertEqual(set(other.values()), set(range(20)))
        for (row, side), origin in other.items():
            kept, = [i for (i, s), v in tags.items() if v == origin and s == side]
            np.testing.assert_array_equal(a[1][kept], b[1][row])
        self.assertGreater(len({len(p) for p in a[1]}), 5)
        with self.assertRaises(ValueError):
            cut(plane(), 0, -.1)

    def test_perfect_parallel_lines_and_empty_lists(self):
        batch = examples([plane()]*3, 111, 0)
        self.assertEqual(len(batch.y), 20)
        self.assertTrue(np.all(batch.y == 1))
        self.assertEqual(score(batch, {})['all']['guarded']['exact'], 20)
        empty = examples([plane()]*3, 111, 1)
        self.assertEqual(score(empty, {})['known_only']['geometry']['slots'], 0)

    def test_outcomes_including_zero_identity(self):
        p, _ = screen(synthetic()[1:4])[0]
        a, b = ((e.row, e.side) for e in (p.a, p.b))
        for labels, expected in [({}, -1), ({a: 0}, 0), ({b: 0}, 0),
                                 ({a: 0, b: 1}, 0), ({a: 0, b: 0}, 1)]:
            self.assertEqual(outcome(p, labels), expected)

    def test_features_ignore_row_side_translation_gap_and_neighbor_order(self):
        for p, near in screen(synthetic()[1:4]):
            def transform(e, row):
                return replace(e, row=row, side=1-e.side, point=e.point * 1.1 + [10, -3])
            swapped = proposal(transform(p.b, 123), transform(p.a, 777))
            np.testing.assert_allclose(features(p, near), features(swapped, near[::-1]), atol=1e-10)

    def test_fit_excludes_unknowns_and_keeps_denominators(self):
        x = np.zeros((6, len(FEATURES)))
        x[:, 0] = [1, 2, 3, 4, 5, 6]
        x[:3, 3:5] = 1
        y = np.array([1, 1, -1, 1, 0, 0])
        b = Batch(x, np.arange(len(x)), y, 3, 2)
        models, stats = train([b])
        self.assertEqual(stats, dict(exact=3, failed=2, omitted=1))
        self.assertLess(models['learned_geometry'][0], 0)
        x2 = x.copy()
        x2[y < 0] += 100
        np.testing.assert_allclose(models['learned'], fit(x2, y))
        before = choose(x, b.cost, models)
        out = score(b, models)
        self.assertEqual(out['all']['guarded']['unknown'], 1)
        for name in before:
            self.assertEqual(out['all'][name]['slots'], 3)
            self.assertEqual(out['known_only'][name]['slots'], 2)
            self.assertEqual(out['known_only'][name]['unknown'], 0)
        with self.assertRaises(ValueError):
            fit(x, np.ones(len(x)))

    def test_disjoint_split(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/'Paris4-16.npz'
            np.savez(p, z=np.arange(5)*8)
            self.assertEqual(inputs(root, {'Paris4': {16}}), [p])
            for bad in ({'PHerc0139': {16}}, {'Paris4': {16, 40}}):
                with self.assertRaises(ValueError):
                    inputs(root, bad)
            np.savez(Path(root)/'Paris4-40.npz', z=np.arange(5)*8)
            with self.assertRaises(ValueError):
                inputs(root, {'Paris4': {16, 40}})

    def test_empty_reference_cannot_confirm_anything(self):
        with patch('scrolljoin.transfer.PATCHES', ()):
            result = natural(synthetic()[1:4], {}, Path('.'))
        self.assertEqual(result['guarded']['slots'], 3)
        self.assertEqual(result['guarded']['path_6'], 0)
