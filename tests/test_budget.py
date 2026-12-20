from collections import Counter
import unittest

import numpy as np

from scrolljoin.benchmark import mask
from scrolljoin.budget import aggregate, experiment, rankings, tally
from scrolljoin.core import screen
from scrolljoin.review import synthetic


class BudgetTests(unittest.TestCase):
    def test_widths_and_reversal(self):
        x = np.arange(0, 9000, 2)
        p = np.c_[np.zeros_like(x), x]
        for line in [p, p[::-1]]:
            plane = (20, [line], [1])
            masked, labels = mask(plane, 1, None, 0, 37)
            gaps = [abs(b[0, 1]-a[-1, 1])-2 for a,b in zip(masked[1], masked[1][1:])]
            self.assertEqual(len(labels), 2*len(gaps))
            self.assertTrue(all(12 <= w <= 48 and w%2 == 0 for w in gaps))
            self.assertGreater(len(set(gaps)), 1)
            self.assertEqual(set(Counter(v[0] for v in labels.values()).values()), {2})
            result = experiment([plane]*3, 1, 0.)
            self.assertEqual(result['guarded']['exact'], len(gaps))
            self.assertEqual(result['known_pool']['geometry']['failed'], 0)

    def test_equal_slots(self):
        rows = screen(synthetic()[1:4])
        self.assertEqual({len(v) for v in rankings(rows).values()}, {3})
        self.assertEqual({len(v) for v in rankings([]).values()}, {0})

    def test_unknowns_and_orphans(self):
        p, _ = screen(synthetic()[1:4])[0]
        a, b = [(e.row, e.side) for e in (p.a, p.b)]
        self.assertEqual(tally([p], {}, {})['unknown'], 1)
        partial = {a: ('A', (2, False))}
        out = tally([p], partial, {'A': 1})
        self.assertEqual((out['unknown'], out['failed'], out['orphan_tips_used']), (0, 1, 1))
        self.assertEqual(tally([p], {**partial, b: ('A', (2, True))}, {'A': 2})['exact'], 1)
        mixed = tally([p], {**partial, b: ('B', (2, True))}, {'A': 1, 'B': 1})
        self.assertEqual((mixed['failed'], mixed['orphan_tips_used']), (1,2))

    def test_distinct_centers(self):
        for rows in ([], [(0, {}), (0, {})]):
            with self.assertRaises(ValueError):
                aggregate(rows)


if __name__ == '__main__':
    unittest.main()
