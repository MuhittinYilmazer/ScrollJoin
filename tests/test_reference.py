import unittest

import numpy as np

from scrolljoin.challenge import budget_check, compare, trials
from scrolljoin.core import candidates
from scrolljoin.paris import PILOT, REPEAT
from scrolljoin.reference import Reference, score
from scrolljoin.review import queue, synthetic


def track(a, b, y=0):
    points = np.arange(a, b+1, 2, dtype=float)
    return np.stack([np.full_like(points, y), points], axis=1)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.pair = candidates([track(0, 60), track(90, 150)])[0]

    def test_no_reference_is_unknown(self):
        self.assertTrue(np.isinf(Reference([]).measure(self.pair)[2]))
        self.assertEqual(score([], Reference([]))['all']['path_6'], 0)

    def test_two_isolated_contacts_never_make_one_path(self):
        ref = Reference([track(0, 62), track(88, 150)])
        one, two, err, path = ref.measure(self.pair)
        self.assertEqual((one, two), (0, 0))
        self.assertTrue(np.isinf(err))
        self.assertIsNone(path)

    def test_turn_along_surface(self):
        ref = Reference([np.array([[0., 0.], [0., 65.], [90., 75.], [0., 85.], [0., 150.]])])
        self.assertTrue(np.isinf(ref.measure(self.pair)[2]))

    def test_offset_and_direction(self):
        for sign in [1, -1]:
            row = track(0, 150, 4)[::sign]
            one, two, err, _ = Reference([row]).measure(self.pair)
            self.assertEqual((one, two), (4, 4))
            self.assertAlmostEqual(err, 4)
            self.assertTrue(np.isinf(Reference([row]).measure(self.pair, (32, 0))[2]))

    def test_equal_slots(self):
        rows = [(self.pair, (None, None))]
        metrics = score(rows, Reference([track(0, 150)]))
        self.assertEqual(metrics['all']['path_6'], 1)
        self.assertEqual(metrics['geometry']['n'], 0)
        self.assertEqual(metrics['both']['n'], 0)
        self.assertEqual(budget_check([], 3)['budget'], 0)

    def test_far_along_one_reference(self):
        hairpin = np.array([[0., 0.], [0., 1800.], [8., 1800.], [8., 0.]])
        sample = list(trials(hairpin))
        self.assertGreater(len(sample), 3)
        a, b, c = sample[0]
        self.assertAlmostEqual(np.linalg.norm(b[0]-a[-1]), 36)
        self.assertAlmostEqual(np.linalg.norm(b[0]-c[0]), 8.)
        self.assertEqual(list(trials(track(0, 2000))), [])
        null = [(z, [], []) for z in (0, 8, 16)]
        stats = compare(null, [hairpin])
        self.assertEqual(stats['paired'], len(sample))
        self.assertEqual(stats['equal_slots']['budget'], 0)

    def test_disjoint_centers(self):
        all_z = PILOT + REPEAT
        self.assertEqual(len(set(all_z)), 32)
        self.assertGreater(min(np.diff(sorted(all_z))), 32)

    def test_coordinate_identity(self):
        three = synthetic()[1:4]
        before = queue(three, 'demo')
        for _, lines, _ in three:
            for line in lines:
                line[:, 0] += 100
        after = queue(three, 'demo')
        self.assertEqual([p['id'] for p in before], [p['id'] for p in after])
        self.assertNotEqual(before[0]['uid'], after[0]['uid'])


if __name__ == '__main__':
    unittest.main()
