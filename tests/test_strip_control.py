from types import SimpleNamespace
import unittest

import numpy as np

from scrolljoin.benchmark import mask
from scrolljoin.strip_control import opposite_edges, run


class StripControlTests(unittest.TestCase):
    def test_crossings_are_independent_of_tip_order(self):
        x = np.arange(0, 6000, 2)
        for axis in (0, 1):
            trace = np.zeros((len(x), 2), int)
            trace[:, axis] = x
            plane = (20, [trace], [1])
            seed = 20 + axis + 17
            masked, labels = mask(plane, axis, None, 0, seed)
            crossing = opposite_edges(plane, axis, seed)
            parts = masked[1]
            self.assertEqual(len(labels), 2 * (len(parts) - 1))
            for left, right in zip(parts, parts[1:]):
                a = SimpleNamespace(point=left[-1])
                b = SimpleNamespace(point=right[0])
                self.assertTrue(crossing(SimpleNamespace(a=a, b=b)))
                self.assertTrue(crossing(SimpleNamespace(a=b, b=a)))
                self.assertFalse(crossing(SimpleNamespace(a=a, b=a)))
                self.assertFalse(crossing(SimpleNamespace(a=a, b=SimpleNamespace(point=right[3]))))
            out = run([plane]*3, axis, 0.)
            for row in out.values():
                self.assertEqual(row['fallback'], 0)
                self.assertEqual(row['mask_geometry']['exact'], len(parts) - 1)
                self.assertEqual(row['guarded'], row['mask_geometry'])
