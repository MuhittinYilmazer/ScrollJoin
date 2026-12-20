import unittest
from types import SimpleNamespace

import numpy as np

from scrolljoin.diversity import covered, select
from scrolljoin.flanks import Flanks
from scrolljoin.sections import CENTERS, EXTRA_CENTERS, EXTRA_MESHES, SEGMENTS


class Selection(unittest.TestCase):
    def setUp(self):
        p = np.column_stack((np.arange(257)*4., np.zeros(257)))
        self.paths = np.stack([p, p[::-1], p+[0, 7]])
        self.q = np.array([1., .99, .4])

    def test_antiparallel_duplicate(self):
        self.assertEqual(select(self.paths, self.q, 3).tolist(), [0, 2, 1])
        self.assertEqual(select(self.paths, self.q, 0).tolist(), [])
        self.assertEqual(select(self.paths, self.q*0, 3).tolist(), [0, 1, 2])

    def test_rejected_does_not_claim_a_slot(self):
        ids = select(self.paths, self.q, 2, admit=lambda i: i != 0)
        self.assertEqual(ids.tolist(), [1, 2])
        self.assertEqual(len(select(self.paths, self.q, 2, admit=lambda i: False)), 0)

    def test_interval_union(self):
        line = SimpleNamespace(address=np.array([0., 1024., 1536.]))
        st = SimpleNamespace(references=[line, line], reference_id=[0, 0, 0, 1, 0],
                             reference_index=[0, 1, 2, 0, 2],
                             reference_sign=np.array([1, -1, -1, 1, 1], np.int8))
        self.assertEqual(covered(st, np.array([1, 1, 1, 1, 0], bool), np.arange(5)),
                         dict(hits=4, length=2560.))

    def test_distinct_slabs(self):
        self.assertFalse(set(SEGMENTS['PHerc0139']).intersection(EXTRA_MESHES))
        for key, series in EXTRA_CENTERS.items():
            self.assertTrue(min(np.diff(series)) >= 80)
            self.assertTrue(min(abs(z-y) for z in series for y in CENTERS[key]) >= 40)


class Brackets(unittest.TestCase):
    @staticmethod
    def field(near=0, higher=11):
        x = np.arange(0, 82, 2)
        slab = [(z, [np.stack([np.full_like(x, y), x], axis=1)], np.array([0]))
                for z, y in zip(range(0, 40, 8), (15, 9, near, higher, 14))]
        return Flanks(slab)

    def test_linear_and_empty(self):
        box = (0, 81, 0, 20)
        p, = self.field().paired(box, 20)
        np.testing.assert_allclose(p[:, 1], 10.5)
        (interpolated, donor), = self.field().matched(box, 20)
        np.testing.assert_array_equal(p, interpolated)
        np.testing.assert_array_equal(p[:, 0], donor[:, 0])
        np.testing.assert_array_equal(donor[:, 1], 9)
        self.assertEqual(self.field(near=9).paired(box, 20), [])
        self.assertEqual(self.field(higher=18).paired(box, 20), [])
        self.assertEqual(self.field().paired((200, 300, 200, 300), 20), [])
        with self.assertRaises(ValueError):
            self.field().paired(box, 25)
