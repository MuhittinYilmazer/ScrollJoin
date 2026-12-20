import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from scrolljoin import core, review
from scrolljoin.benchmark import mask, recovery, summarize
from scrolljoin.source import Reader, iter_slabs, unpack_slab


def segment(x, y=0):
    return np.stack([np.full(len(x), y), x], axis=1)


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.lines = [segment(np.arange(30)), segment(np.arange(50, 95))]
        self.p = core.candidates(self.lines)[0]

    def test_orientation(self):
        for a in [1, -1]:
            for b in [1, -1]:
                self.assertEqual(len(core.candidates([self.lines[0][::a], self.lines[1][::b]])), 1)
        self.assertTrue(np.array_equal(self.p.curve[[0, -1]], [[0, 29], [0, 50]]))

    def test_ambiguous(self):
        self.assertFalse(core.candidates(self.lines + [self.lines[-1].copy()]))

    def test_veto_crossing(self):
        wall = np.stack((np.arange(-14, 14), np.full(28, 40)), axis=1)
        self.assertEqual(core.candidates(self.lines + [wall]), [])

    def test_missing(self):
        self.assertFalse(core.candidates([]))
        self.assertFalse(core.candidates(self.lines[:1]))
        self.assertIsNone(core.Plane([]).witness(self.p))
        self.assertIsNone(core.Plane(self.lines).witness(self.p))

    def test_witness_both_directions(self):
        for step in (-1, 1):
            w = core.Plane([segment(np.arange(90)[::step], 3)]).witness(self.p)
            self.assertIsNotNone(w)
            self.assertEqual(w.error, 3)
        self.assertIsNone(core.Plane([segment(np.arange(90), 7)]).witness(self.p))

    def test_broken_neighbor(self):
        jump = segment(np.r_[0:39, 44:90])
        self.assertIsNone(core.Plane([jump]).witness(self.p))

    def test_outer_never_used_to_select(self):
        planes = review.synthetic()
        initial = core.audit(planes)
        planes[0] = planes[-1] = (0, [], [])
        changed = core.audit(planes)
        self.assertEqual(summarize(initial)['both']['n'], 3)
        self.assertEqual(summarize(changed)['both']['n'], 3)
        self.assertEqual(summarize(changed)['both']['outer_one'], 0)
        self.assertEqual([r[1] for r in initial], [r[1] for r in changed])

    def test_mask_step_and_dropout(self):
        for step in (1, 2):
            plane = (20, [segment(np.arange(0, 550, step))], np.array([52]))
            for flip in (False, True):
                if flip:
                    plane[1][0] = plane[1][0][::-1]
                p, labels = mask(plane, 1, 18, 0, 22)
                self.assertEqual(len(labels), 2)
                self.assertEqual(len(p[1]), 2)
                result = recovery([plane]*3, 1, 18)
                self.assertEqual(result['pairs'], 1)
                self.assertEqual(result['both']['exact'], 1)
                lost = recovery([plane]*3, 1, 18, 1.)
                self.assertEqual(lost['orphans'], 1)
                self.assertEqual(lost['eligible']['n'], 0)

    def test_display(self):
        rows = review.queue(review.synthetic()[1:4], 'DEMO')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'out.html'
            review.write_review(rows, 'DEMO', path, True)
            data = json.loads(path.read_text().split('const data=')[1].split(';\n')[0])
            self.assertEqual(len(data['items']), 3)
            self.assertEqual(len({item['uid'] for item in data['items']}), 3)
            with self.assertRaises(ValueError):
                review.write_review(rows+rows, 'DEMO', path)
            with self.assertRaises(ValueError):
                review.write_review(rows, 'OTHER', path)

    def test_reader(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            lines = [np.c_[np.full(len(p), z), p] for z in range(0, 40, 8) for p in self.lines]
            np.concatenate(lines).astype('<i4').tofile(folder/'coordinates.i32')
            np.cumsum([0]+list(map(len, lines)), dtype='<i8').tofile(folder/'offsets.i64')
            np.array([[p[0, 0]]*2 for p in lines], '<i4').tofile(folder/'z_bounds.i32')
            np.zeros(len(lines), np.int8).tofile(folder/'family_codes.i8')
            reader = Reader()
            with self.assertRaises(ValueError):
                reader.read(folder, 'coordinates.i32')
            slab = next(iter_slabs(reader, folder, centers=[15]))
            unpacked = unpack_slab(slab)
            self.assertEqual(unpacked[2][0], 16)
            for i, (z, group, keys) in enumerate(unpacked):
                self.assertEqual(list(keys), [i*2, i*2+1])
                for j, p in enumerate(group):
                    np.testing.assert_array_equal(p, self.lines[j])
            with self.assertRaises(ValueError):
                next(iter_slabs(reader, folder, centers=[0]))
            with self.assertRaises(ValueError):
                unpack_slab(dict(slab, counts=np.zeros(5, int)))


if __name__ == '__main__':
    unittest.main()
