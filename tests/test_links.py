"""Synthetic XY component, witness, residual and landing controls."""
from dataclasses import replace
import unittest

import numpy as np

from scrolljoin import link_check, natural
from scrolljoin.links import LinkField, components, first_per_tip, propose


def line(a, b, y=28):
    x = np.arange(a, b+1, 2)
    return np.column_stack((np.full(len(x), y), x))


def fixture(reverse=False, split=False, start=188):
    end = line(start, 1400)
    center = [line(0, 128), end[::-1] if reverse else end]
    neighbors = [line(0, 164), line(166, 1400)] if split else [line(0, 1400)]
    return [(z, center if z == 16 else neighbors, None) for z in (0, 8, 16, 24, 32)]


class TestLinks(unittest.TestCase):
    def test_component_includes_shared_interior_samples(self):
        groups = components([line(0, 16), line(8, 32), line(24, 42), line(44, 64)])
        self.assertEqual(groups[0], groups[2])
        self.assertNotEqual(groups[0], groups[3])

    def test_true_break_with_reversed_recipient(self):
        slab = fixture(reverse=True)
        field = LinkField(slab)
        links, counts = field.candidates([(0, 1)])
        self.assertEqual(counts['attempts'], 5)
        first, = first_per_tip(link for link in links if link.passes)
        self.assertEqual((first.length, first.row, first.recipient), (128, 0, 1))
        self.assertGreater(first.first, first.last)
        self.assertTrue(first.gap)
        self.assertEqual(len(first.witnesses), 4)
        np.testing.assert_allclose(first.back[::-1], first.path, atol=1.e-12)
        a, b = first.observed(slab)
        np.testing.assert_array_equal(a, line(112, 128))
        np.testing.assert_array_equal(b, line(232, 256))
        self.assertEqual(field.adaptive_lengths([(0, 1)]).tolist(), [1024])
        self.assertTrue(propose(slab, residual=False))
        self.assertNotIn((0, 1), [(x.row, x.side) for x in propose(slab)])

    def test_broken_support_cannot_certify_even_perfect_return(self):
        links, _ = LinkField(fixture(split=True)).candidates([(0, 1)])
        self.assertGreater(len(links), 0)
        self.assertTrue(all(x.error < 1.e-6 and not x.passes for x in links))

    def test_nearby_shared_tip_and_transitive_redundancy(self):
        for start in (128, 188):
            slab = fixture(start=start)
            if start > 128:
                slab[2][1].append(np.array([[12, 30], [28, 20], [12, 80],
                                             [12, 332], [28, 348], [12, 348]]))
            links, counts = LinkField(slab).candidates([(0, 1)])
            self.assertEqual(links, [])
            self.assertGreater(counts['same_component'], 0)

    def test_unsupported_or_collapsed_seeds(self):
        slab = fixture(start=900)
        field = LinkField(slab)
        links, counts = field.candidates([(0, 1)])
        self.assertEqual(links, [])
        self.assertEqual(counts['unsupported'], 5)
        for row, side in [(-1, 0), (0, 2), (0.5, 1)]:
            with self.assertRaises(ValueError):
                field.candidates([(row, side)])
        slab[2][1][0][-9] = slab[2][1][0][-1]
        with self.assertRaises(ValueError):
            LinkField(slab).candidates([(0, 1)])

    def test_budget_preserves_one_tip_and_uses_best_return(self):
        links, _ = LinkField(fixture()).candidates([(0, 1)])
        a = replace(links[0], error=1.)
        b = replace(links[1], error=.7, witnesses=())
        c = replace(links[0], seed=1, error=.7, witnesses=())
        q = link_check._selections([c, a, b], np.array([0, 256]))
        self.assertEqual(q['witnessed_return'], [a])
        self.assertEqual(q['matched_return_rank'], [b])
        self.assertEqual(q['adaptive_prefix'], [c])
        self.assertEqual(link_check._selections([b], [0])['matched_return_rank'], [])

    def test_full_receiver_label_can_fail_despite_good_path(self):
        slab = fixture()
        starts = natural.collect(slab, native_lines=[('a', line(0, 1400))])
        link = LinkField(slab).candidates(starts.endpoint_id)[0][0]
        key = (link.seed, link.length)
        self.assertEqual(link_check._labels(slab, starts, [link])[key], (True, True, False))
        slab[2][1][link.recipient][link.first+1, 0] += 8
        self.assertEqual(link_check._labels(slab, starts, [link])[key], (True, False, False))

    def test_no_eligible_tip(self):
        slab = fixture()
        stats = link_check.compare(slab, natural.collect(slab))
        self.assertEqual(stats['residual_tips'], 0)
        self.assertEqual(stats['all']['witnessed_return']['offers'], 0)


if __name__ == '__main__':
    unittest.main()
