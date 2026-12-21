"""Synthetic checks for the consensus ranking and the natural-end audit."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scrolljoin import consensus, transfer_audit as audit
from scrolljoin import transfer_diagnostics as diagnostics
from scrolljoin.natural import collect
from scrolljoin.start_identity import identities


def _cache(folder, empty=False):
    x = np.arange(0, 1201, 2)
    line = np.column_stack((np.zeros_like(x), x))
    parts = [line, line, line[:9], line[9:], line, line]
    encoded = [np.vstack([p[0], np.diff(p, axis=0)]) for p in parts]
    np.savez(folder / 'Test-16.npz', z=np.arange(5)*8, counts=[1, 1, 2, 1, 1],
             lengths=list(map(len, parts)), keys=np.arange(len(parts)), yx=np.vstack(encoded))
    np.savez(folder / 'lines-16.npz', **({} if empty else {'s0_0': line}))


class PriorityTests(unittest.TestCase):
    def test_weak_and_disagreeing_only(self):
        q = np.array([.9, .8, .7, .6, 0.])
        p = consensus.consensus_priority(q, [.5, .501, .5, 0., 1.], [6.1, 7., 6., 8., 0.])
        np.testing.assert_allclose(p, [.9, 1.8, 1.7, .6, 0.])
        np.testing.assert_array_equal(q, [.9, .8, .7, .6, 0.])

    def test_interior_separation_and_rigid_motion(self):
        a = np.zeros((1, 257, 2))
        b = a.copy()
        b[0, 80] = [3, -4]
        for c, d in [(a, b), (a[:, :, ::-1] - 4, b[:, :, ::-1] - 4)]:
            np.testing.assert_array_equal(consensus.max_separation(c, d), [5.])

    def test_reject_corrupt_inputs(self):
        for q, s, d in [([.1], [-1], [1]), ([2], [0], [0]), ([0], [1], [np.inf]),
                        ([0], [0, 1], [0]), ([], [0], [])]:
            with self.assertRaises(ValueError):
                consensus.consensus_priority(q, s, d)
        with self.assertRaises(ValueError):
            consensus.max_separation(np.zeros((1, 256, 2)), np.zeros((1, 256, 2)))

    def test_stable_order_and_zero_slots(self):
        p = SimpleNamespace(learned=np.array([.9, .8, .8]), weakest=np.array([.1, 1., 1.]),
                            reverse=np.array([.1, .2, .2]), separation=np.array([7., 0., 0.]))
        p.priority = consensus.consensus_priority(p.learned, p.weakest, p.separation)
        ranks = audit._rankings(p, 1)
        for name in audit.RANKS:
            self.assertEqual(ranks[name].sum(), 1)
            self.assertFalse(audit._rankings(p, 0)[name].any())
        np.testing.assert_array_equal(ranks['consensus'], [False, True, False])
        np.testing.assert_array_equal(ranks['learned'], [True, False, False])
        np.testing.assert_array_equal(ranks['gate_reverse'], [False, True, False])


class AuditTests(unittest.TestCase):
    def test_descriptive_matching_keeps_common_mass(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            _cache(p)
            row = diagnostics.read(p)
            duplicate = {k: np.repeat(v, 2) for k, v in row.items()}
            report = diagnostics.compare(row, duplicate)
            self.assertEqual(report['matched_mass'], 1)
            self.assertEqual(report['Paris4']['common_arcs'], 1)
            self.assertEqual(report['PHerc0139']['common_strict']['flow'], 2)
            self.assertEqual(report['Paris4']['matched_percent']['flow'], 100.)

    def test_published_comparisons_reconcile(self):
        source = Path(__file__).resolve().parents[1] / 'results' / 'transfer_audit.json'
        archive = json.loads(source.read_text(encoding='utf-8'))
        for batch in archive.values():
            for name, report in batch.items():
                with self.subTest(sample=name):
                    total = report['total']
                    for key in ('paired_all', 'paired_old', 'paired_reverse'):
                        v = report[key]
                        self.assertEqual(v['flow'] - v['original'], v['gained'] - v['lost'])
                    for a, b in [('same', 'reverse'), ('learned', 'consensus')]:
                        v = report[a + '_to_' + b]
                        self.assertEqual(total[b] - total[a], v['added'] - v['dropped'])
                        self.assertLessEqual(max(v['added'], v['dropped']), v['swaps'])
                    d = report['depths']
                    self.assertEqual(d['wins'] + d['ties'] + d['losses'], report['centers'])
                    self.assertEqual(d['net'], total['consensus'] - total['learned'])
                    self.assertLessEqual(max(report['fixed_budget'].values()), total['slots'])

    def test_fixed_cohort_and_physical_prefix(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            _cache(p)
            report = audit.evaluate([p], native_lines=True, pitch_um=9.6)
            self.assertEqual(report['total'], {k: 1 for k in report['total']})
            self.assertEqual(report['total'], report['sensitivity']['matched_physical'])
            self.assertEqual(report['overlap']['all']['reference_union'], 1024.)
            self.assertEqual(report['endpoints'], 4)
            self.assertEqual(report['paired_reverse']['gained'], 0)
            with self.assertRaisesRegex(ValueError, 'separate slabs'):
                audit.evaluate([p, p], native_lines=True)

    def test_eligibility_and_endpoints(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            _cache(p, empty=True)
            out = audit.evaluate([p], native_lines=True, pitch_um=9.362)
            self.assertEqual(out['total']['eligible'], 0)
            self.assertEqual(out['endpoints'], 4)
            self.assertEqual(out['zero_budget_centers'], 1)
            self.assertEqual(out['learned_bands']['zero']['hits'], 0)
            json.dumps(out, allow_nan=False)
            with self.assertRaises(ValueError):
                audit.evaluate([p], native_lines=True, pitch_um=2.4)

    def test_failure_hierarchy_and_interpolation(self):
        errors = np.array([[32, 33, 4, 0, 1], [6, 8, 7, 6, 4],
                           [6, 9, 8, 7, 5], [6, 9, 8, 7, 7]], float)
        np.testing.assert_array_equal(audit._failure(errors), [0, 1, 2, 3, 4])
        x = np.arange(1300)
        ref = np.column_stack([np.zeros_like(x), x])
        slab = [(z*8, [ref[:9]], np.array([0])) for z in range(5)]
        starts = collect(slab, native_lines=[('a', ref)])
        path = starts.target.copy()
        path[0, -1, 0] = 9.
        self.assertEqual(audit._failure(audit._diagnose(path, starts))[0], 2)
        self.assertEqual(audit._failure(audit._diagnose(path, starts, .95))[0], 0)

    def test_overlap_counts_directions_once_per_line_and_depth(self):
        r = dict(z=np.array([1, 1, 1, 2]), ref=np.array([0, 0, 1, 0]),
                 tip=np.zeros((4, 2)), tail=np.arange(8).reshape(4, 2),
                 address=np.array([0., 1034., 0., 0.]), direction=np.array([1, -1, 1, 1]))
        self.assertEqual(audit._overlap(r, np.ones(4, bool)),
                         dict(n=4, distinct_tips=2, distinct_chords=4, reference_union=3082.))

    def test_duplicate_coordinates_need_direction(self):
        ids = np.array([[1, 0], [2, 1], [1, 0]])
        res = identities(np.array([[1, 0], [-1, 0], [1, 0]]), np.zeros((3, 2)), ids)
        self.assertEqual(res['distinct_chords'], 2)
        self.assertEqual(res['equal_tip_pairs'], 3)
        self.assertEqual(res['opposed_equal_pairs'], 2)
        self.assertEqual(res['close_pairs'], 1)


if __name__ == '__main__':
    unittest.main()
