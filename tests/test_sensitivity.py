"""Offline unit checks for selection independence and descriptive controls."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scrolljoin.review import synthetic
from scrolljoin.sensitivity import collect, diagnose, one_side, select, match, tie_bounds
from scrolljoin.source import FIRST

DTYPE = [('scroll','U12'), ('group','i4')]+[(s,'f8') for s in
    'gap cost alignment facing near_low near_high outer_low outer_high'.split()]


def toy():
    f = np.zeros(10, dtype=DTYPE)
    f['scroll'] = 'test'
    f['gap'] = 10
    f['cost'] = np.arange(10)/10
    f['near_low'] = [5, 3, 1, 4, 2, 4, 6, -1, -1, -1]
    f['near_high'] = [-1, 2, -1, -1, -1, 5, -1, -1, -1, -1]
    f['outer_low'] = f['outer_high'] = [-1, 5, 4, 3, -1, 9, 10, 1, 0, 7]
    return f


class SensitivityTests(unittest.TestCase):
    def test_reject_partial_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'fresh cache'):
                collect(folder)

    def test_replay_uses_legacy_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in FIRST:
                for part in range(3):
                    np.savez(Path(folder) / f'{name}-{part}.npz', number=part)

            def load_synthetic(data):
                return [(z+int(data['number']), lines, keys) for z, lines, keys in synthetic()]

            from scrolljoin.core import audit
            with patch('scrolljoin.sensitivity.unpack_slab', side_effect=load_synthetic), \
                    patch('scrolljoin.sensitivity.audit', wraps=audit) as runner:
                rows = collect(folder)
            self.assertEqual(len(runner.call_args_list), 12)
            self.assertTrue(all(c.kwargs == {'legacy': True} for c in runner.call_args_list))
            self.assertEqual(set(rows['scroll']), set(FIRST))
            self.assertEqual(diagnose(rows, draws=100)['slots'], 36)
            with patch('scrolljoin.sensitivity.unpack_slab', return_value=synthetic()):
                with self.assertRaisesRegex(ValueError, 'Duplicate center'):
                    collect(folder)

    def test_full_table(self):
        r = diagnose(toy(), draws=100)
        self.assertEqual(r['outer_both'], {'strict':2, 'shortest':1, 'geometry':1,
                                           'either_cost':1, 'either_offset':2})
        counts = r['outer_tolerance_counts']
        self.assertEqual(dict(counts['10']),r['outer_both'])
        self.assertEqual(counts['8']['strict'], 1)
        for key in counts['1']:
            self.assertTrue(all(counts[str(t)][key] <= counts[str(t+1)][key]
                                for t in range(1,10)))

    def test_masks_outcome_fields(self):
        f = toy()
        reduced = f[['gap','cost','alignment','facing','near_low','near_high']]
        self.assertEqual(select(reduced)[0]['strict'].tolist(), [1,5])
        a, b = one_side(f[['cost','near_low']], 'low')
        self.assertEqual(a.tolist(), [0,1,2,3])
        self.assertEqual(b.tolist(), [0,1,2,3])
        f['outer_high'] = f['outer_low'] = -1
        r = diagnose(f, draws=100)
        self.assertEqual(r['slots'], 2)
        self.assertEqual(sum(r['outer_both'].values()), 0)

    def test_boundary_ties(self):
        offsets = np.array([1.,2.,2.,2.,3.])
        outcomes = np.array([1,1,1,0,0])
        lo, hi, avg, tied = tie_bounds(offsets, 3, outcomes)
        self.assertEqual((lo,hi,tied),(2,3,True))
        self.assertAlmostEqual(avg, 1+4/3)
        self.assertEqual(tie_bounds(offsets,4,outcomes),(3,3,3.,False))

    def test_nonoverlapping_caliper(self):
        f = toy()
        f['gap'][5] = 40
        a, b = match(f,np.array([1,5]),np.array([0,2,3,4,6]),True)
        self.assertEqual(a.tolist(), [1])
        self.assertEqual(len(set(b)), 1)
        self.assertFalse(set(a) & set(b))

    def test_invalid_offsets(self):
        for bad in (np.nan, -2, 7):
            f = toy()
            f['near_low'][1] = bad
            with self.assertRaises(ValueError):
                diagnose(f, draws=100)

    def test_group_with_no_strict_picks(self):
        f = toy()
        f['near_low'] = -1
        r = diagnose(f, draws=100)
        self.assertEqual(r['slots'], 0)
        self.assertEqual(r['geometry_matched']['one_only']['n'], 0)

    def test_shuffle_reproducibility(self):
        self.assertEqual(diagnose(toy(), draws=100), diagnose(toy(), draws=100))


if __name__ == '__main__':
    unittest.main()
