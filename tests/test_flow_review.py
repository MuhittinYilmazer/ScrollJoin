import tempfile
import unittest
from pathlib import Path

import numpy as np
from scrolljoin.flow import review_walk
from scrolljoin.ribbon import TraceField
from scrolljoin.ribbon_review import endpoints, export, proposal, queue, view


def example():
    full = np.column_stack((np.full(720, 40), np.arange(720)*2))
    return [(8*i, [full[:110], full[118:]] if i == 2 else [full], None)
            for i in range(5)]


class FlowReviewTest(unittest.TestCase):
    def test_queue_proposals_replay_with_single_review(self):
        slab = example()
        field = TraceField(slab)
        for rank in ['reverse', 'learned']:
            cases = queue(slab, field, rank=rank)
            self.assertTrue(cases)
            for c in cases:
                self.assertEqual(c['method'], 'flow')
                self.assertTrue(c['passes'])
                self.assertIsNotNone(c['preferred'])
                seed = c['row'], c['index'], c['sign']
                single = proposal(slab, *seed, field, method='flow')
                self.assertEqual(c['stamp'], single['stamp'])
                rows = c['groups'][c['preferred']]
                args = rows[0]['index'], rows[-1]['index']
                result = export(slab, single, *args, True, c['stamp'])
                self.assertEqual(len(result['collections']['1']['points']), len(rows))
                other = proposal(slab, *seed, field, method='ribbon')
                with self.assertRaises(ValueError):
                    export(slab, other, *args, True, c['stamp'])
                with self.assertRaises(ValueError):
                    export(slab, dict(single, passes=False), *args, True, c['stamp'])

    def test_reject_bad_seeds_and_limits(self):
        slab = example()
        field = TraceField(slab)
        for tail, tip in [([], []), ([[0, 0]], [[0, 0]]), ([[0, 0]], [[1, np.nan]])]:
            with self.assertRaises(ValueError):
                review_walk(field, tail, tip)
        self.assertEqual(endpoints([np.zeros((15, 2))], 8), [])
        self.assertEqual(endpoints(slab[2][1], 2), endpoints(slab[2][1], 2))
        with self.assertRaises(ValueError):
            queue(slab, field, limit=0)
        with self.assertRaises(ValueError):
            queue(slab, field, rank='unknown')

    def test_ct_and_track_precedence(self):
        slab = example()
        case = proposal(slab, 1, 10, 1, method='flow')
        self.assertEqual(case['source'], 'track')
        with tempfile.TemporaryDirectory() as root:
            f = Path(root)/'volume.npy'
            np.save(f, np.zeros((17, 90, 1440), dtype='uint8'))
            self.assertTrue(view(slab, case, ct=f)['ct']['uri'].startswith('data:image/png'))
            self.assertNotIn('ct', case)

    def test_variable_horizon(self):
        slab = example()
        field = TraceField(slab)
        for length in (256, 512, 1024):
            case = proposal(slab, 0, 109, 1, field, method='flow', length=length)
            self.assertEqual(len(case['path']), length//4+1)
            self.assertEqual(case['length'], length)
            self.assertTrue(case['passes'])
            self.assertEqual(case['groups'][-1][-1]['index'], length//4)
        with self.assertRaises(ValueError):
            proposal(slab, 0, 100, 1, field, method='flow', length=512)
        with self.assertRaises(ValueError):
            queue(slab, field, rank='learned', adaptive=True)
