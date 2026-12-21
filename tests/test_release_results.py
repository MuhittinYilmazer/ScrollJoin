"""Reconcile all counts directly from the published depth-level reports."""
import json
from pathlib import Path
import unittest

from scrolljoin.benchmark import add
from scrolljoin.human_arcs import planar
from scrolljoin.native import CENTERS, sources
from scrolljoin.paris import PROSPECTIVE, REPEAT, PILOT, HOLDOUT


RESULTS = Path(__file__).resolve().parents[1] / 'results'


def read(name):
    return json.loads((RESULTS / f'{name}.json').read_text())


class Reports(unittest.TestCase):
    def test_reconcile(self):
        for prefix in ('flow', 'tips', 'adaptive'):
            paths = list(RESULTS.glob(f'{prefix}_*.json'))
            self.assertTrue(paths, prefix)
            for path in paths:
                data = read(path.stem)
                if 'by_depth' in data:
                    self.assertEqual(add(list(data['by_depth'].values())), data['total'], path.name)

    def test_fixed_comparison(self):
        data = read('flow_paris')
        self.assertEqual(set(map(int, data['by_depth'])), set(PROSPECTIVE))
        for z in PROSPECTIVE:
            self.assertGreaterEqual(min(abs(d-z) for d in PILOT+REPEAT+HOLDOUT), 64)
        differences = []
        for row in data['by_depth'].values():
            gate, rank = row['original_gate'], row['flow_reverse']
            self.assertEqual(gate['n'], rank['n'])
            changes = row['flow_pairs_all']
            self.assertEqual(row['flow']['strict'] - row['original']['strict'],
                             changes['gained'] - changes['lost'])
            differences.append(rank['strict'] - gate['strict'])
        self.assertEqual((sum(differences), differences.count(0)), (35, 19))
        self.assertEqual(sum(differences) - max(differences), 24)

    def test_transfer_inventory(self):
        self.assertEqual(len(list(sources('PHerc0139', single=True))), 4)
        for scan, centers in CENTERS.items():
            data = read('flow_'+str(int(scan[-4:])))
            self.assertEqual(tuple(sorted(map(int, data['by_depth']))), centers)
            for _, url in sources(scan):
                self.assertIn('9.362um', url)

    def test_planar_orientation(self):
        groups = planar({'a': {'points': {'1': {'p': [2, 6, 3]}, '2': {'p': [7, 9, 3]}}},
                         'b': {'points': {'1': {'p': [2, 6, 3]}, '2': {'p': [7, 9, 4]}}}})
        self.assertEqual(list(groups), [3.])
        self.assertEqual(groups[3.][0].tolist(), [[6, 2], [9, 7]])
