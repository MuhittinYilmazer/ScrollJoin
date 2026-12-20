import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scrolljoin.blind import prepare, score


def fixture(path, z, gaps=(12, 16, 24), supported=(0, 2)):
    """Three horizontal breaks. Two supported candidates, one shared cheapest."""
    def line(i, start, stop):
        x = np.arange(start, stop+1, 2)
        return np.c_[np.full_like(x, 30*i), x]

    mid = [part for i, gap in enumerate(gaps)
           for part in (line(i, 0, 60), line(i, 60+gap, 154))]
    side = [line(i, 0, 154) for i in supported]
    planes = [side, side, mid, side, side]
    lines = [p for layer in planes for p in layer]
    delta = [np.diff(p, axis=0, prepend=np.zeros((1, 2), dtype=int)) for p in lines]
    np.savez(path, z=z+np.arange(-2, 3)*8, counts=list(map(len, planes)),
             lengths=list(map(len, lines)), keys=np.arange(len(lines)), yx=np.concatenate(delta))
    return path


class BlindTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = fixture(self.root/'test-16.npz', 16)
        self.output = self.root/'blind.html'
        self.key = self.root/'key.json'
        self.votes = self.root/'votes.json'

    def generate(self, *paths):
        prepare(paths or [self.path], self.output, self.key)
        data = json.loads(self.output.read_text(encoding='utf-8').split('const data=')[1].split(';\n')[0])
        record = json.loads(self.key.read_text(encoding='utf-8'))
        self.assertEqual(data['key'], record['queue'])
        return data, record

    def test_blinding_and_reproducibility(self):
        other = fixture(self.root/'test-48.npz', 48, supported=(1,))
        data, record = self.generate(other, self.path)
        self.assertEqual(len(data['items']), 5)
        self.assertEqual(len({i['id'] for i in data['items']}), 5)
        for item in data['items']:
            self.assertTrue(item['blind'])
            self.assertEqual(item['near'], [])
            self.assertTrue({'cost', 'strict', 'geometry', 'error'}.isdisjoint(item))
        for group, k in zip(record['groups'], (2, 1), strict=True):
            self.assertEqual(len(group['strict']), k)
            self.assertEqual(len(group['geometry']), k)
        other_output = self.root/'repeat.html'
        prepare([self.path, other], other_output, self.root/'repeat.json')
        self.assertEqual(other_output.read_bytes(), self.output.read_bytes())

    def test_no_neighbor_order_bias_on_equal_cost(self):
        # Strict contains only the last candidate. All three costs tie.
        path = fixture(self.root/'tie-16.npz', 16, gaps=(16, 16, 16), supported=(2,))
        data, record = self.generate(path)
        ids = sorted(i['id'] for i in data['items'])
        self.assertEqual(len(ids), 2)
        self.assertEqual(record['groups'][0]['geometry'], [ids[0]])
        self.assertEqual(record['groups'][0]['strict'], [ids[1]])

    def test_tally_shared_and_partial_choices(self):
        data, record = self.generate()
        group = record['groups'][0]
        a, b = set(group['strict']), set(group['geometry'])
        shared, = a & b
        picked, = a - b
        held, = b - a
        choices = {shared: 'reject', picked: 'accept', held: 'hold'}
        for selection in (choices, {shared: 'reject'}, {}):
            self.votes.write_text(json.dumps(dict(queue=data['key'], choices=selection)))
            result = score(self.key, self.votes)
            self.assertEqual(result['union']['missing'], 3-len(selection))
            for counts in result.values():
                self.assertEqual(counts['total'], sum(counts[k] for k in
                                 ('accepted', 'rejected', 'deferred', 'missing')))
            if selection == choices:
                self.assertEqual(result['strict']['accepted'], 1)
                self.assertEqual(result['geometry']['deferred'], 1)
                self.assertEqual(result['overlap']['rejected'], 1)
                self.assertEqual(result['union']['rejected'], 1)
            else:
                self.assertEqual(result['union']['accepted'], 0)
                self.assertEqual(result['union']['deferred'], 0)

    def test_invalid_decisions(self):
        data, _ = self.generate()
        q, item = data['key'], data['items'][0]['id']
        for queue, choices in [('other', {}), (q, []), (q, {'unknown': 'accept'}),
                               (q, {item: None}), (q, {item: 'unknown'})]:
            self.votes.write_text(json.dumps(dict(queue=queue, choices=choices)))
            with self.assertRaises(ValueError):
                score(self.key, self.votes)
        self.votes.write_text('{"queue":"' + q + '","choices":{},"choices":{}}')
        with self.assertRaises(ValueError):
            score(self.key, self.votes)

    def test_invalid_inputs(self):
        other = fixture(self.root/'other-16.npz', 16)
        with self.assertRaises(ValueError):
            prepare([self.path, other], self.output, self.key)
        with self.assertRaises(ValueError):
            prepare([self.path, self.path], self.output, self.key)
        with self.assertRaises(ValueError):
            prepare([self.path], self.key, self.key)
