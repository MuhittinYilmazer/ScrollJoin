import unittest

import numpy as np

from scrolljoin.confidence import evidence, score
from scrolljoin.confidence_train import _results, fit, train
from scrolljoin.ribbon import TraceField


def field_of(line):
    return TraceField([(z * 8, [line], np.array([z])) for z in range(5)])


class ConfidenceTests(unittest.TestCase):
    def setUp(self):
        self.line = np.column_stack((np.zeros(1025), np.arange(1025)))
        self.path = self.line[None, ::4].copy()
        self.field = field_of(self.line)

    def test_unsupported_extrapolation_ranks_last(self):
        # Even a perfectly reversible straight line needs some nearby evidence.
        short = field_of(self.line[:64])
        for corrected in (False, True):
            self.assertEqual(score(short, self.path, [0], corrected=corrected)[0], 0.)
            self.assertGreater(score(self.field, self.path, [0], corrected=corrected)[0], 0.)

    def test_reversal_sign_and_coordinate_invariance(self):
        arc = self.line.copy()
        arc[:, 0] = 3 * np.sin(arc[:, 1] / 60)
        path = arc[None, ::4]
        before = path.copy()
        q = np.array([[0., 1.], [-1., 0.]])
        start = np.array([630., 170.])
        a = score(field_of(arc), path, [1.])
        b = score(field_of(arc[::-1] @ q + start), path @ q + start, [1.])
        np.testing.assert_allclose(a, b)
        np.testing.assert_array_equal(path, before)

    def test_local_orientation_conflict(self):
        x, missing = evidence(self.field, self.path, [1.])
        np.testing.assert_allclose(np.exp(x[0]), [1.25, .01, .03])
        self.assertFalse(missing.any())
        self.field.tangents[0][100:140] = [1., 0.]
        noisy = score(self.field, self.path, [1.])
        clean = score(field_of(self.line), self.path, [1.])
        self.assertLess(noisy[0], clean[0])

    def test_modes_and_vectorization(self):
        pair = self.path.repeat(2, axis=0)
        values = score(self.field, pair, [1., 3.], corrected=True)
        flow = score(self.field, pair, [1., 3.], corrected=True, mode='flow')
        np.testing.assert_array_equal(values, flow)
        self.assertGreater(values[0], values[1])
        self.assertEqual(values[0], score(self.field, self.path, [1.], corrected=True)[0])
        with self.assertRaises(ValueError):
            score(self.field, pair, [1., 3.], mode='flow')

    def test_invalid_inputs(self):
        for x, r in [(self.path, [-1]), (self.path, [np.nan]), (self.path, [1, 2]),
                     (self.path[:, :-1], [0]), (np.full_like(self.path, np.inf), [0]),
                     (np.zeros_like(self.path), [1])]:
            with self.assertRaises(ValueError):
                score(self.field, x, r)

    def test_fit_and_transfer(self):
        x = np.array([[0., 0., 7.], [1., 1., 7.], [2., 2., 7.]])
        y = np.array([1, 0, 0], bool)
        missing = np.zeros(3, bool)
        row = x, np.column_stack((y, y, y)), missing
        labels = {'raw': row, 'ribbon': row, 'flow': (x, ~row[1], missing)}
        w = train([(y, labels)])
        self.assertLess(w['raw'][1], 0.)
        self.assertEqual(w['raw'][3], 0.)
        self.assertLess(w['corrected'][1], 0.)
        with self.assertRaises(ValueError):
            fit(x, missing)

    def test_fixed_budget_and_stable_ties(self):
        x = np.zeros((2, 3))
        y = np.array([[1, 1, 1], [0, 0, 0]])
        rows = {'raw': (x, y, np.zeros(2, bool))}
        weights = {'raw': [0., -1., -1., -1.]}
        one = _results(np.array([False, True]), rows, weights)
        self.assertEqual(one['raw']['ranked']['landed'], 1)
        self.assertEqual(one['raw']['gate']['landed'], 0)
        zero = _results(np.array([False, False]), rows, weights)
        self.assertEqual(zero['raw']['ranked']['landed'], 0)


if __name__ == '__main__':
    unittest.main()
