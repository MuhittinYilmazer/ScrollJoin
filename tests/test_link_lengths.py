"""Adversarial exact-horizon and transitive-edge controls."""
from types import SimpleNamespace
import unittest

from scrolljoin.link_lengths import additional, assign


class TestSensitivity(unittest.TestCase):
    def test_preserves_horizons_when_best_tip_is_shared(self):
        a = SimpleNamespace(seed=0, length=128, error=.2)
        b = SimpleNamespace(seed=0, length=256, error=.1)
        c = SimpleNamespace(seed=1, length=128, error=.3)
        d = SimpleNamespace(seed=2, length=256, error=.9)
        self.assertEqual(assign([a, b, c, d], [a, d]), [c, b])
        self.assertEqual(assign([a, b], []), [])

    def test_existing_components_and_repeated_pairs(self):
        known = [SimpleNamespace(pair=(1, 4)), SimpleNamespace(pair=(0, 4))]
        a = SimpleNamespace(seed=0, error=.1, pair=(0, 1))
        b = SimpleNamespace(seed=1, error=.2, pair=(1, 2))
        c = SimpleNamespace(seed=2, error=.3, pair=(0, 2))
        d = SimpleNamespace(seed=3, error=.4, pair=(1, 2))
        self.assertEqual(additional(known, [a, b, c, d]), [b])


if __name__ == '__main__':
    unittest.main()
