import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scrolljoin.shortcut import check, record, run


HAIRPIN = np.array([[0., 0.], [0., 1800.], [8., 1800.], [8., 0.]])


class ShortcutTests(unittest.TestCase):
    def test_ties_and_reversal(self):
        counts = dict(local=0, distant=0, tie=0)
        for pair in ((1., 1.), (1., 2.), (2., 1.)):
            record(counts, *pair)
        self.assertEqual(counts, dict(local=1, distant=1, tie=1))

    def test_hairpin_shortcut(self):
        result = check([HAIRPIN])
        self.assertGreater(result['paired'], 3)
        self.assertGreater(result['both_geometry_pass'], 0)
        self.assertEqual(sum(result['chord'].values()), result['paired'])
        for key in ('chord_on_both', 'geometry_on_both'):
            self.assertEqual(sum(result[key].values()), result['both_geometry_pass'])
            self.assertEqual(result[key]['local'], result['both_geometry_pass'])

    def test_center_counts_without_trace_data(self):
        with tempfile.TemporaryDirectory() as folder:
            for i in range(3):
                np.savez(Path(folder) / f'input-{i}.npz', z=np.arange(5)+10*i)
            with patch('scrolljoin.shortcut.load_patch', return_value=None), \
                    patch('scrolljoin.shortcut.intersect', side_effect=[[], [HAIRPIN], []]):
                result = run(Path(folder).glob('*.npz'), [folder])
            self.assertEqual(result['centers'], 3)
            self.assertEqual(result['contributing_centers'], 1)
            self.assertEqual(result['largest_center'], result['paired'])
            self.assertEqual(result['largest_two_combined'], result['paired'])

    def test_reject_duplicates_and_mixed_volumes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scan-2.npz'
            np.savez(path, z=np.arange(5))
            with self.assertRaisesRegex(ValueError, 'Duplicate center'):
                run([path, path], [folder])
            with self.assertRaisesRegex(ValueError, 'Duplicate patch'):
                run([path], [folder, folder])
            with self.assertRaisesRegex(ValueError, 'Mixed volume'):
                run([path, Path('other-3.npz')], [folder])


if __name__ == '__main__':
    unittest.main()
