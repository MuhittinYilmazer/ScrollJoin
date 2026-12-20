"""Synthetic geometry, parity and non-destructive export checks."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import villa
from checked_fill import save
from fill import fill
from PIL import Image
from screen import process
from scrolljoin.patches import load_patch


def plane():
    r, c = np.mgrid[:20, :24]
    return np.stack([100 + c, 200 + r, 300 + 0 * r], axis=-1).astype("f4")


class Checks(unittest.TestCase):
    def test_roundtrip_and_marker(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = plane()
            x[3:7, 2:9] = -1
            x[9:11, 12:14] = -1
            x[9, 11, 0] -= 5
            for i, axis in enumerate("xyz"):
                Image.fromarray(x[..., i]).save(root / (axis + ".tif"))
            (root / "meta.json").write_text(
                json.dumps({"format": "tifxyz", "scale": [1.0, 1.0]})
            )
            out = root / "new"
            report = save(root, out, 1.5)
            self.assertEqual(report["skipped"], 1)
            self.assertEqual(report["retained"], 28)
            self.assertTrue(np.array_equal(load_patch(root).xyz, x))
            with Image.open(out / "inferred.tif") as f:
                self.assertEqual(np.count_nonzero(f), 28)
            with self.assertRaises(FileExistsError):
                save(root, out, 1.5)

    def test_no_change_on_observed_or_border(self):
        x = plane()
        x[0:5, 0:4] = -1
        x[5, 4] = -1
        x[8:16, 11:13] = -1
        x[9, 13:19] = -1
        p, n = villa.biharmonic(x)
        self.assertEqual(n, 22)
        y = x.copy()
        y[8:16, 11:13] = plane()[8:16, 11:13]
        y[9, 13:19] = plane()[9, 13:19]
        np.testing.assert_array_equal(p, y)
        np.testing.assert_array_equal(
            process(x, 1.5, True)[0], process(x, 1.5, False)[0]
        )

    def test_boundary_and_two_directions(self):
        x = plane()
        x[8:11, 8:11] = -1
        x[9, 7, 0] -= 2
        self.assertEqual(len(villa.screened(x, 1.5)[2]), 0)
        x[9, 7, 0] -= 0.01
        x[7, 9, 1] -= 3
        p, n, counts = villa.screened(x, 1.5)
        self.assertEqual(n, 0)
        self.assertEqual(counts.tolist(), [2])
        np.testing.assert_array_equal(p, x)
        for early in (True, False):
            y, _, _ = process(x, 1.5, early)
            np.testing.assert_array_equal(y, x)

    def test_sparse_parity_and_no_leak(self):
        rng = np.random.default_rng(52)
        x = plane() + rng.normal(size=plane().shape).astype("f4") * 0.2
        mask = np.zeros(x.shape[:2], bool)
        mask[3:9, 4:18] = True
        mask[7:13, 5:11] = True
        y = fill(x, mask)
        x[mask] = np.nan
        np.testing.assert_array_equal(y, fill(x, mask))
        z, n = villa.biharmonic(x)
        self.assertEqual(n, mask.sum())
        np.testing.assert_allclose(y, z, atol=0.0001, rtol=0)


if __name__ == "__main__":
    unittest.main()
