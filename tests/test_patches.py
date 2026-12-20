import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scrolljoin.patches import Patch, densify, intersect, load_patch, slice_patch


def plane(rows=3, cols=7):
    r, c = np.indices((rows, cols))
    return np.stack((100+c, 32+r, 7+r), axis=2).astype(float)


def patch(xyz):
    return Patch(xyz, np.ones(xyz.shape[:2], bool), (1., 1.))


class IntersectionTests(unittest.TestCase):
    def test_plane_axis_order_half_open_and_determinism(self):
        p = patch(plane())
        for z in (7., 7.25, 8., 8.75):
            lines = intersect(p, z)
            self.assertEqual(len(lines), 1)
            points = lines[0]
            np.testing.assert_array_equal(points, intersect(p, z)[0])
            np.testing.assert_allclose(points[:, 0], 32 + z - 7)
            np.testing.assert_array_equal(sorted(points[[0, -1], 1]), [100, 106])
            self.assertTrue(np.all(np.linalg.norm(np.diff(points, axis=0), axis=1) > 0))
        self.assertEqual(intersect(p, 9), [])
        self.assertEqual(intersect(p, 6), [])
        flat = plane()
        flat[..., 2] = 8
        self.assertEqual(intersect(patch(flat), 8), [])

    def test_holes_and_bad_sentinels(self):
        for bad in [(0, np.nan), (1, np.inf), (2, -1.), (2, 0.)]:
            a = plane()
            a[0, 3, bad[0]] = bad[1]
            curves = intersect(patch(a), 7.5)
            self.assertEqual(len(curves), 2)
            self.assertEqual(sorted((x[:, 1].min(), x[:, 1].max()) for x in curves),
                             [(100., 102.), (104., 106.)])

    def test_four_corners_and_jumps(self):
        p = patch(plane(rows=2, cols=2))
        p.valid[0, 0] = False
        self.assertEqual(intersect(p, 7.5), [])
        a = plane()
        a[:, 3:, 0] += 70
        self.assertEqual(len(intersect(patch(a), 7.5)), 2)
        self.assertEqual(len(intersect(patch(a), 7.5, max_edge=75)), 1)
        self.assertEqual(intersect(patch(a), 7.5, max_edge=.2), [])
        with self.assertRaises(ValueError):
            intersect(patch(a), 7.5, max_edge=0)
        with self.assertRaises(ValueError):
            intersect(patch(a), np.nan)

    def test_close_curves_stay_separate(self):
        a = plane(rows=3, cols=5)
        a[2, :, 2] = 7
        a[:, :, 1] *= .01
        result = intersect(patch(a), 7.5)
        self.assertEqual(len(result), 2)
        self.assertLess(abs(result[1][0, 0] - result[0][0, 0]), .02)
        for line in result:
            self.assertAlmostEqual(np.ptp(line[:, 0]), 0.)

    def test_closed_contour(self):
        a = plane(rows=3, cols=3)
        a[..., 2] = 7
        a[1, 1, 2] = 8
        loop, = intersect(patch(a), 7.5)
        np.testing.assert_array_equal(loop[0], loop[-1])
        self.assertEqual(len(loop), 7)

    def test_exact_vertex_branch(self):
        a = plane(rows=3, cols=3)
        a[..., 2] = [[7, 8, 7], [7, 7, 7], [7, 8, 7]]
        curves = intersect(patch(a), 7)
        self.assertEqual(len(curves), 4)
        for line in curves:
            self.assertTrue(any(np.array_equal(end, [33., 101.]) for end in line[[0, -1]]))

    def test_diagonal_touch_at_mask_hole(self):
        a = plane(rows=3, cols=3)
        a[..., 2] = [[7, 8, 8], [6, 7, 8], [6, 6, 7]]
        p = patch(a)
        p.valid[0, 2] = p.valid[2, 0] = False
        self.assertEqual(len(intersect(p, 7)), 2)

    def test_densify_preserves_original_corners(self):
        path = np.array([[0., 0.], [3., 0.], [3., 5.]])
        dense = densify(path, spacing=.9)
        self.assertLessEqual(np.linalg.norm(np.diff(dense, axis=0), axis=1).max(), .9)
        self.assertTrue(np.any((dense == [3., 0.]).all(axis=1)))
        np.testing.assert_array_equal(dense[[0, -1]], path[[0, -1]])
        with self.assertRaises(ValueError):
            densify(path, 0)

    def test_reader_and_higher_resolution_mask(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest('Pillow is needed for the temporary TIFF fixture')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            meta = {'format': 'tifxyz', 'scale': [1., 1.],
                    'bbox': [[200, 300, 400], [210, 310, 410]]}
            (folder / 'meta.json').write_text(json.dumps(meta))
            for i, name in enumerate('xyz'):
                Image.fromarray(plane()[..., i].astype('f4')).save(folder / f'{name}.tif')
            p = load_patch(folder)
            np.testing.assert_allclose(p.xyz, plane())
            self.assertEqual(len(slice_patch(folder, 7.5)), 1)
            mask = np.full((6, 14, 3), 255, dtype=np.uint8)
            mask[1, 7, 0] = 254
            mask[..., 1] = 0
            Image.fromarray(mask).save(folder / 'mask.tif')
            self.assertEqual(len(slice_patch(folder, 7.5)), 2)
            Image.fromarray(mask[:, :-1]).save(folder / 'mask.tif')
            with self.assertRaises(ValueError):
                load_patch(folder)
            (folder / 'mask.tif').write_bytes(b'')
            with self.assertRaises((OSError, ValueError)):
                load_patch(folder)


if __name__ == '__main__':
    unittest.main()
