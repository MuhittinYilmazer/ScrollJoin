"""Tests for the optional, local CT backdrop renderer."""

import base64
from io import BytesIO
import unittest

import numpy as np
from PIL import Image

from scrolljoin.backdrop import backdrop


def review_case():
    path = np.column_stack((np.linspace(130, 150, 257),
                            np.linspace(170, 200, 257)))
    return {"path": path.tolist(), "z": 1}


def png(uri):
    prefix = "data:image/png;base64,"
    if not uri.startswith(prefix):
        raise AssertionError("backdrop URI is not a PNG data URI")
    return Image.open(BytesIO(base64.b64decode(uri[len(prefix):])))


class BackdropTests(unittest.TestCase):
    def test_crop_is_voxel_aligned_and_keeps_100_voxel_context(self):
        volume = np.arange(2 * 600 * 800, dtype=np.uint16).reshape(2, 600, 800)
        result = backdrop(review_case(), volume)

        self.assertEqual((result["x"], result["y"]), (69.5, 29.5))
        self.assertEqual((result["w"], result["h"]), (231, 221))
        with png(result["uri"]) as image:
            self.assertEqual(image.mode, "L")
            self.assertEqual(image.size, (231, 221))

    def test_context_is_clipped_at_volume_edges(self):
        volume = np.zeros((1, 300, 400), dtype=np.uint8)
        case = {"path": [[1, 2]] * 257, "z": 0}
        result = backdrop(case, volume)

        self.assertEqual((result["x"], result["y"]), (-0.5, -0.5))
        self.assertEqual((result["w"], result["h"]), (103, 102))
        with png(result["uri"]) as image:
            self.assertEqual(image.size, (103, 102))

    def test_uint8_and_finite_float_are_rendered(self):
        yy, xx = np.mgrid[:600, :800]
        cases = (
            ((yy + 2 * xx) % 256).astype(np.uint8),
            (yy.astype(np.float32) + xx.astype(np.float32) / 2),
        )
        for volume in cases:
            with self.subTest(dtype=volume.dtype):
                result = backdrop({**review_case(), "z": 0}, volume[np.newaxis, ...])
                with png(result["uri"]) as image:
                    self.assertEqual(image.size, (231, 221))
                    self.assertEqual(image.mode, "L")

    def test_rejects_bad_z_shape_nonfinite_and_out_of_bounds_paths(self):
        volume = np.zeros((2, 600, 800), dtype=np.uint8)
        case = review_case()

        for bad_z in (-1, 2, 1.5, True):
            with self.subTest(z=bad_z), self.assertRaises(ValueError):
                backdrop({**case, "z": bad_z}, volume)

        with self.assertRaisesRegex(ValueError, "shape"):
            backdrop({**case, "path": case["path"][:-1]}, volume)

        out_of_bounds = [list(point) for point in case["path"]]
        out_of_bounds[0][0] = -0.01
        with self.assertRaisesRegex(ValueError, "outside source"):
            backdrop({**case, "path": out_of_bounds}, volume)

        nonfinite = [list(point) for point in case["path"]]
        nonfinite[3][1] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            backdrop({**case, "path": nonfinite}, volume)

    def test_float_plane_must_be_finite_and_nonconstant(self):
        case = review_case()
        constant = np.ones((2, 600, 800), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "nonconstant"):
            backdrop(case, constant)

        nonfinite = constant.copy()
        nonfinite[1, 100, 100] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            backdrop(case, nonfinite)


if __name__ == "__main__":
    unittest.main()
