"""Test the bounded fiber reader and a real four-step paired fit without any references."""

import argparse
import contextlib
import hashlib
import io
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from fiber import blocks, fiber_strips
from fit import Window, read_strips, train
from rows import match, snap

import losses
import tracks
from winding_supervision import WindingInferenceStore


def digest(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def captured_train(window, extra, include_added=False):
    """Confirm common draws, including those after a changed gradient and in the DT stage."""
    trace = []
    get_tracks = tracks._sample_prepared_track_points
    get_ray = WindingInferenceStore._materialize
    choose_strips = losses._choose_pcl_indices

    def sampled(*args, **kwargs):
        out = get_tracks(*args, **kwargs)
        trace.append(("track", digest(out["sampled_scroll"])))
        return out

    def ray(*args, **kwargs):
        out = get_ray(*args, **kwargs)
        trace.append(("ray", digest(out["points"]), digest(out["target"])))
        return out

    def strips(pool, *args, **kwargs):
        out = choose_strips(pool, *args, **kwargs)
        if len(pool["all"]) == len(window.fibers):
            trace.append(("fibers", digest(out)))
        elif include_added:
            trace.append(("additional", digest(out)))
        return out

    with (
        mock.patch.object(tracks, "_sample_prepared_track_points", sampled),
        mock.patch.object(WindingInferenceStore, "_materialize", ray),
        mock.patch.object(losses, "_choose_pcl_indices", strips),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        state = train(window, extra, seed=1, steps=4).state_dict()
    return trace, state


class FitTests(unittest.TestCase):
    def test_control_matching(self):
        # The first row wins the distance tie and cannot be used twice.
        x = np.arange(21)
        line = np.column_stack((x * 0, x * 0, x))
        a, b = line + [0, 1, 0], line - [0, 1, 0]
        group = line[2:19:4]
        repeats = [group, group]
        selected, _ = match(repeats, [a, b])
        np.testing.assert_array_equal(selected[0], a[2:19:4])
        np.testing.assert_array_equal(selected[1], b[2:19:4])
        np.testing.assert_array_equal(snap(x, np.array([1.5, 2.8, 5.5])), [1, 3, 5])
        with self.assertRaises(ValueError):
            match(repeats, [a])

    def test_matched_control_draws(self):
        if not ROW_CHECK:
            self.skipTest("Optional row-control data check")
        for z in (10340, 10604):
            window = Window(ROOT, z)
            anchors = read_strips(ROOT / f"joins-{z}.npz")
            rows = read_strips(ROOT / f"rows-{z}.npz")
            self.assertEqual(list(map(len, anchors)), list(map(len, rows)))
            paired = [captured_train(window, p, True)[0] for p in (anchors, rows)]
            self.assertEqual(*paired)
            self.assertEqual(len(paired[0]), 4 * 5)

    def test_block_axes_and_units(self):
        xyz = np.array(
            [[1001, 2002, 41001], [1002, 2001, 41002], [1004, 2003, 41003]], dtype="<f8"
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.db"
            con = sqlite3.connect(path)
            try:
                con.execute("pragma page_size=4096")
                con.execute(
                    "create table blocks(id integer primary key, fiber_id integer, first_segment integer, points blob)"
                )
                con.execute("insert into blocks values (1,145,0,?)", (xyz.tobytes(),))
                con.commit()
            finally:
                con.close()
            items = list(blocks(path.read_bytes()))
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0][:2], (145, 0))
        np.testing.assert_array_equal(items[0][2], xyz[:, ::-1] / 4.0)

    def test_bad_lengths(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.npz"
            np.savez(path, lengths=[1, 4], points=np.zeros((5, 3)))
            with self.assertRaises(ValueError):
                read_strips(path)

    def test_real_inputs(self):
        for z, n, m in [(10340, 407, 936), (10604, 110, 246)]:
            fibers = fiber_strips(ROOT, z)
            self.assertEqual((len(fibers), sum(map(len, fibers))), (n, m))
        window = Window(ROOT, 10340)
        extra = read_strips(ROOT / "joins-10340.npz")
        self.assertEqual((len(extra), sum(map(len, extra))), (41, 421))
        base, model_a = captured_train(window, [])
        joined, model_b = captured_train(window, extra)
        self.assertEqual(base, joined)
        self.assertEqual(len(base), 4 * 4)
        self.assertTrue(
            all(torch.isfinite(x).all() for x in [*model_a.values(), *model_b.values()])
        )
        self.assertTrue(
            any(not torch.equal(value, model_b[key]) for key, value in model_a.items())
        )


ROOT = Path("data")
ROW_CHECK = False
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--row-control", action="store_true")
    options = parser.parse_args()
    ROOT = options.root
    ROW_CHECK = options.row_control
    unittest.main(argv=["verify"], verbosity=2)
