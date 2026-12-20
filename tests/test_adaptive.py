"""Protocol checks for natural-end adaptive horizon selection."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from scrolljoin import adaptive, flow, natural


class StraightField:
    """Analytic five-plane stand-in with a chosen support cutoff."""
    def __init__(self, flow_cutoff=1088, ribbon_cutoff=1024):
        self.cutoff = {"flow": flow_cutoff, "ribbon": ribbon_cutoff}
        self.calls = []

    def _walk(self, tail, tip, mode, *, length=1024):
        tail = np.asarray(tail, float)
        tip = np.asarray(tip, float)
        self.calls.append((mode, length))
        steps = length // 4
        direction = tip - tail
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        offsets = np.arange(steps + 1)[None, :, None] * 4.0
        path = tip[:, None, :] + offsets * direction[:, None, :]
        support = np.ones((len(tip), steps), float)
        if length > self.cutoff[mode]:
            support[:] = 0.0
        return path, support


def _starts():
    points = np.column_stack((np.zeros(1601), np.arange(1601, dtype=float)))
    address = np.arange(len(points), dtype=float)
    ref = natural.ReferenceLine(points, address, cKDTree(points), "synthetic")
    offsets = np.arange(0, 1025, 4, dtype=float)
    target = np.column_stack((np.zeros(len(offsets)), 16. + offsets))[None]
    return natural.Starts(
        tail=np.array([[0., 0.]]), tip=np.array([[0., 16.]]), target=target,
        reference_id=np.array([0], np.int32), reference_index=np.array([16], np.int32),
        reference_sign=np.array([1], np.int8), endpoint_id=np.array([[0, 1]]),
        references=(ref,), coverage={"eligible": 1})


class TestAdaptive(unittest.TestCase):
    def test_fixed_1024_matches_existing_flow_diagnostics(self):
        field, starts = StraightField(), _starts()
        path, reverse, support = flow.review_walk(field, starts.tail, starts.tip)
        our_path, our_reverse, our_support, gate = adaptive._walk_at_length(
            field, starts, "flow", 1024, corrected=True)
        np.testing.assert_allclose(our_path, path)
        np.testing.assert_allclose(our_reverse, reverse)
        np.testing.assert_allclose(our_support, support)
        self.assertEqual(gate.tolist(), [True])

    def test_adaptive_chooses_longest_accepted_without_labels(self):
        field = StraightField(flow_cutoff=576, ribbon_cutoff=256)
        starts = _starts()
        flow_row = adaptive._summarize_mode(field, starts, "flow", True)
        raw_row = adaptive._summarize_mode(field, starts, "ribbon", False)
        self.assertEqual(flow_row["selected_horizons"],
                         {"256": 0, "512": 1, "1024": 0})
        self.assertEqual(raw_row["selected_horizons"],
                         {"256": 1, "512": 0, "1024": 0})
        self.assertEqual(flow_row["adaptive_target_span"]["strict_hits"], 1)
        self.assertEqual(flow_row["adaptive_target_span"]["strict_span_voxels"], 512)
        self.assertEqual(flow_row["fixed_1024"]["gate_accepted"], 0)
        self.assertEqual(raw_row["adaptive_target_span"]["strict_span_voxels"], 256)

    def test_mesh_labels_do_not_change_selected_horizon(self):
        field, starts = StraightField(flow_cutoff=576), _starts()
        first = adaptive._summarize_mode(field, starts, "flow", True)
        starts.target[:] = 10000.0
        second = adaptive._summarize_mode(field, starts, "flow", True)
        self.assertEqual(first["selected_horizons"], second["selected_horizons"])
        self.assertNotEqual(first["adaptive_target_span"]["strict_hits"],
                            second["adaptive_target_span"]["strict_hits"])


if __name__ == "__main__":
    unittest.main()
