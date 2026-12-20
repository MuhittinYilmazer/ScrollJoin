"""No CT or ray download needed. Requires the pinned Villa source directory."""

import unittest
from contextlib import nullcontext
from unittest.mock import patch

import fit
import loss_maps
import masked_winding
import torch
import winding_supervision as ws
from transforms import IntegratedFlowDiffeomorphism


class Rays:
    def __init__(self, mode):
        self.mode = mode

    def sample_relative(self, n, *args, generator=None):
        p = torch.rand((n, 2, 3), generator=generator)
        p[..., 1:] = p[..., 1:] * 200 + 500
        p[..., 0] = 10340
        if self.mode == "mixed":
            p[1::4, 0, 0] = 10360  # at the excluded upper boundary
            p[2::4, 1, 0] = 10319
            p[3::4, 1, 0] = 10320  # at the included lower boundary
        target = torch.ones(n)
        target[::9] = 0
        return {"points": p, "target": target}

    sample_adjacent = sample_relative

    def lookup(self, points):
        z = points[..., 0]
        valid = torch.full_like(z, self.mode != "reject", dtype=torch.bool)
        radius, measured = torch.ones_like(z), torch.ones_like(z)
        if self.mode == "mixed":
            valid[4::8, 0] = False
            measured[7::8] = 2
        return radius, measured, radius, valid


class Samples:
    def __init__(self):
        self.rows = []

    def record(self, name, points, residuals, valid, **kwargs):
        self.rows.append((name, points.detach(), residuals.detach(), valid))


def invoke(fn, mode, counts=(17, 19), capture=False, log=True):
    cfg = fit.configuration(10340)
    cfg.update(
        sample_count_winding_model_relative_pairs=counts[0],
        sample_count_winding_model_density_pairs=counts[1],
    )
    axis = torch.zeros(40, 3)
    axis[:, 0] = torch.arange(10320, 10360)
    model = fit.new_model(axis, cfg)
    source = Rays(mode)
    rng = torch.Generator().manual_seed(1951)
    sample = Samples()
    lengths = []
    original = IntegratedFlowDiffeomorphism._inverse

    def track(self, points):
        lengths.append(len(points))
        return original(self, points)

    with (
        patch.object(IntegratedFlowDiffeomorphism, "_inverse", track),
        loss_maps.capture_loss_maps(sample) if capture else nullcontext(),
    ):
        losses, metrics = fn(
            model.get_slice_to_spiral_transform(),
            model.get_dr_per_winding(),
            source,
            source,
            cfg,
            10320,
            10360,
            generator=rng,
            with_metrics=log,
        )
        if sum(counts):
            sum(losses.values()).backward()
            model.flow_field.apply_accumulated_field_grad()
    tensors = list(losses.values()) + [rng.get_state()]
    tensors.extend(p.grad for p in model.parameters() if p.grad is not None)
    for _, coords, residual, valid in sample.rows:
        tensors.extend((coords, residual, valid))
    return metrics, [r[0] for r in sample.rows], tensors, lengths


class Check(unittest.TestCase):
    def compare(self, *args, **kwargs):
        a = invoke(ws.get_winding_inference_losses, *args, **kwargs)
        b = invoke(masked_winding.get_winding_inference_losses, *args, **kwargs)
        self.assertEqual(a[:2], b[:2])
        self.assertEqual(len(a[2]), len(b[2]))
        for x, y in zip(a[2], b[2]):
            self.assertTrue(torch.equal(x, y))
        return a[-1], b[-1]

    def test_mixed(self):
        for counts in ((17, 19), (17, 0), (0, 19)):
            for log in (False, True):
                a, b = self.compare("mixed", counts=counts, log=log)
                self.assertLess(b[0], a[0])

    def test_no_partial_mask(self):
        for mode in ("accept", "reject"):
            self.assertEqual(*self.compare(mode))
        self.assertEqual(*self.compare("mixed", counts=(0, 0)))

    def test_recorder_gets_original_samples(self):
        a, b = self.compare("mixed", capture=True)
        self.assertEqual(a, b)
        self.assertEqual(b, [72])

    def test_non_cpu_delegates(self):
        transform, shell = object(), object()
        with patch.object(masked_winding, "_original", return_value="baseline") as original:
            result = masked_winding.get_winding_inference_losses(
                transform,
                torch.empty((), device="meta"),
                None,
                shell,
                {},
                0,
                1,
            )
            self.assertEqual(result, "baseline")
            self.assertIs(original.call_args.args[0], transform)
            self.assertIs(original.call_args.args[3], shell)


if __name__ == "__main__":
    unittest.main(verbosity=2)
