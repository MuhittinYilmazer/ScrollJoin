"""Reuse the adapter's fixtures to exercise the applied patch without scroll data."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from check import invoke
from flow_fields import CartesianFlowField
from paired import implementations
from train_step import same
from transforms import IntegratedFlowDiffeomorphism


def run(path):
    modules = implementations(path)
    calls = [module.get_winding_inference_losses for module in modules.values()]
    for counts in ((17, 19), (0, 19), (17, 0), (0, 0)):
        for log in (False, True):
            for mode, capture in (("mixed", False), ("mixed", True), ("accept", False), ("reject", False)):
                left, right = [invoke(fn, mode, counts=counts, capture=capture, log=log) for fn in calls]
                same(left[:-1], right[:-1])
                if mode == "mixed" and sum(counts) and not capture:
                    assert right[-1][0] < left[-1][0]
                else:
                    assert right[-1] == left[-1]

    flow = IntegratedFlowDiffeomorphism(
        CartesianFlowField((6, 6, 6)), torch.zeros(3), torch.ones(3), 1, "rk4"
    )
    transform = torch.distributions.ComposeTransform([flow.inv])
    helper = modules["patched"]._transform_pairs
    with patch.object(flow, "_inverse", side_effect=lambda x: x) as inverse:
        for dtype, device, nonfinite in (
            (torch.float32, "meta", False),
            (torch.float64, "cpu", False),
            (torch.float32, "cpu", True),
        ):
            points = torch.ones(4, 2, 3, dtype=dtype, device=device)
            if nonfinite:
                points[3, 1, 1] = float("nan")
            shell = torch.tensor([True, True, False, False], device=device)
            helper(transform, points, shell, 0, 2)
            assert inverse.call_args.args[0].shape == (8, 3)
    print("32 paired fixture cases and 3 delegation checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    run(parser.parse_args().candidate)
