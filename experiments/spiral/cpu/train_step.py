"""Follow two independent optimizer trajectories, checking every step on CPU."""

import argparse
import gc
import json
import time
from pathlib import Path
from unittest.mock import patch

import fit
import masked_winding
import numpy as np
import torch
import winding_supervision as ws
from benchmark import ARMS, metadata, stats


def same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, torch.Tensor):
        assert torch.isfinite(a).all() and torch.equal(a, b)
    else:
        assert a == b


class Arm:
    def __init__(self, window, fn):
        self.fn = fn
        self.model = window.model()
        self.opt, self.scheduler = fit.optimizer(self.model, window.cfg, 10)
        self.fibers = fit.StripPool(window.fibers, window.cfg)

    def step(self, window, step):
        seed = 71300 + step
        torch.manual_seed(seed)
        np.random.seed(seed)
        sampled = []
        materialize = ws.WindingInferenceStore._materialize
        tracks = fit.tracks._sample_prepared_track_points

        def points(*args, **kwargs):
            draw = materialize(*args, **kwargs)
            sampled.extend((draw["points"], draw["target"]))
            return draw

        def trace(*args, **kwargs):
            draw = tracks(*args, **kwargs)
            sampled.append(draw["sampled_scroll"])
            return draw

        with (
            patch.object(fit, "get_winding_inference_losses", self.fn),
            patch.object(ws.WindingInferenceStore, "_materialize", points),
            patch.object(fit.tracks, "_sample_prepared_track_points", trace),
        ):
            t0, c0 = time.perf_counter(), time.process_time()
            self.opt.zero_grad(set_to_none=True)
            terms, metrics = fit.weighted_terms(window, self.model, self.fibers, None, step, 10)
            sum(terms.values()).backward()
            self.model.flow_field.apply_accumulated_field_grad()
            self.opt.step()
            self.scheduler.step()
            cpu, wall = time.process_time() - c0, time.perf_counter() - t0
        assert len(sampled) == 5
        self.check = {
            "sampled": sampled,
            "metrics": metrics,
            "loss": {k: v.detach() for k, v in terms.items()},
            "params": self.model.state_dict(),
            "grad": {k: p.grad for k, p in self.model.named_parameters()},
            "optimizer": self.opt.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "rng": [np.random.get_state(), torch.get_rng_state()],
        }
        return {"process_ms": 1000 * cpu, "wall_ms": 1000 * wall}


def run(center):
    window = fit.Window(Path("data"), center)
    cfg = window.cfg
    base = fit.config.Config().as_dict()
    counts = {
        k: round(base[k] / 64)
        for k in (
            "sample_count_winding_model_relative_pairs",
            "sample_count_winding_model_density_pairs",
            "sample_count_tracks_per_step",
            "sample_count_shell_samples",
            "sample_count_regularisation_points",
            "sample_count_minimum_spacing_independent_samples",
            "sample_count_unattached_pcls_per_step",
        )
    }
    cfg.update(counts)
    cfg.update(model_num_flow_stages=2, model_num_flow_integration_steps=3)
    arms = {
        "original": Arm(window, ARMS["original"]),
        "screened": Arm(window, masked_winding.get_winding_inference_losses),
    }
    same(arms["original"].model.state_dict(), arms["screened"].model.state_dict())
    rows = []
    for i in range(10):
        order = list(arms)[:: 1 if i % 2 == 0 else -1]
        gc.collect()
        pair = {k: arms[k].step(window, i) for k in order}
        same(arms["original"].check, arms["screened"].check)
        check = arms["original"].check
        row = dict(step=i, first=order[0], track_points=len(check["sampled"][0]), **pair)
        print(center, row, flush=True)
        if i >= 2:
            rows.append(row)
    return dict(
        center=center,
        mode="flow_only",
        paired_steps=10,
        timing_warmups=2,
        counts=counts,
        stages=2,
        rk4_steps=3,
        flow_resolution=cfg["model_flow_voxel_resolution"],
        gap_resolution=cfg["model_gap_expander_logit_resolution"],
        dt_from_step=8,
        terms=list(check["loss"]),
        torch_equal_checks=list(check),
        summary=stats(rows),
        pairs=rows,
        **metadata(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("center", type=int, choices=(10340, 10604))
    cli.add_argument("-o", type=Path, required=True)
    args = cli.parse_args()
    args.o.write_text(json.dumps(run(args.center), indent=2, allow_nan=False) + "\n")
