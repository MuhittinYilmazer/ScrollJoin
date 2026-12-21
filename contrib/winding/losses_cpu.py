"""Paired winding loss and backward, at a fixed nonzero model state."""

import argparse
from pathlib import Path

import fit
import torch
from inputs import broad
from paired import elapsed, implementations, paired, results, start, write

# A threshold of zero trusts extrapolated shell bins. Only the stress tests
# vary it. Each pair of implementations receives the same confidence setting.
CASES = [
    ("tiny", 4, 0.25, None),
    ("small", 64, 0.25, None),
    ("medium", 512, 0.25, None),
    ("broad", 4096, 0.25, None),
    ("large", 16384, 0.25, None),
    ("one-step", 4096, 0.25, 1),
    ("dense", 4096, 0.0, None),
    ("rejected", 4096, 1.0, None),
]


def initialize(modules):
    window = broad()
    models = {}
    for arm in modules:
        model = fit.new_model(window.axis, window.cfg)
        with torch.no_grad():
            torch.manual_seed(64390)
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 1e-4)
        models[arm] = model
    return window, models


def runner(window, models, count, confidence, truncate):
    cfg = window.cfg
    cfg.update(
        sample_count_winding_model_relative_pairs=count,
        sample_count_winding_model_density_pairs=count,
        shell_min_confidence=confidence,
    )

    def step(arm, index, seed):
        model = models[arm]
        model.zero_grad(set_to_none=True)
        gen = torch.Generator().manual_seed(seed)
        t0 = start()
        losses, metrics = fit.get_winding_inference_losses(
            model.get_slice_to_spiral_transform(truncate_at_step=truncate),
            model.get_dr_per_winding(), window.rays, window.shell, cfg,
            cfg["z_begin"], cfg["z_end"], generator=gen, with_metrics=index < 2,
        )
        total = (
            losses["dense_spacing_winding_model_relative"] * cfg["loss_weight_dense_spacing"]
            + losses["dense_spacing_winding_model_density"] * cfg["loss_weight_dense_spacing_density"]
        )
        total.backward()
        model.flow_field.apply_accumulated_field_grad()
        wall, cpu = elapsed(t0)
        check = results(model, losses, metrics)
        check.update(generator=gen.get_state())
        return check, wall, cpu

    return step


def profile(window, models, modules):
    from unittest.mock import patch

    step = runner(window, models, 4096, 0.25, None)
    for arm in modules:
        with patch.object(fit, "get_winding_inference_losses", modules[arm].get_winding_inference_losses):
            step(arm, 2, 6000)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as stats:
                step(arm, 2, 6000)
        by_time = sorted(stats.key_averages(), key=lambda op: -op.self_cpu_time_total)
        for op in by_time[:10]:
            yield dict(arm=arm, operator=op.key, calls=op.count,
                       self_ms=round(op.self_cpu_time_total / 1000, 4))


def run(args):
    modules = implementations(args.candidate)
    torch.set_num_threads(args.threads)
    assert torch.get_num_threads() == args.threads
    window, models = initialize(modules)
    if args.profile:
        yield from profile(window, models, modules)
        return
    for name, count, confidence, truncate in CASES:
        if args.threads == 2:
            if name not in ("broad", "dense"):
                continue
            name += "-2t"
        step = runner(window, models, count, confidence, truncate)
        yield from paired(modules, step, 14, 5998, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    write(args.o, run(args))
