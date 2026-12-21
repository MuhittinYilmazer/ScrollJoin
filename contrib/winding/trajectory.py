"""Compare two independent reduced AdamW trajectories, including every update."""

import argparse
from pathlib import Path

import fit
from paired import elapsed, implementations, paired, results, start, write
from train_step import same

BATCHES = (
    "sample_count_winding_model_relative_pairs",
    "sample_count_winding_model_density_pairs",
    "sample_count_tracks_per_step",
    "sample_count_shell_samples",
    "sample_count_regularisation_points",
    "sample_count_minimum_spacing_independent_samples",
    "sample_count_unattached_pcls_per_step",
)


def run(center, modules, base_fit):
    window = fit.Window(Path("data"), center)
    cfg = window.cfg
    if base_fit:
        name, steps, seed = f"base-{center}", 1200, 100000
    else:
        name, steps, seed = str(center), 120, 71300
        defaults = fit.config.Config().as_dict()
        cfg.update({k: round(defaults[k] / 64) for k in BATCHES})
        cfg.update(model_num_flow_stages=2, model_num_flow_integration_steps=3)
    arms = {}
    for arm in modules:
        model = window.model()
        opt, scheduler = fit.optimizer(model, cfg, steps)
        arms[arm] = model, opt, scheduler, fit.StripPool(window.fibers, cfg)
    same(*(arm[0].state_dict() for arm in arms.values()))

    def step(arm, index, seed):
        model, opt, scheduler, fibers = arms[arm]
        t0 = start()
        opt.zero_grad(set_to_none=True)
        terms, metrics = fit.weighted_terms(window, model, fibers, None, index, steps)
        sum(terms.values()).backward()
        model.flow_field.apply_accumulated_field_grad()
        opt.step()
        scheduler.step()
        wall, cpu = elapsed(t0)
        assert len(terms) == 9
        check = results(model, terms, metrics)
        check.update(weights=model.state_dict(), optimizer=opt.state_dict(), lr=scheduler.state_dict())
        return check, wall, cpu

    yield from paired(modules, step, steps, seed, name, collect_every=20 if base_fit else 1)
    from score import model_digest

    for arm, (model, *_) in arms.items():
        print(name, arm, model_digest(model.state_dict()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("center", type=int, choices=(10340, 10604))
    parser.add_argument("--base-fit", action="store_true")
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    write(args.o, run(args.center, implementations(args.candidate), args.base_fit))
