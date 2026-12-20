"""Real paired CPU benchmark. Run from a private, verified spiral work directory."""

import argparse
import gc
import hashlib
import json
import platform
import resource
import statistics
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import fit
import masked_winding
import numpy as np
import torch
import winding_supervision as ws
from inputs import audit, broad

HERE = Path(__file__).resolve().parent
ARMS = {
    "original": ws.get_winding_inference_losses,
    "screened": partial(masked_winding.get_winding_inference_losses, flow_only=False),
}
NAMES = ("dense_spacing_winding_model_relative", "dense_spacing_winding_model_density")
TOL = 1e-5


def compare(left, right):
    if left.keys() != right.keys():
        raise AssertionError("Different outputs")
    diffs = {}
    for name in left:
        a, b = torch.as_tensor(left[name]), torch.as_tensor(right[name])
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise AssertionError(f"Non-finite output for {name}")
        err = (a - b).abs()
        diffs[name] = float(err.max())
        torch.testing.assert_close(
            a, b, atol=TOL, rtol=TOL, msg=lambda s, name=name: name + "\n" + s
        )
    return diffs


def parity(a, b):
    if len(a["trace"]) != len(b["trace"]) or not all(
        torch.equal(left, right) for left, right in zip(a["trace"], b["trace"])
    ):
        raise AssertionError("Different inputs, validity masks or RNG state")
    return {k: compare(a[k], b[k]) for k in ("loss", "grad", "metrics")}


def stats(rows):
    output = {}
    for label in ("process_ms", "wall_ms"):
        a, b = [[r[key][label] for r in rows] for key in ARMS]
        output[label] = {
            "original_median": statistics.median(a),
            "screened_median": statistics.median(b),
            "median_paired_speedup": statistics.median(x / y for x, y in zip(a, b)),
            "faster": sum(x > y for x, y in zip(a, b)),
        }
    return output


def step(model, window, fn, seed, log):
    model.zero_grad(set_to_none=True)
    cfg = window.cfg
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    residual = ws._component_residual
    observed = []

    def record(spiral, points, target, *args):
        result = residual(spiral, points, target, *args)
        observed.extend((points, target, result[1]))
        return result

    with patch.object(ws, "_component_residual", record):
        t0, c0 = time.perf_counter(), time.process_time()
        losses, metrics = fn(
            model.get_slice_to_spiral_transform(),
            model.get_dr_per_winding(),
            window.rays,
            window.shell,
            cfg,
            cfg["z_begin"],
            cfg["z_end"],
            generator=gen,
            with_metrics=log,
        )
        total = (
            losses[NAMES[0]] * cfg["loss_weight_dense_spacing"]
            + losses[NAMES[1]] * cfg["loss_weight_dense_spacing_density"]
        )
        total.backward()
        model.flow_field.apply_accumulated_field_grad()
        proc, wall = time.process_time() - c0, time.perf_counter() - t0
    if len(observed) != 6:
        raise AssertionError("Expected relative and adjacent draws")
    return {
        "trace": observed + [gen.get_state(), torch.get_rng_state()],
        "loss": {k: v.detach() for k, v in losses.items()},
        "metrics": metrics,
        "grad": {k: p.grad.clone() for k, p in model.named_parameters()},
        "times": {"process_ms": proc * 1000, "wall_ms": wall * 1000},
    }


def run(case):
    if case == "broad":
        window = broad()
        model = fit.new_model(window.axis, window.cfg)
        with torch.no_grad():
            torch.manual_seed(64390)
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 1e-4)
        state = "initialization plus iid N(0, 1e-4 std) perturbation"
    else:
        window = fit.Window(Path("data"), int(case))
        model = window.model()
        state = f"{case}-1-base.pt"
        model.load_state_dict(
            torch.load(Path("runs") / state, map_location="cpu", weights_only=True)["model"]
        )
    cfg = window.cfg
    cfg.update(
        sample_count_winding_model_relative_pairs=4096,
        sample_count_winding_model_density_pairs=4096,
    )
    counts = audit(window)
    print(case, counts, flush=True)
    rows, errors = [], {}
    for i in range(-2, 8):
        seed = 6000 + i
        order = list(ARMS)[:: 1 if i % 2 == 0 else -1]
        log = i < 0
        gc.collect()
        pair = {arm: step(model, window, ARMS[arm], seed, log) for arm in order}
        diff = parity(pair["original"], pair["screened"])
        for group, items in diff.items():
            dst = errors.setdefault(group, {})
            for name, value in items.items():
                dst[name] = max(dst.get(name, 0.0), value)
        row = dict(seed=seed, first=order[0], **{k: v["times"] for k, v in pair.items()})
        print(case, row, diff["grad"], flush=True)
        if i >= 0:
            rows.append(row)
        del pair
    summary = stats(rows)
    process, wall = summary["process_ms"], summary["wall_ms"]
    return {
        "case": case,
        "z_range": [cfg["z_begin"], cfg["z_end"]],
        "model_state": state,
        "stages": cfg["model_num_flow_stages"],
        "steps": cfg["model_num_flow_integration_steps"],
        "flow_resolution": cfg["model_flow_voxel_resolution"],
        "gap_resolution": cfg["model_gap_expander_logit_resolution"],
        "shell": getattr(window, "support", None),
        "mask_audit": counts,
        "draws_per_component": 4096,
        "max_abs_diff": errors,
        "equal_draws_masks_rng": True,
        "summary": summary,
        "pairs": rows,
        "primary_gate": (
            process["median_paired_speedup"] >= 1.1
            and wall["median_paired_speedup"] > 1.0
            and wall["faster"] >= 6
        )
        if case == "broad"
        else None,
    }


def metadata():
    return {
        "protocol_sha256": hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "cpu": platform.machine(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "threads": torch.get_num_threads(),
        "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("broad", "10340", "10604"))
    parser.add_argument("-o", type=Path, required=True)
    parser.add_argument("--flow-only", action="store_true")
    args = parser.parse_args()
    if args.flow_only:
        ARMS["screened"] = masked_winding.get_winding_inference_losses
    data = run(args.case)
    if args.flow_only:
        if any(value for diffs in data["max_abs_diff"].values() for value in diffs.values()):
            raise AssertionError("Flow-only replay differs from the original")
        data.update(primary_gate=None, mode="flow_only")
    data.update(metadata())
    args.o.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
