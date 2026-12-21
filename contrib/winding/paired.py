"""Replay a locally patched Villa module against the verified original on CPU."""

import csv
import gc
import hashlib
import importlib.util
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import fit
import numpy as np
import torch
import winding_supervision as original
from train_step import same

CANDIDATE = "388e5d3aff196ede614e1b813dca56f55520a71debd82346a6d4e4fbc818d095"


def implementations(path):
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    if hashlib.sha256(path.read_bytes()).hexdigest() != CANDIDATE:
        raise ValueError("Expected winding_supervision.py after applying winding.patch")
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {"original": original, "patched": module}


@contextmanager
def trace(module):
    """Hold references only. Compare after both timed regions have ended."""
    samples = []
    residual = module._component_residual
    tracks = fit.tracks._sample_prepared_track_points

    def pairs(spiral, points, target, shell, *args):
        result = residual(spiral, points, target, shell, *args)
        samples.append((points, target, shell, result[1]))
        return result

    def draw(*args, **kwargs):
        result = tracks(*args, **kwargs)
        samples.append(result["sampled_scroll"])
        return result

    with (
        patch.object(module, "_component_residual", pairs),
        patch.object(fit.tracks, "_sample_prepared_track_points", draw),
        patch.object(fit, "get_winding_inference_losses", module.get_winding_inference_losses),
    ):
        yield samples


def paired(modules, execute, count, first_seed, name, collect_every=1):
    for index in range(count):
        seed = first_seed + index
        order = list(modules)[:: 1 if index % 2 == 0 else -1]
        checks = {}
        row = dict(case=name, index=index, seed=seed, warmup=int(index < 2), first=order[0])
        if index % collect_every == 0:
            gc.collect()
        for arm in order:
            torch.manual_seed(seed)
            np.random.seed(seed)
            with trace(modules[arm]) as samples:
                checks[arm], wall, cpu = execute(arm, index, seed)
            assert len(samples) in (2, 3)
            checks[arm].update(samples=samples, numpy=np.random.get_state(), torch=torch.get_rng_state())
            row[arm + "_ms"] = round(wall * 1000, 6)
            row[arm + "_cpu_ms"] = round(cpu * 1000, 6)
        same(checks["original"], checks["patched"])
        relative, adjacent = samples[-2:]
        row.update(relative=len(relative[-1]), adjacent=len(adjacent[-1]),
                   valid_relative=int(relative[-1].sum()), valid_adjacent=int(adjacent[-1].sum()))
        if index % 20 == 0 or index + 1 == count:
            print(name, index + 1, "matched", flush=True)
        yield row


def write(path, rows):
    with path.open("x", newline="") as out:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()


def start():
    return time.perf_counter(), time.process_time()


def elapsed(t0):
    return time.perf_counter() - t0[0], time.process_time() - t0[1]


def results(model, losses, metrics):
    gradients = {k: p.grad for k, p in model.named_parameters()}
    assert all(g is not None for g in gradients.values())
    return dict(gradients=gradients, metrics=metrics, losses={k: v.detach() for k, v in losses.items()})
