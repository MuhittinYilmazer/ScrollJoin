"""Short-window experiment with the current villa model and losses."""

import time
from types import SimpleNamespace

import numpy as np
import torch
from assets import verify_slab, verify_villa
from PIL import Image

# Verify before importing villa. Limit the CPU implementation to a single thread.
UPSTREAM = verify_villa()
torch.set_num_threads(1)

import config
import losses
import tracks
from scrolljoin.ribbon import _read
from theta_crossing_map import ThetaCrossingMap
from transforms import SpiralAndTransform
from umbilicus import json_umbilicus_z_to_yx
from winding_supervision import (
    get_winding_inference_losses,
    load_winding_inference_store,
)

from extract import load_helpers
from fiber import fiber_strips

ShellPolarMap, flat_bundle, get_flat = load_helpers(UPSTREAM / "fit_spiral.py")
CPU = torch.device("cpu")


def configuration(center):
    cfg = config.Config().as_dict()
    cfg.update(
        z_begin=center - 20,
        z_end=center + 20,
        sample_count_shell_samples=96,
        sample_count_tracks_per_step=96,
        sample_count_winding_model_relative_pairs=128,
        sample_count_winding_model_density_pairs=128,
        sample_count_regularisation_points=64,
        sample_count_minimum_spacing_independent_samples=128,
        sample_count_unattached_pcls_per_step=16,
        track_max_track_crossing_per_step=0,
        model_flow_voxel_resolution=64,
        model_flow_bounds_z_margin=172,
        model_gap_expander_logit_resolution=64,
        model_num_flow_stages=1,
        model_num_flow_integration_steps=1,
        model_flow_field_direct_lr=False,
        optimizer_learning_rate=0.00015,
    )
    return cfg


def pcl(lines):
    return [
        {"zyxs": np.asarray(p, dtype=np.float32), "windings": np.zeros(len(p), dtype=np.float32)}
        for p in lines
    ]


class StripPool:
    def __init__(self, points, cfg):
        self.strips = pcl(points)
        self.flat = get_flat(self.strips, CPU)
        if self.flat is None:
            raise ValueError("Empty strip pool")
        self.crossings = ThetaCrossingMap(
            CPU, update_interval=cfg["theta_crossing_map_update_interval"]
        )
        offset = self.crossings.register_nodes(
            self.flat["total"], lambda a, b: self.flat["zyxs"][a:b]
        )
        starts = self.flat["starts_cpu"].numpy()
        for i, s in enumerate(self.strips):
            n = offset + np.arange(starts[i], starts[i + 1])
            s["_theta_node_ids"] = n
            self.crossings.register_edges(np.column_stack([n[:-1], n[1:]]))
        self.components = [[k] for k in range(len(points))]
        self.edges = [[] for _ in points]
        self.strata = losses.build_pcl_sampling_strata(["same"] * len(points), cfg)

    def loss(self, transform, dr, step, cfg, dt):
        with torch.no_grad():
            self.crossings.refresh_if_due(step, transform)
        r, d = losses.get_unattached_pcl_strip_losses(
            transform,
            dr,
            self.strips,
            self.components,
            self.edges,
            self.strata,
            lambda strips, device: self.flat,
            cfg["sample_count_unattached_pcls_per_step"],
            cfg["sample_count_unattached_pcl_points_per_step"],
            dt,
            crossing_map=self.crossings,
            cfg=cfg,
        )
        return (
            r * cfg["loss_weight_unattached_pcl_radius"] + d * cfg["loss_weight_unattached_pcl_dt"]
        )


class Window:
    def __init__(self, root, center):
        self.z = center
        cfg = self.cfg = configuration(center)
        lo, hi = cfg["z_begin"], cfg["z_end"]
        m = cfg["model_flow_bounds_z_margin"]
        axis = json_umbilicus_z_to_yx(root / "umbilicus.json")
        z = np.arange(lo, hi)
        self.axis = torch.as_tensor(np.column_stack([z, axis(z)]), dtype=torch.float32)
        mesh = np.stack(
            [np.asarray(Image.open(root / "outer_shell" / f"{a}.tif")) for a in "zyx"], axis=-1
        )
        patch = SimpleNamespace(
            valid_zyxs=torch.tensor(mesh[(mesh >= 0).all(axis=-1)], dtype=torch.float32)
        )
        self.shell = ShellPolarMap(
            patch, axis, lo - m, hi + m, cfg["shell_num_theta_bins"], CPU, config=cfg
        )
        self.rays = load_winding_inference_store(
            root / "winding_inference", CPU, z_range=(lo, hi), z_to_umbilicus_yx=axis
        )
        print("eligible rays", self.rays.num_z_eligible_rays, flush=True)
        verify_slab(root / f"Paris4-{center}.npz", center)
        slab = _read(root / f"Paris4-{center}.npz")
        lines = [
            np.column_stack([np.full(len(t), z), t]).astype("f4")
            for z, plane, _ in slab
            for t in plane
        ]
        filtered, _ = tracks.filter_tracks_to_outer_shell(lines, self.shell)
        self.tracks = tracks.prepare_main_phase_tracks(
            filtered, None, 0.0, CPU, sampling_config=cfg
        )
        self.fibers = fiber_strips(root, center)
        print("fiber strips", len(self.fibers), flush=True)

    def model(self):
        return new_model(self.axis, self.cfg)


def new_model(axis, cfg):
    r = cfg["model_flow_bounds_radius"]
    m = cfg["model_flow_bounds_z_margin"]
    return SpiralAndTransform(
        cfg["model_num_flow_integration_steps"],
        cfg["model_flow_integration_solver"],
        torch.tensor([cfg["z_begin"] - m, -r, -r]),
        torch.tensor([cfg["z_end"] + m, r, r]),
        axis,
        cfg,
        "CW",
    )


def optimizer(model, cfg, steps):
    lr = cfg["optimizer_learning_rate"]
    groups = [
        {"params": [model.dr_per_winding_logit], "weight_decay": 0.0},
        {"params": [model.linear_logits], "weight_decay": 0.0},
        {
            "params": model.gap_expander_params.parameters(),
            "weight_decay": cfg["optimizer_weight_decay_gap_expander"],
        },
        {"params": [model.flow_field.flows[0]], "weight_decay": 0.0},
        {"params": [model.flow_field.flows[1]], "weight_decay": 0.0, "lr": lr * 0.2},
    ]
    opt = torch.optim.AdamW(groups, lr=lr, fused=True)
    return opt, torch.optim.lr_scheduler.ExponentialLR(
        opt, cfg["optimizer_lr_final_factor"] ** (1.0 / steps)
    )


def read_strips(path):
    with np.load(path, allow_pickle=False) as pack:
        n = pack["lengths"]
        pts = np.asarray(pack["points"], dtype="f4")
    if (
        n.ndim != 1
        or not len(n)
        or n.dtype.kind not in "iu"
        or (n < 2).any()
        or pts.shape != (sum(map(int, n)), 3)
        or not np.isfinite(pts).all()
    ):
        raise ValueError("Invalid automatic strips")
    return np.split(pts, np.cumsum(n)[:-1])


def weighted_terms(window, model, fibers, flow, step, steps):
    """Weighted objective for a given draw. Optional strip batches are always last."""
    cfg = window.cfg
    lo, hi, outer = cfg["z_begin"], cfg["z_end"], cfg["shell_outer_winding_idx"]
    opts = {"cfg": cfg, "z_begin": lo, "z_end": hi}
    transform = model.get_slice_to_spiral_transform()

    dr = model.get_dr_per_winding()
    dt = step >= 5 * steps // 6
    terms = {}
    for name, v in tracks.iter_track_losses(transform, dr, window.tracks, cfg, compute_dt=dt):
        terms[name] = v * cfg["loss_weight_" + name]
    terms["fiber"] = fibers.loss(transform, dr, step, cfg, dt)
    infer, metrics = get_winding_inference_losses(
        transform, dr, window.rays, window.shell, cfg, lo, hi, with_metrics=(step == 0)
    )
    terms["relative"] = (
        infer["dense_spacing_winding_model_relative"] * cfg["loss_weight_dense_spacing"]
    )
    terms["density"] = (
        infer["dense_spacing_winding_model_density"] * cfg["loss_weight_dense_spacing_density"]
    )
    terms["shell"] = (
        losses.get_shell_outer_loss(window.shell, transform, dr, outer, **opts, with_metrics=False)[
            0
        ]
        * cfg["loss_weight_shell_outer"]
    )
    terms["regulariser"] = (
        losses.get_symmetric_dirichlet_loss(
            transform, dr, outer, cfg["sample_count_regularisation_points"], **opts
        )
        * cfg["loss_weight_sym_dirichlet"]
    )
    terms["minimum"] = (
        losses.get_min_spacing_loss(model, outer, **opts, with_metrics=False)[0]
        * cfg["loss_weight_min_spacing"]
    )
    terms["axis"] = (
        losses.get_patch_and_umbilicus_losses(
            transform, dr, 0, 0, [], None, None, window.axis, False, crossing_map=None, cfg=cfg
        )[1]
        * cfg["loss_weight_umbilicus"]
    )
    if flow:
        terms["added"] = flow.loss(transform, dr, step, cfg, dt)
    return terms, metrics


def train(window, added, seed, steps):
    cfg = window.cfg
    model = window.model()
    opt, sched = optimizer(model, cfg, steps)
    fibers = StripPool(window.fibers, cfg)
    flow = StripPool(added, cfg) if added else None
    start = time.monotonic()
    for step in range(steps):
        # Sampling is matched across arms. The auxiliary loss runs last.
        # A step gets a fresh seed regardless of the draws in the previous step.
        torch.manual_seed(seed * 100000 + step)
        np.random.seed(seed * 100000 + step)
        opt.zero_grad(set_to_none=True)
        terms, metrics = weighted_terms(window, model, fibers, flow, step, steps)
        loss = sum(terms.values())
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite objective at step {step}")
        loss.backward()
        # The two flow lattices use a custom gradient accumulator in villa.
        model.flow_field.apply_accumulated_field_grad()
        if step == 0:
            if not all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
            ):
                raise ValueError("Missing or non-finite gradient")
            print(
                "valid sampled pairs",
                metrics,
                "gradients",
                [(n, float(p.grad.norm())) for n, p in model.named_parameters()],
                flush=True,
            )
        opt.step()
        sched.step()
        if step in (0, 9, steps - 1) or step % 100 == 99:
            print(
                "train",
                window.z,
                len(added),
                seed,
                step + 1,
                round(time.monotonic() - start, 2),
                {k: round(v.item(), 4) for k, v in terms.items()},
                flush=True,
            )
    return model
