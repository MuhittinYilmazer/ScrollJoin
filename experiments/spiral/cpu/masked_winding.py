"""Optional CPU adapter for Villa 728f25be. Keep the original sampler and loss."""

import loss_maps
import torch
from winding_supervision import get_winding_inference_losses as _original


class _Screened:
    """Intercept the one shell lookup and following pointwise transform per call."""

    def __init__(self, shell, transform, lo, hi):
        self.shell, self.transform = shell, transform
        self.lo, self.hi = float(lo), float(hi)
        self.keep = None

    def lookup(self, points):
        result = self.shell.lookup(points)
        radius, measured, _, valid = result
        z = points[..., 0]
        keep = valid & (measured <= radius) & (z >= self.lo) & (z < self.hi)
        if torch.isfinite(points).all():
            self.keep = keep.all(dim=1).nonzero(as_tuple=True)[0]
        return result

    def __call__(self, points):
        keep = self.keep
        # All-rejected draws still need the original graph and zero gradients.
        if keep is None or not len(keep) or 2 * len(keep) == len(points):
            return self.transform(points)
        pairs = points.view(-1, 2, 3)
        reduced = pairs.index_select(0, keep).flatten(0, 1)
        values = self.transform(reduced).view(-1, 2, 3)
        # Keep original reduction order and metric denominators. Fill masked
        # pairs away from the polar origin, where gradients can be singular.
        restored = values.new_ones(pairs.shape)
        return restored.index_copy_(0, keep, values).flatten(0, 1)


class _FlowOnly(_Screened):
    """Leave the gap layer's batch shape, reductions and gradients alone."""

    def __call__(self, points):
        from transforms import IntegratedFlowDiffeomorphism

        keep = self.keep
        if keep is None or not len(keep) or 2 * len(keep) == len(points):
            return self.transform(points)
        if type(self.transform) is not torch.distributions.ComposeTransform:
            return self.transform(points)
        for part in self.transform.parts:
            if isinstance(part.inv, IntegratedFlowDiffeomorphism):
                pairs = points.view(-1, 2, 3)
                subset = pairs.index_select(0, keep).flatten(0, 1)
                moved = part(subset).view(-1, 2, 3)
                points = pairs.index_copy(0, keep, moved).flatten(0, 1)
            else:
                points = part(points)
        return points


def get_winding_inference_losses(
    slice_to_spiral_transform,
    dr_per_winding,
    store,
    shell_map,
    cfg,
    z_begin,
    z_end,
    *,
    generator=None,
    with_metrics=True,
    flow_only=True,
):
    """Apply geometric screening to Villa's CPU transform.

    Keep the gap layer full-sized by default. Passing flow_only=False
    also compacts that layer and can change FP32 gradient roundoff.
    """
    transform = slice_to_spiral_transform
    if dr_per_winding.device.type == "cpu" and not loss_maps.diagnostics_enabled():
        adapter = _FlowOnly if flow_only else _Screened
        shell_map = transform = adapter(shell_map, transform, z_begin, z_end)
    return _original(
        transform,
        dr_per_winding,
        store,
        shell_map,
        cfg,
        z_begin,
        z_end,
        generator=generator,
        with_metrics=with_metrics,
    )
