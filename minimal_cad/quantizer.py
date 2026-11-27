"""Thin adapters around the existing, serialized analytic FSQ contracts.

No bins, units, or companding semantics are changed by this experiment.
The legacy source directory must be on PYTHONPATH; only its deterministic
contracts, not its trainable model or sampler, are imported here.
"""
from __future__ import annotations

import torch

from cad_vla_flow.parameter_contract import OrderedMagnitudeFSQ
from cad_vla_flow.profile_geometry_fsq import ProfileGeometryFSQ


class Quantizers:
    def __init__(self, profile_contract: dict, distance_contract: dict):
        self.profile = ProfileGeometryFSQ.from_dict(profile_contract)
        self.distance = OrderedMagnitudeFSQ.from_dict(distance_contract)

    def decode_profile(self, codes, latent, active_mask):
        """Return canonical five-slot geometry in normalization-scale units."""
        return self.profile.decode_latent_torch(
            codes.long(), latent.float(), self.profile.slot_kinds, active_mask.bool(),
        )

    def decode_distance(self, codes, latent, direction, scale):
        """Return signed physical millimetres with the original Direction IDs."""
        return self.distance.decode_latent_torch(
            codes.long(), latent.float(), scale.float(), direction.long()
        )

    def profile_centers(self, device, dtype=torch.float32):
        count = self.profile.bin_count
        codes = torch.arange(count, device=device)[:, None].expand(count, 5)
        active = torch.ones_like(codes, dtype=torch.bool)
        return self.decode_profile(codes, torch.zeros_like(codes, dtype=dtype), active).T

    def distance_centers(self, device, dtype=torch.float32):
        return torch.tensor(
            [self.distance.bin_for_code(i).center_ratio for i in range(self.distance.bin_count)],
            device=device, dtype=dtype,
        )


def topology_masks(topology: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Infer all geometry masks from a *supplied topology*, never from targets.

    Callers use predicted topology during free inference, and may explicitly
    supply GT topology for teacher-parent supervision or oracle diagnostics.
    Shared-vertex activation matches the legacy Line/Circle/Arc contract.
    """
    curve_type = topology["curve_type"]
    if curve_type.ndim != 4:
        raise ValueError("curve_type must have shape [B,P,L,C]")
    _, profiles, loops, curves = curve_type.shape
    dev = curve_type.device
    profile = torch.arange(profiles, device=dev)[None, :] < topology["profile_count"][:, None]
    loop = profile[..., None] & (
        torch.arange(loops, device=dev)[None, None, :] < topology["loop_count"][..., None]
    )
    curve = loop[..., None] & (
        torch.arange(curves, device=dev)[None, None, None, :] < topology["curve_count"][..., None]
    )
    curve = curve & curve_type.ne(0)
    circle = curve & curve_type.eq(2)
    arc = curve & curve_type.eq(3)
    single_circle = circle & topology["curve_count"][..., None].eq(1)
    active = torch.zeros((*curve_type.shape, 5), device=dev, dtype=torch.bool)
    active[..., :2] = (curve & ~single_circle)[..., None]
    active[..., 2:4] = (circle | arc)[..., None]
    active[..., 4] = circle
    return {"profile": profile, "loop": loop, "curve": curve, "geometry": active}


def ordered_classification_loss(logits, codes, centers, values, mask, physical_scale, class_weight=None):
    """Return CE, ordered-bin Wasserstein cost, and expected physical error."""
    import torch.nn.functional as F

    active = mask.bool()
    if not active.any():
        zero = logits.sum() * 0.0
        return zero, zero, zero
    probabilities = logits.softmax(-1)
    truth = F.one_hot(codes.long(), logits.shape[-1]).to(logits.dtype)
    weight = None if class_weight is None else torch.as_tensor(class_weight, device=logits.device, dtype=logits.dtype)
    ce = F.cross_entropy(logits[active], codes[active].long(), weight=weight)
    ordinal = (probabilities.cumsum(-1) - truth.cumsum(-1)).abs().mean(-1)[active].mean()
    physical = (probabilities * (centers - values[..., None]).abs()).sum(-1)
    physical = (physical / physical_scale)[active].mean()
    return ce, ordinal, physical
