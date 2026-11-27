"""Typed action factorisation for the causal CAD decoder.

The decoder intentionally uses two different categorical processes:

``Action Skeleton``
    Selects material semantics and the primary BRep reference before a sketch
    is generated.

``Parameter Schema``
    Selects the termination rule, direction and ordered magnitude-FSQ code
    after the generated Profile is available.

Keeping these tensors separate is a hard causal contract.  A caller cannot
accidentally present a coarse distance code to the Profile generator as if it
were an exact, executable action.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


ACTION_SKELETON_SLOT_NAMES = ("operation", "pointer")
PARAMETER_SCHEMA_SLOT_NAMES = ("extent", "direction", "distance")
ACTION_SLOT_NAMES = ACTION_SKELETON_SLOT_NAMES + PARAMETER_SCHEMA_SLOT_NAMES

ACTION_CONTRACT_SCHEMA = "cad_vla_flow.causal_action_contract.v1"
FEATURE_FAMILY = "SketchExtrude"


@dataclass(frozen=True)
class ActionSpace:
    """Finite spaces used by both categorical flows.

    ``parameter_codebook_size`` belongs to the ordered magnitude FSQ defined
    by :mod:`cad_vla_flow.parameter_contract`; it is not a legacy Joint-FSQ
    identity code.
    """

    operation_count: int
    max_entities: int
    extent_count: int
    direction_count: int
    parameter_codebook_size: int

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"ActionSpace.{name} must be a positive integer")

    @property
    def skeleton_sizes(self) -> tuple[int, int]:
        return self.operation_count, self.max_entities

    @property
    def parameter_sizes(self) -> tuple[int, int, int]:
        return self.extent_count, self.direction_count, self.parameter_codebook_size

    @property
    def sizes(self) -> tuple[int, ...]:
        return self.skeleton_sizes + self.parameter_sizes

    @property
    def skeleton_mask_tokens(self) -> tuple[int, int]:
        return self.skeleton_sizes

    @property
    def parameter_mask_tokens(self) -> tuple[int, int, int]:
        return self.parameter_sizes

    @property
    def mask_tokens(self) -> tuple[int, ...]:
        return self.sizes


def split_action_slots(slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if slots.ndim != 2 or slots.shape[1] != len(ACTION_SLOT_NAMES):
        raise ValueError(
            f"action slots must be [batch,{len(ACTION_SLOT_NAMES)}], got {tuple(slots.shape)}"
        )
    return slots[:, : len(ACTION_SKELETON_SLOT_NAMES)], slots[:, len(ACTION_SKELETON_SLOT_NAMES) :]


def merge_action_slots(
    skeleton_slots: torch.Tensor,
    parameter_slots: torch.Tensor,
) -> torch.Tensor:
    if skeleton_slots.ndim != 2 or skeleton_slots.shape[1] != len(ACTION_SKELETON_SLOT_NAMES):
        raise ValueError("skeleton slots must be [batch,2]")
    if parameter_slots.ndim != 2 or parameter_slots.shape[1] != len(PARAMETER_SCHEMA_SLOT_NAMES):
        raise ValueError("parameter slots must be [batch,3]")
    if skeleton_slots.shape[0] != parameter_slots.shape[0]:
        raise ValueError("skeleton and parameter batch sizes differ")
    if skeleton_slots.device != parameter_slots.device:
        raise ValueError("skeleton and parameter slots must be on the same device")
    return torch.cat((skeleton_slots, parameter_slots), dim=1)


__all__ = [
    "ACTION_CONTRACT_SCHEMA",
    "ACTION_SKELETON_SLOT_NAMES",
    "ACTION_SLOT_NAMES",
    "ActionSpace",
    "FEATURE_FAMILY",
    "PARAMETER_SCHEMA_SLOT_NAMES",
    "merge_action_slots",
    "split_action_slots",
]
