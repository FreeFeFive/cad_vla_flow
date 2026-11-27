"""Contracts for exhaustive conditional module-wise candidate expansion."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping


NESTED_MODULE_TOPK_SCHEMA = "cad_vla_flow.nested_module_topk.v1"


def profile_fsq_prefix_acceptance(
    *,
    parent_topology_prefix_exact: bool,
    active_mask_error: int,
    mean_abs_bin_error: float,
    tolerance: float,
) -> tuple[bool, bool]:
    """Return hard-constraint and tolerant acceptance without softening topology."""

    if active_mask_error < 0:
        raise ValueError("active_mask_error must be nonnegative")
    if not math.isfinite(mean_abs_bin_error) or mean_abs_bin_error < 0.0:
        raise ValueError("mean_abs_bin_error must be finite and nonnegative")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("profile FSQ tolerance must be finite and nonnegative")
    hard_constraints_satisfied = bool(
        parent_topology_prefix_exact and active_mask_error == 0
    )
    return (
        hard_constraints_satisfied,
        bool(hard_constraints_satisfied and mean_abs_bin_error <= tolerance),
    )


@dataclass(frozen=True)
class NestedModuleTopKConfig:
    enabled: bool
    search_semantics: str
    beam_width: int
    skeleton_k: int
    profile_topology_k: int
    profile_topology_oversample_factor: int
    profile_fsq_k: int
    profile_fsq_mean_abs_bin_tolerance: float
    profile_residual_trajectories: int
    parameter_k: int
    distance_residual_trajectories: int
    maximum_complete_candidates: int
    coverage_k_values: tuple[int, ...]

    @property
    def requested_complete_candidates(self) -> int:
        if self.search_semantics == "serial_fixed_beam":
            return self.beam_width
        return (
            self.skeleton_k
            * self.profile_topology_k
            * self.profile_fsq_k
            * self.profile_residual_trajectories
            * self.parameter_k
            * self.distance_residual_trajectories
        )

    def to_report(self) -> dict[str, Any]:
        return {
            "schema": NESTED_MODULE_TOPK_SCHEMA,
            "enabled": self.enabled,
            "search_semantics": self.search_semantics,
            "beam_width": self.beam_width,
            "skeleton": {"method": "exact_topk", "k": self.skeleton_k},
            "profile_topology": {
                "method": "ctmc_multi_trajectory_deduplicated_ranked_by_logp",
                "k": self.profile_topology_k,
                "oversample_factor": self.profile_topology_oversample_factor,
            },
            "profile_geometry_fsq": {
                "method": "factorized_exact_topk",
                "k": self.profile_fsq_k,
                "acceptance": {
                    "profile_topology": "exact_hard_constraint",
                    "active_mask": "exact_hard_constraint",
                    "mean_abs_bin_error_max": (
                        self.profile_fsq_mean_abs_bin_tolerance
                    ),
                    "physical_geometry": (
                        "decoded_by_fsq_plus_residual_and_authoritatively_"
                        "checked_by_real_freecad"
                    ),
                },
            },
            "profile_geometry_residual": {
                "method": "multi_trajectory",
                "count": self.profile_residual_trajectories,
            },
            "parameter": {
                "method": "exact_causal_topk_extent_direction_distance_fsq",
                "k": self.parameter_k,
            },
            "distance_residual": {
                "method": "multi_trajectory",
                "count": self.distance_residual_trajectories,
            },
            "requested_complete_candidates": self.requested_complete_candidates,
            "maximum_complete_candidates": self.maximum_complete_candidates,
            "pre_execution_pruning": self.search_semantics == "serial_fixed_beam",
            "execute_every_compilable_candidate": (
                self.search_semantics == "conditional_cartesian_product"
            ),
            "coverage_k_values": list(self.coverage_k_values),
            "serial_selector": (
                "ground_truth_distance_for_boundary_audit_only"
                if self.search_semantics == "serial_fixed_beam"
                else None
            ),
        }


def normalise_nested_module_topk(value: object) -> NestedModuleTopKConfig:
    if value is None:
        value = {"schema": NESTED_MODULE_TOPK_SCHEMA, "enabled": False}
    if not isinstance(value, Mapping):
        raise ValueError("inference.nested_module_topk must be a mapping")
    if value.get("schema") != NESTED_MODULE_TOPK_SCHEMA:
        raise ValueError("inference.nested_module_topk has the wrong schema")

    result = NestedModuleTopKConfig(
        enabled=bool(value.get("enabled", False)),
        search_semantics=str(
            value.get("search_semantics", "conditional_cartesian_product")
        ),
        beam_width=int(value.get("beam_width", 8)),
        skeleton_k=int(value.get("skeleton_k", 2)),
        profile_topology_k=int(value.get("profile_topology_k", 2)),
        profile_topology_oversample_factor=int(
            value.get("profile_topology_oversample_factor", 4)
        ),
        profile_fsq_k=int(value.get("profile_fsq_k", 2)),
        profile_fsq_mean_abs_bin_tolerance=float(
            value.get("profile_fsq_mean_abs_bin_tolerance", 3.0)
        ),
        profile_residual_trajectories=int(
            value.get("profile_residual_trajectories", 2)
        ),
        parameter_k=int(value.get("parameter_k", 2)),
        distance_residual_trajectories=int(
            value.get("distance_residual_trajectories", 2)
        ),
        maximum_complete_candidates=int(
            value.get("maximum_complete_candidates", 4096)
        ),
        coverage_k_values=tuple(
            sorted({int(item) for item in value.get("coverage_k_values", [1, 8, 32, 64])})
        ),
    )
    widths = {
        "beam_width": result.beam_width,
        "skeleton_k": result.skeleton_k,
        "profile_topology_k": result.profile_topology_k,
        "profile_topology_oversample_factor": result.profile_topology_oversample_factor,
        "profile_fsq_k": result.profile_fsq_k,
        "profile_residual_trajectories": result.profile_residual_trajectories,
        "parameter_k": result.parameter_k,
        "distance_residual_trajectories": result.distance_residual_trajectories,
        "maximum_complete_candidates": result.maximum_complete_candidates,
    }
    invalid = {name: count for name, count in widths.items() if count <= 0}
    if invalid:
        raise ValueError(f"nested module search widths must be positive: {invalid}")
    if (
        not math.isfinite(result.profile_fsq_mean_abs_bin_tolerance)
        or result.profile_fsq_mean_abs_bin_tolerance < 0.0
    ):
        raise ValueError(
            "profile_fsq_mean_abs_bin_tolerance must be finite and nonnegative"
        )
    if result.search_semantics not in {
        "conditional_cartesian_product",
        "serial_fixed_beam",
    }:
        raise ValueError(
            "nested module search_semantics must be "
            "conditional_cartesian_product or serial_fixed_beam"
        )
    if not result.coverage_k_values or result.coverage_k_values[0] <= 0:
        raise ValueError("nested module coverage K values must be positive")
    if result.enabled and result.search_semantics == "serial_fixed_beam":
        serial_widths = (
            result.skeleton_k,
            result.profile_topology_k,
            result.profile_fsq_k,
            result.profile_residual_trajectories,
            result.parameter_k,
            result.distance_residual_trajectories,
        )
        if any(width != result.beam_width for width in serial_widths):
            raise ValueError(
                "serial fixed beam requires every module width to equal beam_width"
            )
    if result.enabled and result.search_semantics == "serial_fixed_beam":
        peak_candidates = result.beam_width * max(
            result.profile_topology_k,
            result.profile_fsq_k,
            result.profile_residual_trajectories,
            result.parameter_k,
            result.distance_residual_trajectories,
        )
    else:
        peak_candidates = result.requested_complete_candidates
    if result.enabled and peak_candidates > result.maximum_complete_candidates:
        raise ValueError(
            "nested module peak candidate count exceeds its explicit safety contract: "
            f"{peak_candidates} > "
            f"{result.maximum_complete_candidates}. Reduce a module width or raise "
            "maximum_complete_candidates deliberately; candidates are never silently pruned."
        )
    return result
