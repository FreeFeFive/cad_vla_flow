"""CPU-only hierarchical sampling of observation views and DAgger states.

The index stores integer row positions, never feature tensors. Draws select a
source, a trajectory, a unique state, then one of that state's observation
views. Evaluation must iterate the original rows rather than these draws.
"""
from __future__ import annotations

from collections import Counter
import json
from typing import Any, Mapping

import torch


def _identity(metadata: Mapping[str, Any], row_index: int) -> tuple[str, str, str]:
    observation = metadata.get("multiview_sampling") or metadata.get("observation_sampling") or {}
    dagger = metadata.get("dagger") or {}
    trajectory = str(metadata.get("trajectory_id") or metadata.get("source_trajectory_id") or "")
    if not trajectory:
        raise ValueError(f"balanced sampling requires trajectory_id on row {row_index}")
    state = metadata.get("state_id") or dagger.get("state_id")
    if not state and dagger:
        # The same target transition can be reached through several different
        # executed geometries. An explicit state id is required for new caches.
        # Legacy DAgger caches contain exactly one observation per source case.
        state = dagger.get("source_case")
    state = state or metadata.get("transition_id") or metadata.get("source_sample_id")
    if not state:
        raise ValueError(f"balanced sampling requires state/transition identity on row {row_index}")
    view = metadata.get("view_id", observation.get("view_id"))
    if view is None:
        view = metadata.get("sample_id")
    if view is None:
        raise ValueError(f"balanced sampling requires view/sample identity on row {row_index}")
    if observation:
        # Round-dependent current sampling can revisit the same geometry. Such
        # observations share a state but remain distinct views, including when
        # several completed rounds are pooled in the historical source.
        view = json.dumps(["sampling_protocol", observation.get("stage"),
                           observation.get("round_id"), observation.get("seed", 20261015), view],
                          separators=(",", ":"))
    elif dagger:
        view = json.dumps(["dagger_round", dagger.get("iteration"), view], separators=(",", ":"))
    return trajectory, str(state), str(view)


class BalancedRowSampler:
    """Sample with replacement while balancing trajectory/state/view coverage."""

    def __init__(self, rows, *, iteration: int = 0, seed: int = 20260914,
                 full_coverage_first: bool = False):
        if not rows or iteration < 0:
            raise ValueError("balanced sampling requires nonempty rows and nonnegative iteration")
        if full_coverage_first and iteration:
            raise ValueError("mandatory observation coverage is only for iteration-zero preadaptation")
        self.row_count = len(rows)
        self.iteration = iteration
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.seed = seed
        self.groups: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
        self.available_rows: Counter[str] = Counter()
        for index, row in enumerate(rows):
            metadata = row.get("metadata") or {}
            dagger = metadata.get("dagger") or {}
            if iteration:
                value = dagger.get("iteration")
                if value is None and dagger:
                    raise ValueError(f"DAgger metadata lacks iteration on row {index}")
                source_iteration = int(value) if value is not None else 0
                if source_iteration < 0 or source_iteration > iteration:
                    raise ValueError(f"DAgger source iteration outside current round on row {index}")
                source = ("canonical" if source_iteration == 0 else
                          "current" if source_iteration == iteration else "history")
            else:
                source = "all"
            trajectory, state, view = _identity(metadata, index)
            views = self.groups.setdefault(source, {}).setdefault(trajectory, {}).setdefault(state, {})
            if view in views:
                raise ValueError(f"duplicate observation view for {source}/{trajectory}/{state}/{view}")
            views[view] = index
            self.available_rows[source] += 1
        if iteration:
            if not self.groups.get("canonical"):
                raise ValueError("DAgger mixture requires canonical demonstrations")
            if not self.groups.get("current"):
                raise ValueError("DAgger mixture has no current-round states; refusing silent fallback")
            self.proportions = ({"canonical": .4, "current": .4, "history": .2}
                                if self.groups.get("history") else {"canonical": .6, "current": .4})
        else:
            self.proportions = {"all": 1.0}
        self.sources = tuple(self.proportions)
        self.probabilities = torch.tensor([self.proportions[key] for key in self.sources], dtype=torch.float64)
        # Convert nested dicts once. Only small identity strings and row indices
        # survive construction, so ShardedRows may evict its CPU mmap shards.
        self.index = {
            source: [[tuple(views.values()) for views in states.values()]
                     for states in trajectories.values()]
            for source, trajectories in self.groups.items()
        }
        self.draw_counts: Counter[str] = Counter()
        self.draws = 0
        self.full_coverage_first = full_coverage_first
        self.active_stage: str | None = None
        self.stage_records: dict[str, dict[str, Any]] = {}
        self.coverage_order: list[int] = []
        self.coverage_position = 0

    def validate_stage_budget(self, draw_budget: int) -> None:
        """Reject a preadaptation budget that cannot train on every view."""
        if draw_budget < 1:
            raise ValueError("positive training observation draw budget required")
        if self.full_coverage_first and draw_budget < self.row_count:
            raise ValueError(f"insufficient observation coverage budget: {draw_budget} draws "
                             f"cannot cover {self.row_count} observations")

    def begin_stage(self, stage: str, *, draw_budget: int) -> None:
        """Each independently optimized stage must learn from all five views."""
        self.validate_stage_budget(draw_budget)
        if not stage or stage in self.stage_records:
            raise ValueError("training sampler requires a new nonempty stage identity")
        self.active_stage = stage
        self.stage_records[stage] = {"draw_budget": draw_budget, "draws": 0, "seen": set()}
        self.coverage_position = 0
        self.coverage_order = (torch.randperm(self.row_count, generator=self.generator).tolist()
                               if self.full_coverage_first else [])

    @property
    def stage_coverage_complete(self) -> bool:
        if not self.full_coverage_first:
            return True
        return (self.active_stage is not None and
                len(self.stage_records[self.active_stage]["seen"]) == self.row_count)

    def _choice(self, count: int) -> int:
        return int(torch.randint(count, (), generator=self.generator))

    def next_indices(self, batch_size: int) -> list[int]:
        if batch_size < 1:
            raise ValueError("positive sampler batch size required")
        if self.full_coverage_first and self.active_stage is None:
            raise RuntimeError("begin_stage is required before mandatory observation coverage")
        end = min(self.coverage_position + batch_size, len(self.coverage_order))
        result = self.coverage_order[self.coverage_position:end]
        self.coverage_position = end
        if result:
            self.draw_counts["all"] += len(result)
        remaining = batch_size - len(result)
        sources = (torch.multinomial(self.probabilities, remaining, replacement=True,
                                     generator=self.generator).tolist() if remaining else [])
        for source_index in sources:
            source = self.sources[source_index]
            trajectories = self.index[source]
            states = trajectories[self._choice(len(trajectories))]
            views = states[self._choice(len(states))]
            result.append(views[self._choice(len(views))])
            self.draw_counts[source] += 1
        self.draws += len(result)
        if self.active_stage is not None:
            record = self.stage_records[self.active_stage]
            record["draws"] += len(result)
            record["seen"].update(result)
        return result

    def receipt(self) -> dict[str, Any]:
        available = {}
        for source, trajectories in self.groups.items():
            available[source] = {
                "rows": self.available_rows[source],
                "trajectories": len(trajectories),
                "unique_states": sum(len(states) for states in trajectories.values()),
                "views": sum(len(views) for states in trajectories.values() for views in states.values()),
            }
        return {
            "schema": "cad_autonomous.hierarchical_training_sampler.v1",
            "policy": ("each_stage_all_observations_without_replacement_then_balanced_trajectory_state_view"
                       if self.full_coverage_first else
                       "source_then_uniform_trajectory_then_uniform_unique_state_then_uniform_view"),
            "replacement": True,
            "coverage_prefix_without_replacement": self.full_coverage_first,
            "active_stage": self.active_stage,
            "stage_coverage": {
                stage: {"required": self.full_coverage_first,
                        "expected_observations": self.row_count,
                        "unique_observations": len(record["seen"]),
                        "coverage_complete": len(record["seen"]) == self.row_count,
                        "draws": record["draws"], "draw_budget": record["draw_budget"]}
                for stage, record in self.stage_records.items()
            },
            "seed": self.seed,
            "dagger_mixture_iteration": self.iteration,
            "requested_source_probabilities": dict(self.proportions),
            "history_absent_reallocation": bool(self.iteration and "history" not in self.proportions),
            "available": available,
            "draws": self.draws,
            "actual_source_draw_counts": {key: self.draw_counts[key] for key in self.sources},
            "actual_source_draw_fractions": {
                key: self.draw_counts[key] / self.draws if self.draws else None for key in self.sources
            },
            "evaluation": "all_original_rows_once_in_original_order_without_sampler_draws",
        }
