"""Deterministic, model-only beam pages for bounded serial backtracking.

This module deliberately accepts no ground-truth labels. Alternative pages are
replayed with the same seed and choice prefix, so changing a page recomputes all
dependent descendants. It is a search heuristic, not a learned RL controller.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

STAGES = ("skeleton", "profile_topology", "profile_geometry_fsq",
          "profile_geometry_residual", "parameter", "distance_residual")


def normalize_search(value: Any) -> dict[str, Any]:
    if value is None:
        return {"enabled": False, "selector": "gt_oracle", "choices": [0] * 6,
                "max_stage_pages": 8}
    if not isinstance(value, dict):
        raise ValueError("inference.r18_search must be a mapping")
    selector = value.get("selector", "model")
    if selector not in ("model", "gt_oracle"):
        raise ValueError("r18 selector must be model or gt_oracle")
    choices = value.get("choices", [])
    if not isinstance(choices, list) or len(choices) > len(STAGES):
        raise ValueError("r18 choices must be at most six page indices")
    if any(type(x) is not int or x < 0 for x in choices):
        raise ValueError("r18 choices must be nonnegative integers")
    pages = value.get("max_stage_pages", 8)
    if type(pages) is not int or not 1 <= pages <= 8:
        raise ValueError("max_stage_pages must be an integer in [1,8]")
    choices = choices + [0] * (len(STAGES) - len(choices))
    if choices[0] != 0 or (selector == "gt_oracle" and any(choices)):
        raise ValueError("skeleton has one page; GT diagnostic cannot backtrack")
    return {"enabled": True, "selector": selector, "choices": choices,
            "max_stage_pages": pages}


def diverse_order(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin exact Skeleton/topology families in model-score order.

No geometry is discarded: every candidate occupies exactly one page. This
preserves family diversity, but does not claim the candidates are geometrically
distinct or that these pages constitute an exhaustive Cartesian search.
"""
    def key(candidate: dict[str, Any]) -> tuple:
        score = float(candidate["model_score"])
        if not math.isfinite(score):
            raise ValueError("nonfinite model score in R18 search")
        return (-score, tuple(candidate["lineage_key"]))

    groups: dict[tuple, list] = defaultdict(list)
    for candidate in sorted(candidates, key=key):
        lineage = candidate.get("lineage") or {}
        family = (lineage.get("skeleton_rank", -1),
                  lineage.get("profile_topology_fingerprint", ""))
        groups[family].append(candidate)
    families = sorted(groups.values(), key=lambda group: key(group[0]))
    ordered = []
    for offset in range(max((len(group) for group in families), default=0)):
        ordered.extend(group[offset] for group in families if offset < len(group))
    return ordered


def choose_page(candidates: list[dict[str, Any]], *, stage: str,
                settings: dict[str, Any], beam_width: int = 8
                ) -> tuple[list[dict], list[dict], list[dict]]:
    if stage not in STAGES or beam_width < 1:
        raise ValueError("invalid stage or beam width")
    ordered = diverse_order(candidates)
    count = min(len(ordered) // beam_width, settings["max_stage_pages"])
    position = STAGES.index(stage)
    choice = settings["choices"][position]
    if choice >= count:
        raise ValueError(f"R18 page {choice} unavailable at {stage}: {count} pages")
    selected = ordered[choice * beam_width:(choice + 1) * beam_width]
    alternatives = []
    first_score = max(float(x["model_score"]) for x in ordered[:beam_width])
    for page in range(count):
        if page == choice:
            continue
        page_score = max(float(x["model_score"])
                         for x in ordered[page * beam_width:(page + 1) * beam_width])
        alternative = settings["choices"][:position] + [page]
        alternative += [0] * (len(STAGES) - len(alternative))
        alternatives.append({"choices": alternative, "stage": stage,
                             "priority": (page_score - first_score) /
                                         max(1.0, abs(first_score)),
                             "page": page, "prefix_length": position + 1})
    return selected, alternatives, ordered
