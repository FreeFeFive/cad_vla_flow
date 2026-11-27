"""Deterministic execution-guided refinement with frozen discrete structure.

The search may cross FSQ cells, but every proposal is re-encoded, decoded and
passed through the ordinary strict compiler and executor.  The objective sees
only observed execution validity and the supplied target point-cloud metrics.
GT action/shape quality is used exclusively for separately labelled audits.
Heavy dependencies are intentionally imported inside the integration function.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any, Callable


class GeometryRepairIntegrationError(RuntimeError):
    """An API/programming failure, never a normal rejected geometry proposal."""


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def observable_objective(record: dict, fscore_weight: float = 0.05) -> float | None:
    """No kernel difference, target volume/body count or quality flag allowed."""
    execution = record.get("execution") or {}
    if execution.get("executed") is not True or execution.get("solid_valid") is not True:
        return None
    metrics = execution.get("metrics") or {}
    chamfer = _finite(metrics.get("point_chamfer_norm"))
    fscore = _finite(metrics.get("point_fscore_2pct"))
    if chamfer is None or chamfer < 0.0 or fscore is None or not 0.0 <= fscore <= 1.0:
        return None
    return chamfer + fscore_weight * (1.0 - fscore)


def strict_quality_audit(record: dict) -> bool:
    """Post-hoc only.  Never call this from proposal or acceptance decisions."""
    if record.get("next_step_quality_pass") is not True:
        return False
    metrics = (record.get("execution") or {}).get("metrics") or {}
    result = _finite(metrics.get("result_body_count"))
    target = _finite(metrics.get("target_body_count"))
    return result is not None and target is not None and result == target


def select_observable(records: list[dict], fscore_weight: float = 0.05) -> dict | None:
    ranked = [(observable_objective(record, fscore_weight), str(record.get("candidate_id", "")), record)
              for record in records]
    valid = [item for item in ranked if item[0] is not None]
    return min(valid, key=lambda item: (item[0], item[1]))[2] if valid else None


def to_bin_coordinate(value: float, *, maximum: float, bins: int, signed: bool) -> float:
    """Continuous coordinate in companded cells, retaining sub-bin position."""
    if not math.isfinite(value) or maximum <= 0.0 or bins < 2:
        raise ValueError("invalid compander input")
    if (signed and not -maximum <= value <= maximum) or (not signed and not 0.0 <= value <= maximum):
        raise ValueError("value outside FSQ domain")
    unit = math.asinh(value) / math.asinh(maximum)
    return (0.5 * (unit + 1.0) if signed else unit) * bins


def from_bin_coordinate(value: float, *, maximum: float, bins: int, signed: bool) -> float:
    if not math.isfinite(value) or not 0.0 <= value <= bins:
        raise ValueError("bin coordinate outside FSQ domain")
    unit = value / bins
    return math.sinh((2.0 * unit - 1.0 if signed else unit) * math.asinh(maximum))


def proposal_vector(vector: list[float], slots: list[int], move: tuple[str, int],
                    amount: float, *, profile_maximum: float, profile_bins: int,
                    distance_bins: int) -> list[float]:
    """Vector consists of active five-slot scalars followed by distance ratio."""
    out = list(vector)
    kind, index = move
    if kind == "coordinate":
        out[index] += amount
    elif kind == "distance":
        out[-1] += amount
    elif kind in {"translate_u", "translate_v", "scale"}:
        physical = [from_bin_coordinate(x, maximum=profile_maximum,
                    bins=profile_bins, signed=(slot != 4))
                    for x, slot in zip(vector[:-1], slots)]
        axes = (0, 2) if kind == "translate_u" else (1, 3)
        # One signed cell around zero, expressed in the normalized UV frame.
        delta = math.sinh(2.0 * math.asinh(profile_maximum) / profile_bins) * amount
        centers = {}
        for axis in (0, 1):
            coordinates = [x for x, slot in zip(physical, slots) if slot in (axis, axis + 2)]
            centers[axis] = sum(coordinates) / len(coordinates) if coordinates else 0.0
        factor = math.exp(0.05 * amount)
        for i, (value, slot) in enumerate(zip(physical, slots)):
            if kind == "scale":
                value = value * factor if slot == 4 else centers[slot % 2] + (value - centers[slot % 2]) * factor
            elif slot in axes:
                value += delta
            out[i] = to_bin_coordinate(value, maximum=profile_maximum,
                                      bins=profile_bins, signed=(slot != 4))
    else:
        raise ValueError(f"unknown repair move {kind}")
    if any(not math.isfinite(x) or not 0.0 < x < profile_bins for x in out[:-1]):
        raise ValueError("proposal outside interior profile FSQ domain")
    if not math.isfinite(out[-1]) or not 0.0 < out[-1] < distance_bins:
        raise ValueError("proposal outside interior distance FSQ domain")
    return out


def bounded_pattern_search(states: list[dict], *, budget: int,
                           propose: Callable[[dict, tuple[str, int], float], list[float]],
                           evaluate: Callable[[dict, list[float], int], dict],
                           min_step: float, fscore_weight: float,
                           progress: Callable[[int, list[dict]], None] | None = None) -> list[dict]:
    """Round-robin seeds, fixed budget, shrink only after a failed full sweep.

    Each state owns its best vector/score; no post-hoc success flag can terminate
    search. A compile/domain failure consumes a proposal, not an execution.
    """
    attempts: list[dict] = []
    while len(attempts) < budget and any(not s.get("finished") for s in states):
        for state in states:
            if len(attempts) >= budget:
                break
            if state.get("finished"):
                continue
            position = state["position"]
            move = state["moves"][position // 2]
            amount = state["step"] * (1 if position % 2 == 0 else -1)
            ordinal = len(attempts)
            attempt = {"attempt": ordinal, "seed_candidate_id": state["seed_id"],
                       "move": list(move), "step_bins": amount, "accepted": False}
            try:
                vector = propose(state, move, amount)
                signature = tuple(round(x, 9) for x in vector)
                if signature in state["seen"]:
                    attempt["status"] = "duplicate_skipped"
                else:
                    state["seen"].add(signature)
                    record = evaluate(state, vector, ordinal)
                    score = observable_objective(record, fscore_weight)
                    attempt.update(candidate_id=record["candidate_id"], objective=score,
                                   status=record.get("repair_status", "evaluated"))
                    if score is not None and (state["score"] is None or score < state["score"] - 1e-10):
                        state.update(vector=vector, score=score, improved_sweep=True)
                        attempt["accepted"] = True
            except GeometryRepairIntegrationError:
                raise
            except Exception as exc:
                attempt.update(status="proposal_error", error=f"{type(exc).__name__}: {exc}")
            attempts.append(attempt)
            if progress is not None:
                progress(len(attempts), states)
            state["position"] += 1
            if state["position"] == len(state["moves"]) * 2:
                if not state["improved_sweep"]:
                    state["step"] *= 0.5
                state.update(position=0, improved_sweep=False)
                if state["step"] < min_step:
                    state["finished"] = True
    return attempts


def run_geometry_repair(*, seeds: list[dict], model: Any, compiler: Any,
                        executor: Any, context: Any, distance_fsq: Any,
                        scale: float, config: dict) -> dict:
    """Refine already compiled neural candidates without changing their parents."""
    import torch
    from cad_foundation.vla.action_ir import CanonicalActionIR, GeometryArgument
    from cad_vla_flow.profile_flow import (
        _to_profile_geometry_slots, _profile_geometry_slots_to_continuous,
        continuous_from_schema_tensors, topology_from_schema_tensors,
        topology_and_continuous_to_schema_tensors,
    )
    from cad_vla_flow.profile_schema import ProfileSchema
    from cad_vla_flow.rollout_profile import (
        _sparse_profile_geometry_audit, _profile_geometry_fsq_provenance,
        _cad_action, _quality_gate, _success_thresholds,
    )

    budget = int(config.get("repair_budget", 64))
    max_seeds = int(config.get("max_seeds", 4))
    step = float(config.get("initial_step_bins", 1.0))
    min_step = float(config.get("min_step_bins", 0.125))
    weight = float(config.get("fscore_weight", 0.05))
    oracle_conditioned = bool(config.get("diagnostic_only_gt_parents", False))
    if budget < 0 or max_seeds <= 0 or not math.isfinite(step) or not math.isfinite(min_step) or not 0 < min_step <= step:
        raise ValueError("invalid repair budget, seed count or step sizes")
    if not math.isfinite(weight) or weight < 0.0 or not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("invalid repair objective weight/normalization scale")
    flow = model.profile_flow
    fsq = flow.geometry_fsq
    capacity = flow.capacity
    eligible = [seed for seed in seeds if not oracle_conditioned or seed.get("hard_parent_exact") is True]
    baseline = [seed["record"] for seed in seeds]
    eligible_baseline = [seed["record"] for seed in eligible]
    before_selected = select_observable(baseline, weight)
    eligible_selected = select_observable(eligible_baseline, weight)
    records: list[dict] = []
    states: list[dict] = []
    exclusions: list[dict] = []
    seed_signatures: set[tuple] = set()

    def executable_signature(compiled: Any) -> str:
        return json.dumps({"action": compiled.action, "cad_action": compiled.cad_action,
                           "profile_specs": compiled.profile_specs,
                           "referenced_entities": compiled.referenced_entities},
                          sort_keys=True, separators=(",", ":"), allow_nan=False)

    executed_signatures = {executable_signature(seed["compiled"]) for seed in seeds
                           if seed.get("compiled") is not None and seed["record"].get("execution") is not None}

    def seed_order(seed: dict) -> tuple:
        score = observable_objective(seed["record"], weight)
        return (score is None, score if score is not None else 0.0,
                -float(seed["record"].get("pre_execution_score", 0.0)), seed["record"]["candidate_id"])

    for seed in sorted(eligible, key=seed_order):
        if not seed.get("compiled") or seed.get("action_ir") is None:
            exclusions.append({"candidate_id": seed["record"]["candidate_id"], "reason": "uncompiled_seed_unsupported"})
            continue
        if len(states) >= max_seeds:
            continue
        try:
            tensors = seed["profile_tensors"]
            topology = topology_from_schema_tensors(tensors, capacity)
            masks = topology.valid_masks(capacity)
            continuous = continuous_from_schema_tensors(tensors, topology, capacity)
            values, active = _to_profile_geometry_slots(continuous, topology, masks, capacity)
            indices = active.nonzero(as_tuple=False)
            slots = indices[:, -1].tolist()
            flat_values = values[active].detach().cpu().tolist()
            distance = float(seed["record"]["action_schema"]["parameters"]["signed_distance_mm"])
            direction = seed["record"]["action_schema"]["direction"]
            if direction not in {"PLUS", "MINUS"}:
                raise ValueError("repair supports only one-sided PLUS/MINUS distance")
            distance_sign = -1.0 if direction == "MINUS" else 1.0
            if distance != 0.0 and distance * distance_sign < 0.0:
                raise ValueError("seed signed distance conflicts with fixed direction")
            vector = [to_bin_coordinate(x, maximum=fsq.max_normalized_magnitude,
                       bins=fsq.bin_count, signed=(slot != 4)) for x, slot in zip(flat_values, slots)]
            vector.append(to_bin_coordinate(abs(distance) / scale,
                          maximum=distance_fsq.max_magnitude_ratio, bins=distance_fsq.bin_count, signed=False))
            # Same parents plus identical geometry need only one repair seed.
            signature = (repr(seed["record"]["action_schema"].get("operation")),
                         repr(seed["record"]["action_schema"].get("pointer")),
                         repr(seed["record"]["action_schema"].get("extent_type")),
                         repr(seed["record"]["action_schema"].get("direction")),
                         repr({k: v.detach().cpu().tolist() for k, v in topology.tensors().items()}),
                         tuple(round(x, 7) for x in vector))
            if signature in seed_signatures:
                exclusions.append({"candidate_id": seed["record"]["candidate_id"], "reason": "duplicate_seed"})
                continue
            seed_signatures.add(signature)
            # High-impact blocks first, then individual shared scalar slots.
            moves = [("distance", -1), ("translate_u", -1), ("translate_v", -1), ("scale", -1)]
            moves.extend(("coordinate", index) for index in range(len(slots)))
            states.append({"seed": seed, "seed_id": seed["record"]["candidate_id"],
                           "topology": topology, "masks": masks, "values": values,
                           "active": active, "slots": slots, "vector": vector,
                           "distance_sign": distance_sign,
                           "score": observable_objective(seed["record"], weight),
                           "step": step, "moves": moves, "position": 0,
                           "seen": {tuple(round(x, 9) for x in vector)}, "improved_sweep": False})
        except Exception as exc:
            exclusions.append({"candidate_id": seed["record"]["candidate_id"], "reason": f"seed_error:{type(exc).__name__}:{exc}"})

    if not states and any(row["reason"].startswith("seed_error:") for row in exclusions):
        raise RuntimeError(f"all repair seed initializations failed: {exclusions}")

    thresholds = _success_thresholds(config.get("evaluation_config") or {})

    def propose(state: dict, move: tuple[str, int], amount: float) -> list[float]:
        return proposal_vector(state["vector"], state["slots"], move, amount,
                               profile_maximum=fsq.max_normalized_magnitude,
                               profile_bins=fsq.bin_count, distance_bins=distance_fsq.bin_count)

    def evaluate(state: dict, vector: list[float], ordinal: int, *,
                 execute_candidate: bool = True, append_record: bool = True) -> dict:
        seed = state["seed"]
        parent = seed["record"]
        record = {"candidate_id": (f"geometry_refinement_{ordinal:05d}" if execute_candidate
                                   else f"geometry_roundtrip_{ordinal:05d}"),
                  "source": "geometry_refinement", "seed_candidate_id": state["seed_id"],
                  "neural_likelihood_available": False,
                  "selection_objective": "point_chamfer_norm_plus_weighted_fscore_deficit",
                  "action_schema": copy.deepcopy(parent["action_schema"]),
                  "topology_hard_constraint_satisfied": False,
                  "active_mask_hard_constraint_satisfied": False}
        if append_record:
            records.append(record)
        try:
            new_values = torch.zeros_like(state["values"])
            physical = [from_bin_coordinate(x, maximum=fsq.max_normalized_magnitude,
                        bins=fsq.bin_count, signed=(slot != 4)) for x, slot in zip(vector[:-1], state["slots"])]
            new_values[state["active"]] = torch.tensor(physical, dtype=new_values.dtype, device=new_values.device)
            encoded = fsq.encode_torch(new_values, fsq.slot_kinds, state["active"])
            decoded = fsq.decode_torch(encoded.codes, encoded.residual_unit, fsq.slot_kinds, state["active"])
            continuous, valid, _, _ = _profile_geometry_slots_to_continuous(
                decoded, state["active"], state["topology"], state["masks"], capacity)
            if not bool(valid.all()):
                raise ValueError("decoded repair fails geometric validity")
            tensors = topology_and_continuous_to_schema_tensors(
                state["topology"], continuous, capacity, seed["profile_tensors"]["plane"])
            new_topology = topology_from_schema_tensors(tensors, capacity)
            if not all(torch.equal(tensor, new_topology.tensors()[name]) for name, tensor in state["topology"].tensors().items()):
                raise ValueError("repair changed hard topology")
            check_values, check_active = _to_profile_geometry_slots(continuous, new_topology, state["masks"], capacity)
            if not torch.equal(check_active, state["active"]):
                raise ValueError("repair changed hard active mask")
            # Rebuild cell metadata after deterministic shared-vertex decoding.
            encoded = fsq.encode_torch(check_values, fsq.slot_kinds, check_active)
            diagnostics = {"raw_absolute_geometry_fallback_used": False,
                           "profile_geometry_fsq_contract_sha256": fsq.contract_sha256,
                           "profile_topology_log_probability": torch.zeros(1),
                           "profile_geometry_fsq_log_probability": torch.zeros(1),
                           "log_probability_role": "not_a_neural_sample_zero_audit_placeholder",
                           "profile_geometry_fsq_codes": encoded.codes,
                           "profile_geometry_fsq_active_mask": check_active,
                           "profile_geometry_residual_latent": encoded.residual_latent,
                           "profile_geometry_residual_unit": encoded.residual_unit,
                           "profile_geometry_interval_features": encoded.interval_features}
            _, _, sparse = _sparse_profile_geometry_audit(diagnostics,
                            expected_contract_sha256=fsq.contract_sha256, expected_total_log_probability=0.0)
            sparse["source"] = "geometry_refinement_reencoded_not_neural_sample"
            schema = ProfileSchema.from_tensors(
                {key: tensor[0].detach().cpu() for key, tensor in tensors.items()},
                normalization_scale=scale, support_plane=seed["schema"].profiles[0].plane,
                source={"generator": "geometry_refinement", "seed_candidate_id": state["seed_id"]})
            provenance = _profile_geometry_fsq_provenance(
                profile_tensors=tensors, profile_schema=schema, profile_flow=flow,
                sampling_diagnostics=diagnostics, sparse_audit=sparse)
            distance = state["distance_sign"] * scale * from_bin_coordinate(
                vector[-1], maximum=distance_fsq.max_magnitude_ratio,
                bins=distance_fsq.bin_count, signed=False)
            distance_encoding = distance_fsq.encode_magnitude(abs(distance), scale_mm=scale)
            interval = distance_encoding.bin
            action = record["action_schema"]
            compiled = compiler.compile_flow_action(
                schema, profile_geometry_fsq_provenance=provenance,
                cad_action=_cad_action(action["operation"], action["extent_type"], distance),
                action="extrude", referenced_entities=[str(action["pointer"])],
                diagnostics={"source": "geometry_refinement", "primitive_fallback_used": False,
                             "ordered_magnitude_fsq_sha256": distance_fsq.contract_sha256})
            binding = compiled.diagnostics.get("profile_geometry_fsq_provenance") or {}
            if binding.get("verified") is not True or not binding.get("binding_sha256"):
                raise ValueError("strict compiler did not verify repair FSQ provenance")
            executed_distance = float(compiled.cad_action["extent_one"]["distance"]["value"])
            action["parameters"] = {
                "ordered_fsq": {"schema": distance_fsq.schema, "code": distance_encoding.code,
                    "bin_count": distance_fsq.bin_count,
                    "interval_ratio": {"lower_inclusive": interval.lower_ratio, "center": interval.center_ratio,
                        "upper": interval.upper_ratio, "upper_inclusive": distance_encoding.code == distance_fsq.bin_count - 1},
                    "interval_mm_magnitude": {"lower_inclusive": interval.lower_ratio * scale,
                        "center": interval.center_ratio * scale, "upper": interval.upper_ratio * scale}},
                "within_bin_residual_unit": distance_encoding.unit_residual,
                "within_bin_residual_atanh": distance_encoding.atanh_latent,
                "pre_quantization_signed_distance_mm": distance,
                "signed_distance_mm": executed_distance,
                "authoritative_source": "geometry_refinement_reencoded_fsq_plus_residual",
                "cad_authoritative_source": "compiled_int64_cad_ticks"}
            if seed["action_ir"].task != "one_step_causal_profile_flow":
                raise ValueError("repair seed task does not enable strict executor provenance gate")
            geometry = [GeometryArgument(
                group="ORDERED_MAGNITUDE_FSQ", field="extrude.distance_one",
                code=distance_encoding.code, coarse_value=interval.center_ratio * scale,
                refined_value=executed_distance, scale=scale,
                metadata={"schema": distance_fsq.schema, "contract_sha256": distance_fsq.contract_sha256,
                    "direction": action["direction"], "lower_ratio": interval.lower_ratio,
                    "upper_ratio": interval.upper_ratio, "residual_unit": distance_encoding.unit_residual,
                    "residual_atanh": distance_encoding.atanh_latent, "source": "geometry_refinement",
                    "authoritative_source": "compiled_int64_cad_ticks"})]
            action_ir = CanonicalActionIR(
                action=seed["action_ir"].action, dataset=seed["action_ir"].dataset,
                task=seed["action_ir"].task, enums=copy.deepcopy(seed["action_ir"].enums),
                pointers=copy.deepcopy(seed["action_ir"].pointers), geometry=geometry,
                policy_log_probability=0.0,  # Interface placeholder, never a ranking signal.
                metadata={"source": "geometry_refinement", "seed_candidate_id": state["seed_id"],
                          "neural_likelihood_available": False,
                          "profile_geometry_fsq_binding_sha256": binding["binding_sha256"]})
            record.update(topology_hard_constraint_satisfied=True, active_mask_hard_constraint_satisfied=True,
                          profile_geometry_fsq_audit=sparse,
                          profile_geometry_fsq_binding_sha256=binding["binding_sha256"],
                          profile_schema_raw_decoded=schema.to_dict(),
                          profile_schema=compiler.validate(schema).to_dict(),
                          profile_diagnostics=compiler.diagnostics(schema).to_json(), compiled_action=compiled.to_json())
            signature = executable_signature(compiled)
            if not execute_candidate:
                record["repair_status"] = "roundtrip_compiled"
                record["compiled_payload_equal_to_seed"] = signature == executable_signature(seed["compiled"])
                return record
            if signature in executed_signatures:
                record["repair_status"] = "duplicate_executable_geometry_skipped"
                return record
            executed_signatures.add(signature)
        except (AttributeError, TypeError, ImportError, NameError) as exc:
            raise GeometryRepairIntegrationError(f"geometry repair integration error: {type(exc).__name__}: {exc}") from exc
        except Exception as exc:
            record.update(repair_status="compile_failed", error=f"{type(exc).__name__}: {exc}")
            return record
        try:
            result = executor.execute(compiled, action_ir, context, candidate_id=record["candidate_id"])
            record["execution"] = result.to_json()
            quality, failures = _quality_gate(result, thresholds)
            record.update(next_step_quality_pass=quality, next_step_quality_failures=failures,
                          repair_status="executed" if result.executed else "execution_failed")
        except (AttributeError, TypeError, ImportError, NameError) as exc:
            raise GeometryRepairIntegrationError(f"geometry repair executor integration error: {type(exc).__name__}: {exc}") from exc
        except Exception as exc:
            record.update(repair_status="execution_failed", error=f"{type(exc).__name__}: {exc}")
        record["observable_objective"] = observable_objective(record, weight)
        return record

    roundtrip_checks = []
    checked_states = []
    with torch.inference_mode():
        for index, state in enumerate(states):
            check = evaluate(state, state["vector"], index,
                             execute_candidate=False, append_record=False)
            succeeded = check.get("repair_status") == "roundtrip_compiled"
            roundtrip_checks.append({"seed_candidate_id": state["seed_id"],
                                     "passed": succeeded,
                                     "compiled_payload_equal_to_seed": check.get("compiled_payload_equal_to_seed"),
                                     "error": check.get("error")})
            if succeeded:
                checked_states.append(state)
            else:
                exclusions.append({"candidate_id": state["seed_id"],
                                   "reason": f"no_op_roundtrip_failed:{check.get('error')}"})
    if states and not checked_states:
        raise RuntimeError(f"all eligible repair seeds failed strict no-op roundtrip: {roundtrip_checks}")
    states = checked_states

    progress_path = Path(context.output_root).parent / "geometry_repair_progress.json"

    def progress(completed: int, current_states: list[dict], phase: str = "repairing") -> None:
        scores = [state["score"] for state in current_states if state["score"] is not None]
        if before_selected is not None:
            scores.append(observable_objective(before_selected, weight))
        value = {"schema": "cad_vla_flow.geometry_repair_progress.v1", "phase": phase,
                 "attempt": completed, "budget": budget, "seeds": len(current_states),
                 "best_objective": min(scores) if scores else None,
                 "mode": "diagnostic_gt_parents" if oracle_conditioned else "predicted_parents"}
        temporary = progress_path.with_name(f".{progress_path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, progress_path)

    progress(0, states)
    with torch.inference_mode():
        attempts = bounded_pattern_search(states, budget=budget, propose=propose, evaluate=evaluate,
                                          min_step=min_step, fscore_weight=weight, progress=progress)
    progress(len(attempts), states, "complete" if states else "no_eligible_compiled_seeds")
    selected = select_observable(baseline + records, weight)
    return {"schema": "cad_vla_flow.geometry_repair.v1",
            "status": "complete" if states else "no_eligible_compiled_seeds",
            "mode": "diagnostic_gt_parents" if oracle_conditioned else "predicted_parents",
            "config": {key: value for key, value in config.items() if key != "evaluation_config"},
            "selection_policy": "valid_execution_min_point_chamfer_norm_plus_fscore_deficit",
            "target_point_cloud_assumed_available": True,
            "selection_target_point_path": str(context.goal_point_path),
            "selection_target_role": "provided_single_step_surrogate_next_point_cloud",
            "additional_observation_vs_final_goal_only_model": True,
            "target_cad_kernel_metrics_used_for_selection": False,
            "search_stop_uses_gt_quality": False,
            "baseline_selected_candidate_id": before_selected["candidate_id"] if before_selected else None,
            "selected_candidate_id": selected["candidate_id"] if selected else None,
            "baseline_selected": before_selected, "selected": selected,
            "eligible_baseline_selected": eligible_selected,
            "eligible_baseline_strict_oracle": any(strict_quality_audit(row) for row in eligible_baseline),
            "eligible_after_strict_oracle": any(strict_quality_audit(row) for row in eligible_baseline + records),
            "baseline_candidate_count": len(baseline),
            "eligible_baseline_candidate_count": len(eligible_baseline),
            "initial_objective": observable_objective(before_selected, weight) if before_selected else None,
            "best_objective": observable_objective(selected, weight) if selected else None,
            "baseline_strict_oracle": any(strict_quality_audit(row) for row in baseline),
            "after_strict_oracle": any(strict_quality_audit(row) for row in baseline + records),
            "baseline_selected_strict_pass": strict_quality_audit(before_selected) if before_selected else False,
            "selected_strict_pass": strict_quality_audit(selected) if selected else False,
            "seeds_considered": len(eligible), "seeds_used": len(states),
            "excluded_uncompiled": max(0, int(config.get("total_decoded_candidates", len(seeds))) - len(seeds))
                 + sum(row["reason"] == "uncompiled_seed_unsupported" for row in exclusions),
            "seed_exclusions": exclusions,
            "seed_roundtrip_checks": roundtrip_checks,
            "seeds": [{"candidate_id": state["seed_id"], "active_scalar_count": len(state["slots"]),
                       "final_step_bins": state["step"], "final_objective": state["score"]} for state in states],
            "attempt_count": len(attempts),
            "compile_failures": sum(row.get("repair_status") == "compile_failed" for row in records),
            "execution_failures": sum(row.get("repair_status") == "execution_failed" for row in records),
            "executed_count": sum((row.get("execution") or {}).get("executed") is True for row in records),
            "attempts": attempts, "candidates": records}
