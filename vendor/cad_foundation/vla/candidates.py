"""K-candidate proposal, auxiliary scoring, and deterministic selection."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any

import torch
from torch import nn

from cad_foundation.vla.action_ir import CanonicalActionIR, curve_metadata_from_enums, parse_action_tokens
from cad_foundation.vla.generation import GeneratedAction, generate_action_sequences
from cad_foundation.vla.quantization import TypedScalarQuantizer
from cad_foundation.vla.refinement import DEFAULT_REFINEMENT_LAYOUT
from cad_foundation.vla.schema import SequenceToken, TokenKind
from cad_foundation.vla.vocab import CADVLAVocabulary


@dataclass
class ActionCandidate:
    candidate_id: str
    sample_index: int
    generated: GeneratedAction
    action_ir: CanonicalActionIR
    predicted_effect: dict[str, float] = field(default_factory=dict)
    predicted_value: float = 0.0
    scalar_residuals: dict[int, float] = field(default_factory=dict)
    structured_refinement: list[float] | None = None
    structured_mask: list[bool] | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "sample_index": self.sample_index,
            "generated": self.generated.to_json(),
            "action_ir": self.action_ir.to_json(),
            "predicted_effect": self.predicted_effect,
            "predicted_value": self.predicted_value,
            "scalar_residuals": {str(key): value for key, value in self.scalar_residuals.items()},
            "structured_refinement": self.structured_refinement,
            "structured_mask": self.structured_mask,
        }


def _repeat_value(value: Any, repeats: int, batch_size: int) -> Any:
    if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == batch_size:
        return value.repeat_interleave(repeats, dim=0)
    if isinstance(value, dict):
        return {key: _repeat_value(child, repeats, batch_size) for key, child in value.items()}
    if isinstance(value, list) and len(value) == batch_size:
        return [child for child in value for _ in range(repeats)]
    if isinstance(value, tuple) and len(value) == batch_size:
        return tuple(child for child in value for _ in range(repeats))
    return value


def repeat_context_batch(batch: dict[str, Any], repeats: int) -> dict[str, Any]:
    batch_size = int(batch["current_points"].shape[0])
    return {key: _repeat_value(value, repeats, batch_size) for key, value in batch.items()}


def _sequence_key(tokens: list[SequenceToken]) -> tuple[tuple[int, str, str], ...]:
    return tuple((int(token.kind), str(token.value), str(token.aux or "")) for token in tokens)


def _candidate_id(sample_index: int, tokens: list[SequenceToken]) -> str:
    digest = hashlib.sha1(repr(_sequence_key(tokens)).encode("utf-8")).hexdigest()[:12]
    return f"candidate_{sample_index:03d}_{digest}"


def _encode_sequences(
    sequences: list[list[SequenceToken]],
    vocab: CADVLAVocabulary,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    max_length = max(len(sequence) - 1 for sequence in sequences)
    batch = len(sequences)
    kinds = torch.full((batch, max_length), int(TokenKind.PAD), dtype=torch.long, device=device)
    values = torch.zeros((batch, max_length), dtype=torch.long, device=device)
    aux = torch.zeros((batch, max_length), dtype=torch.long, device=device)
    routing_aux = torch.zeros_like(aux)
    mask = torch.zeros((batch, max_length), dtype=torch.bool, device=device)
    for row, sequence in enumerate(sequences):
        for column, token in enumerate(sequence[:-1]):
            kinds[row, column] = int(token.kind)
            mask[row, column] = True
            if token.kind is TokenKind.STATIC:
                values[row, column] = vocab.static_id(str(token.value))
                if column + 1 < len(sequence):
                    next_token = sequence[column + 1]
                    if next_token.kind is TokenKind.POINTER:
                        routing_aux[row, column] = vocab.role_id(str(next_token.aux))
                    elif next_token.kind is TokenKind.GEOMETRY:
                        routing_aux[row, column] = vocab.group_id(str(next_token.aux))
            elif token.kind is TokenKind.POINTER:
                values[row, column] = int(token.value)
                aux[row, column] = vocab.role_id(str(token.aux))
            elif token.kind is TokenKind.GEOMETRY:
                values[row, column] = int(token.value)
                aux[row, column] = vocab.group_id(str(token.aux))
    return {
        "input_kind": kinds,
        "input_value": values,
        "input_aux": aux,
        "routing_aux": routing_aux,
        "action_mask": mask,
    }


def _structured_masks(actions: list[CanonicalActionIR], device: torch.device) -> torch.Tensor:
    layout = DEFAULT_REFINEMENT_LAYOUT
    masks = torch.zeros((len(actions), layout.total_dim), dtype=torch.bool, device=device)
    for row, action in enumerate(actions):
        if action.action.lower() not in {"create_sketch_profile", "create_sketch", "sketch"}:
            continue
        masks[row, layout.sketch_slice] = True
        masks[row, layout.bbox_slice] = True
        _, valid, _, _ = curve_metadata_from_enums(action)
        for curve_index, is_valid in enumerate(valid[: layout.curve_slots]):
            if not is_valid:
                continue
            start = layout.curve_slice.start + curve_index * layout.curve_dim
            masks[row, start:start + layout.curve_dim] = True
    return masks


@torch.no_grad()
def attach_candidate_auxiliaries(
    model: nn.Module,
    batch: dict[str, Any],
    generated: list[GeneratedAction],
    vocab: CADVLAVocabulary,
    *,
    entities: list[list[dict[str, Any]]] | None = None,
    flow_steps: int = 24,
    flow_seed: int = 0,
) -> list[ActionCandidate]:
    device = batch["current_points"].device
    encoded = _encode_sequences([item.tokens for item in generated], vocab, device)
    score_batch = dict(batch)
    for key in (
        "refinement_target", "refinement_mask", "refinement_scale",
        "effect_target", "effect_mask", "candidate_score_target", "candidate_score_valid",
    ):
        score_batch.pop(key, None)
    score_batch.update(encoded)
    outputs = model(score_batch)
    effect_names = (
        "execution_success", "goal_improvement", "goal_distance_after",
        "constraint_satisfaction", "program_cost",
    )
    effect = outputs.get("effect_predictions")
    value = outputs.get("candidate_value")
    residual = outputs.get("scalar_residual")
    condition = outputs.get("action_condition")
    structured = None
    quantizer = TypedScalarQuantizer(vocab.geometry_specs)
    preliminary_irs = [
        parse_action_tokens(
            item.tokens,
            entities=(entities[row] if entities is not None and row < len(entities) else []),
            quantizer=quantizer,
            policy_log_probability=item.log_probability,
        )
        for row, item in enumerate(generated)
    ]
    structured_mask_tensor = _structured_masks(preliminary_irs, device)
    raw_model = model.module if hasattr(model, "module") else model
    flow_refiner = getattr(raw_model, "structured_refiner", None)
    if flow_refiner is not None and condition is not None:
        structured = flow_refiner.sample(
            condition=condition,
            mask=structured_mask_tensor,
            steps=flow_steps,
            seed=flow_seed,
        )

    results: list[ActionCandidate] = []
    for row, item in enumerate(generated):
        scalar_residuals: dict[int, float] = {}
        if residual is not None:
            for token_index, token in enumerate(item.tokens):
                if token.kind is TokenKind.GEOMETRY and token_index > 0:
                    scalar_residuals[token_index] = float(residual[row, token_index - 1].item())
        learned_value = float(value[row].item()) if value is not None else 0.0
        ir = parse_action_tokens(
            item.tokens,
            entities=(entities[row] if entities is not None and row < len(entities) else []),
            quantizer=quantizer,
            scalar_residuals=scalar_residuals,
            policy_log_probability=item.log_probability,
            learned_value=learned_value,
        )
        predicted_effect = {
            name: float(effect[row, index].item())
            for index, name in enumerate(effect_names)
        } if effect is not None else {}
        results.append(
            ActionCandidate(
                candidate_id=_candidate_id(row, item.tokens),
                sample_index=row,
                generated=item,
                action_ir=ir,
                predicted_effect=predicted_effect,
                predicted_value=learned_value,
                scalar_residuals=scalar_residuals,
                structured_refinement=(structured[row].detach().cpu().tolist() if structured is not None else None),
                structured_mask=(
                    structured_mask_tensor[row].detach().cpu().bool().tolist()
                    if structured is not None else None
                ),
            )
        )
    return results


@torch.no_grad()
def generate_action_candidates(
    model: nn.Module,
    batch: dict[str, Any],
    vocab: CADVLAVocabulary,
    *,
    num_candidates: int,
    max_tokens: int,
    temperature: float = 0.9,
    top_k: int = 32,
    include_greedy: bool = True,
    use_static_successors: bool = True,
    entities: list[list[dict[str, Any]]] | None = None,
    flow_steps: int = 24,
    flow_seed: int = 0,
    forced_action: str | None = None,
) -> list[list[ActionCandidate]]:
    """Generate K proposals per state, preserving multiple valid paths."""

    count = max(int(num_candidates), 1)
    batch_size = int(batch["current_points"].shape[0])
    per_sample: list[list[GeneratedAction]] = [[] for _ in range(batch_size)]
    if include_greedy:
        greedy = generate_action_sequences(
            model, batch, vocab,
            max_tokens=max_tokens,
            strategy="greedy",
            use_static_successors=use_static_successors,
            forced_action=forced_action,
        )
        for row, result in enumerate(greedy):
            per_sample[row].append(result)

    sample_count = count - int(include_greedy)
    if sample_count > 0:
        repeated = repeat_context_batch(batch, sample_count)
        sampled = generate_action_sequences(
            model, repeated, vocab,
            max_tokens=max_tokens,
            strategy="sample",
            temperature=temperature,
            top_k=top_k,
            use_static_successors=use_static_successors,
            forced_action=forced_action,
        )
        for repeated_index, result in enumerate(sampled):
            sample_index = repeated_index // sample_count
            per_sample[sample_index].append(result)

    unique_flat: list[GeneratedAction] = []
    owner: list[int] = []
    for sample_index, candidates in enumerate(per_sample):
        seen: set[tuple[tuple[int, str, str], ...]] = set()
        for candidate in candidates:
            key = _sequence_key(candidate.tokens)
            if key in seen:
                continue
            seen.add(key)
            unique_flat.append(candidate)
            owner.append(sample_index)

    if not unique_flat:
        return [[] for _ in range(batch_size)]
    selected_indices = torch.tensor(owner, device=batch["current_points"].device, dtype=torch.long)

    def select(value: Any) -> Any:
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == batch_size:
            return value.index_select(0, selected_indices)
        if isinstance(value, dict):
            return {key: select(child) for key, child in value.items()}
        if isinstance(value, list) and len(value) == batch_size:
            return [value[index] for index in owner]
        return value

    scoring_batch = {key: select(value) for key, value in batch.items()}
    scoring_entities = [entities[index] for index in owner] if entities is not None else None
    attached = attach_candidate_auxiliaries(
        model,
        scoring_batch,
        unique_flat,
        vocab,
        entities=scoring_entities,
        flow_steps=flow_steps,
        flow_seed=flow_seed,
    )
    grouped: list[list[ActionCandidate]] = [[] for _ in range(batch_size)]
    for candidate, sample_index in zip(attached, owner, strict=True):
        candidate.sample_index = sample_index
        candidate.candidate_id = _candidate_id(sample_index, candidate.generated.tokens)
        grouped[sample_index].append(candidate)
    return grouped
