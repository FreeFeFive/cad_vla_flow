"""Free-running typed autoregressive generation for CAD-VLA actions.

The action stream has one temporal order but three output domains. A generated
static slot token deterministically selects the domain for the following value:

* ``<POINTER_SLOT:ROLE>`` routes to the current sample's entity table.
* ``<GEOMETRY_SLOT:GROUP:FIELD>`` routes to a typed geometry codebook.
* every other position routes to the fixed static CAD vocabulary.

No target token, target role, or target geometry group is read while generating.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from cad_foundation.vla.schema import (
    BEGIN_CURVE_TOKEN,
    BEGIN_LIST_TOKEN,
    BEGIN_LOOP_TOKEN,
    BOS_TOKEN,
    END_CURVE_TOKEN,
    END_LIST_TOKEN,
    END_LOOP_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    SequenceToken,
    TokenKind,
    action_token,
    count_from_token,
    geometry_group_from_slot_token,
    pointer_role_from_slot_token,
    validate_sequence,
)
from cad_foundation.vla.vocab import CADVLAVocabulary
from cad_foundation.vla.quantization import TypedScalarQuantizer


# Counts are bounded by the compatible candidates in the current entity table.
# A global one-profile cap silently changed valid Fusion actions and made GT and
# generated programs obey different grammars.
DEFAULT_POINTER_COUNT_LIMITS: dict[tuple[str, str], int] = {}


@dataclass(frozen=True)
class GeneratedAction:
    tokens: list[SequenceToken]
    finished: bool
    error: str | None = None
    log_probability: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "tokens": [token.to_json() for token in self.tokens],
            "finished": self.finished,
            "error": self.error,
            "log_probability": self.log_probability,
        }


@dataclass(frozen=True)
class _ListConstraint:
    start: int
    name: str
    expected: int
    kind: str
    role: str | None = None
    begin_item: str | None = None
    end_item: str | None = None


def next_token_domain(tokens: list[SequenceToken]) -> tuple[TokenKind, str | None]:
    """Infer the next value domain solely from the generated prefix."""
    if not tokens:
        return TokenKind.STATIC, None
    last = tokens[-1]
    if last.kind is TokenKind.STATIC:
        role = pointer_role_from_slot_token(last.value)
        if role is not None:
            return TokenKind.POINTER, role
        group = geometry_group_from_slot_token(last.value)
        if group is not None:
            return TokenKind.GEOMETRY, group
    return TokenKind.STATIC, None


def validate_typed_sequence(tokens: list[SequenceToken]) -> None:
    """Validate BOS/EOS plus the slot-to-value typed routing contract."""
    validate_sequence(tokens)
    for index, token in enumerate(tokens[:-1]):
        if token.kind is not TokenKind.STATIC:
            continue
        role = pointer_role_from_slot_token(token.value)
        if role is not None:
            value = tokens[index + 1]
            if value.kind is not TokenKind.POINTER or value.aux != role:
                raise ValueError(f"Pointer slot {role} is not followed by its pointer value")
        group = geometry_group_from_slot_token(token.value)
        if group is not None:
            value = tokens[index + 1]
            if value.kind is not TokenKind.GEOMETRY or value.aux != group:
                raise ValueError(f"Geometry slot {group} is not followed by its code value")

    list_stack: list[int] = []
    for index, token in enumerate(tokens):
        if token.kind is not TokenKind.STATIC:
            continue
        if token.value == BEGIN_LIST_TOKEN:
            list_stack.append(index)
            continue
        if token.value != END_LIST_TOKEN:
            continue
        if not list_stack:
            raise ValueError("<END_LIST> does not have a matching <BEGIN_LIST>")
        start = list_stack.pop()
        constraint = _constraint_for_list(tokens, start)
        if constraint is None:
            continue
        observed = _list_observed_count(tokens, constraint, stop=index)
        if observed != constraint.expected:
            raise ValueError(
                f"List {constraint.name} declares {constraint.expected} item(s) but contains {observed}"
            )
        if constraint.kind == "pointer":
            pointers = [
                (str(item.aux), int(item.value))
                for item in tokens[start + 1 : index]
                if item.kind is TokenKind.POINTER and item.aux == constraint.role
            ]
            if len(pointers) != len(set(pointers)):
                raise ValueError(f"Pointer list {constraint.role} contains duplicate entities")
    if list_stack:
        raise ValueError("<BEGIN_LIST> does not have a matching <END_LIST>")


def _encode_prefixes(
    sequences: list[list[SequenceToken]],
    vocab: CADVLAVocabulary,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    length = max(len(sequence) for sequence in sequences)
    shape = (len(sequences), length)
    kinds = torch.full(shape, int(TokenKind.PAD), dtype=torch.long, device=device)
    values = torch.zeros(shape, dtype=torch.long, device=device)
    aux = torch.zeros(shape, dtype=torch.long, device=device)
    routing_aux = torch.zeros(shape, dtype=torch.long, device=device)
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    for row, sequence in enumerate(sequences):
        for column, token in enumerate(sequence):
            kinds[row, column] = int(token.kind)
            if token.kind is TokenKind.STATIC:
                values[row, column] = vocab.static_id(str(token.value))
            elif token.kind is TokenKind.POINTER:
                values[row, column] = int(token.value)
                aux[row, column] = vocab.role_id(str(token.aux))
            elif token.kind is TokenKind.GEOMETRY:
                values[row, column] = int(token.value)
                aux[row, column] = vocab.group_id(str(token.aux))
            mask[row, column] = True
        expected_kind, expected_aux = next_token_domain(sequence)
        if expected_kind is TokenKind.POINTER and expected_aux is not None:
            routing_aux[row, len(sequence) - 1] = vocab.role_id(expected_aux)
        elif expected_kind is TokenKind.GEOMETRY and expected_aux is not None:
            routing_aux[row, len(sequence) - 1] = vocab.group_id(expected_aux)
    return kinds, values, aux, routing_aux, mask


def _last_static_token(tokens: list[SequenceToken]) -> str | None:
    for token in reversed(tokens):
        if token.kind is TokenKind.STATIC:
            return str(token.value)
    return None


def _current_action_name(tokens: list[SequenceToken]) -> str | None:
    prefix = "<ACTION:"
    for token in tokens:
        if token.kind is not TokenKind.STATIC:
            continue
        value = str(token.value)
        if value.startswith(prefix) and value.endswith(">"):
            return value[len(prefix) : -1]
    return None


def _apply_forced_action_mask(
    allowed: torch.Tensor,
    tokens: list[SequenceToken],
    vocab: CADVLAVocabulary,
    forced_action: str | None,
) -> None:
    """Restrict the first generated action family for executor diagnostics."""

    if forced_action is None or _current_action_name(tokens) is not None:
        return
    action_ids = [
        token_id
        for token, token_id in vocab.static_to_id.items()
        if token.startswith("<ACTION:")
    ]
    if not action_ids or not any(bool(allowed[token_id].item()) for token_id in action_ids):
        return
    required_token = action_token(forced_action)
    required_id = vocab.static_to_id.get(required_token)
    if required_id is None:
        raise ValueError(f"Forced action is not in the static vocabulary: {required_token}")
    if not bool(allowed[required_id].item()):
        previous = _last_static_token(tokens)
        raise ValueError(
            f"Forced action {required_token} is invalid after {previous}; "
            "check the dataset/task prefix and static successor graph"
        )
    allowed.fill_(False)
    allowed[required_id] = True


def _unclosed_marker_start(
    tokens: list[SequenceToken],
    begin_token: str,
    end_token: str,
) -> int | None:
    depth = 0
    for index in range(len(tokens) - 1, -1, -1):
        token = tokens[index]
        if token.kind is not TokenKind.STATIC:
            continue
        if token.value == end_token:
            depth += 1
        elif token.value == begin_token:
            if depth == 0:
                return index
            depth -= 1
    return None


def _constraint_for_list(tokens: list[SequenceToken], start: int) -> _ListConstraint | None:
    if start <= 0:
        return None
    preceding = tokens[start - 1]
    if preceding.kind is not TokenKind.STATIC:
        return None
    parsed = count_from_token(preceding.value)
    if parsed is None:
        return None
    name, expected = parsed
    if name.startswith("POINTER."):
        return _ListConstraint(start, name, expected, "pointer", name.split(".", 1)[1])
    if name == "SKETCH.LOOPS":
        return _ListConstraint(
            start,
            name,
            expected,
            "block",
            begin_item=BEGIN_LOOP_TOKEN,
            end_item=END_LOOP_TOKEN,
        )
    if name in {"SKETCH.CURVES", "SKETCH.LOOP.CURVES"}:
        return _ListConstraint(
            start,
            name,
            expected,
            "block",
            begin_item=BEGIN_CURVE_TOKEN,
            end_item=END_CURVE_TOKEN,
        )
    return _ListConstraint(start, name, expected, "generic")


def _active_list_constraint(tokens: list[SequenceToken]) -> _ListConstraint | None:
    start = _unclosed_marker_start(tokens, BEGIN_LIST_TOKEN, END_LIST_TOKEN)
    return _constraint_for_list(tokens, start) if start is not None else None


def _list_observed_count(
    tokens: list[SequenceToken],
    constraint: _ListConstraint,
    *,
    stop: int | None = None,
) -> int:
    segment = tokens[constraint.start + 1 : stop]
    if constraint.kind == "pointer":
        return sum(
            item.kind is TokenKind.POINTER and item.aux == constraint.role
            for item in segment
        )
    if constraint.kind == "block" and constraint.begin_item is not None:
        return sum(
            item.kind is TokenKind.STATIC and item.value == constraint.begin_item
            for item in segment
        )
    return 0


def _apply_structure_count_mask(
    allowed: torch.Tensor,
    tokens: list[SequenceToken],
    vocab: CADVLAVocabulary,
) -> None:
    if tokens and tokens[-1].kind is TokenKind.STATIC:
        parsed = count_from_token(tokens[-1].value)
        if parsed is not None:
            name, _ = parsed
            starts_counted_list = (
                name.startswith("POINTER.")
                or name in {"SKETCH.LOOPS", "SKETCH.CURVES", "SKETCH.LOOP.CURVES"}
            )
            if starts_counted_list:
                begin_list_id = vocab.static_to_id.get(BEGIN_LIST_TOKEN)
                if begin_list_id is not None:
                    allowed.fill_(False)
                    allowed[begin_list_id] = True
                return
    constraint = _active_list_constraint(tokens)
    if constraint is None or constraint.kind == "generic":
        return
    observed = _list_observed_count(tokens, constraint)
    end_list_id = vocab.static_to_id.get(END_LIST_TOKEN)
    if observed < constraint.expected:
        if end_list_id is not None:
            allowed[end_list_id] = False
        return

    if constraint.kind == "pointer" and constraint.role is not None:
        slot_id = vocab.static_to_id.get(f"<POINTER_SLOT:{constraint.role}>")
        if slot_id is not None:
            allowed[slot_id] = False
    elif constraint.kind == "block" and constraint.begin_item is not None:
        begin_id = vocab.static_to_id.get(constraint.begin_item)
        if begin_id is not None:
            allowed[begin_id] = False
        if (
            constraint.end_item is not None
            and _unclosed_marker_start(tokens, constraint.begin_item, constraint.end_item) is not None
        ):
            return

    # Once the declared number of complete items has been emitted, close the
    # list deterministically instead of letting the model shorten or extend it.
    if end_list_id is not None:
        allowed.fill_(False)
        allowed[end_list_id] = True


def _entity_candidates_for_role(
    batch: dict[str, Any],
    row: int,
    role: str,
    vocab: CADVLAVocabulary,
) -> torch.Tensor:
    valid = batch["entity_mask"][row].bool().clone()
    allowed_types = vocab.pointer_role_allowed_entity_types.get(role) or []
    if not allowed_types:
        return valid
    allowed_ids = {
        vocab.entity_type_to_id[entity_type]
        for entity_type in allowed_types
        if entity_type in vocab.entity_type_to_id
    }
    type_ids = batch["entity_type_ids"][row]
    type_valid = torch.zeros_like(valid)
    for type_id in allowed_ids:
        type_valid |= type_ids == int(type_id)
    return valid & type_valid


def _apply_pointer_count_capacity_mask(
    allowed: torch.Tensor,
    batch: dict[str, Any],
    row: int,
    vocab: CADVLAVocabulary,
    tokens: list[SequenceToken],
) -> None:
    """Do not let the policy promise impossible or unsafe pointer counts."""

    capacities: dict[str, int] = {}
    action_name = _current_action_name(tokens)
    for token, token_id in vocab.static_to_id.items():
        parsed = count_from_token(token)
        if parsed is None or not parsed[0].startswith("POINTER."):
            continue
        name, count = parsed
        role = name.split(".", 1)[1]
        if role not in capacities:
            capacities[role] = int(_entity_candidates_for_role(batch, row, role, vocab).sum().item())
        if count > capacities[role]:
            allowed[token_id] = False
            continue
        limit = DEFAULT_POINTER_COUNT_LIMITS.get((str(action_name or "").upper(), name))
        if limit is not None and count > int(limit):
            allowed[token_id] = False


def _static_mask(
    tokens: list[SequenceToken],
    vocab: CADVLAVocabulary,
    device: torch.device,
    *,
    use_static_successors: bool,
    enforce_structure_counts: bool,
    batch: dict[str, Any] | None = None,
    row: int | None = None,
) -> torch.Tensor:
    allowed = torch.ones(len(vocab.static_to_id), dtype=torch.bool, device=device)
    for token in (PAD_TOKEN, UNK_TOKEN, BOS_TOKEN):
        token_id = vocab.static_to_id.get(token)
        if token_id is not None:
            allowed[token_id] = False
    previous = _last_static_token(tokens)
    successors = vocab.static_successors.get(previous or "", []) if use_static_successors else []
    if successors:
        allowed.fill_(False)
        for successor in successors:
            token_id = vocab.static_to_id.get(successor)
            if token_id is not None:
                allowed[token_id] = True
    for token, token_id in vocab.static_to_id.items():
        role = pointer_role_from_slot_token(token)
        if role is not None and role not in vocab.pointer_role_to_id:
            allowed[token_id] = False
        group = geometry_group_from_slot_token(token)
        if group is not None and group not in vocab.geometry_group_to_id:
            allowed[token_id] = False
    if enforce_structure_counts:
        _apply_structure_count_mask(allowed, tokens, vocab)
        if batch is not None and row is not None:
            _apply_pointer_count_capacity_mask(allowed, batch, row, vocab, tokens)
    return allowed


def _pointer_mask(
    batch: dict[str, Any],
    row: int,
    role: str,
    vocab: CADVLAVocabulary,
    tokens: list[SequenceToken] | None = None,
    *,
    prevent_repeats: bool = True,
) -> torch.Tensor:
    valid = _entity_candidates_for_role(batch, row, role, vocab)
    if prevent_repeats and tokens:
        start = _unclosed_marker_start(tokens, BEGIN_LIST_TOKEN, END_LIST_TOKEN)
        if start is not None:
            used = {
                int(token.value)
                for token in tokens[start + 1 :]
                if token.kind is TokenKind.POINTER and token.aux == role
            }
            for index in used:
                if 0 <= index < valid.numel():
                    valid[index] = False
    return valid


def _select_index(
    logits: torch.Tensor,
    valid: torch.Tensor,
    *,
    strategy: str,
    temperature: float,
    top_k: int,
) -> tuple[int, float]:
    if not bool(valid.any().item()):
        raise ValueError("No valid candidates for the next token")
    scores = logits.float().masked_fill(~valid, -torch.inf)
    if not bool(torch.isfinite(scores[valid]).all().item()):
        raise FloatingPointError("Non-finite generation logits")
    if strategy == "greedy":
        selected = int(scores.argmax(dim=-1).item())
    elif strategy == "sample":
        scaled = scores / max(float(temperature), 1.0e-6)
        if top_k > 0:
            count = min(int(top_k), int(valid.sum().item()))
            threshold = torch.topk(scaled, count).values[-1]
            scaled = scaled.masked_fill(scaled < threshold, -torch.inf)
        probabilities = torch.softmax(scaled, dim=-1)
        selected = int(torch.multinomial(probabilities, 1).item())
    else:
        raise ValueError(f"Unknown generation strategy: {strategy}")
    log_probability = float(torch.log_softmax(scores, dim=-1)[selected].item())
    if not math.isfinite(log_probability):
        raise FloatingPointError("Selected token has a non-finite log probability")
    return selected, log_probability


@torch.no_grad()
def generate_action_sequences(
    model: nn.Module,
    batch: dict[str, Any],
    vocab: CADVLAVocabulary,
    *,
    max_tokens: int,
    strategy: str = "greedy",
    temperature: float = 1.0,
    top_k: int = 0,
    use_static_successors: bool = True,
    prevent_pointer_repeats: bool = True,
    enforce_structure_counts: bool = True,
    forced_action: str | None = None,
) -> list[GeneratedAction]:
    """Generate complete next-action sequences from context, starting at BOS."""
    if max_tokens < 2:
        raise ValueError("max_tokens must be at least 2")
    device = batch["current_points"].device
    batch_size = int(batch["current_points"].shape[0])
    sequences = [[SequenceToken(TokenKind.STATIC, BOS_TOKEN)] for _ in range(batch_size)]
    finished = [False] * batch_size
    errors: list[str | None] = [None] * batch_size
    log_probabilities = [0.0] * batch_size

    # Every distributed rank executes the same number of model forwards. This is
    # required by FSDP even when all samples on one rank finish before another.
    for _ in range(max_tokens - 1):
        local_active = not all(finished)
        if dist.is_available() and dist.is_initialized():
            active = torch.tensor(int(local_active), dtype=torch.int32, device=device)
            dist.all_reduce(active, op=dist.ReduceOp.MAX)
            if int(active.item()) == 0:
                break
        elif not local_active:
            break
        kinds, values, aux, routing_aux, action_mask = _encode_prefixes(sequences, vocab, device)
        step_batch = dict(batch)
        step_batch.update({
            "input_kind": kinds,
            "input_value": values,
            "input_aux": aux,
            "routing_aux": routing_aux,
            "action_mask": action_mask,
        })
        outputs = model(step_batch)
        for row, sequence in enumerate(sequences):
            if finished[row]:
                continue
            position = len(sequence) - 1
            expected_kind, expected_aux = next_token_domain(sequence)
            try:
                if expected_kind is TokenKind.STATIC:
                    valid = _static_mask(
                        sequence,
                        vocab,
                        device,
                        use_static_successors=use_static_successors,
                        enforce_structure_counts=enforce_structure_counts,
                        batch=batch,
                        row=row,
                    )
                    _apply_forced_action_mask(valid, sequence, vocab, forced_action)
                    value, log_probability = _select_index(
                        outputs["static_logits"][row, position],
                        valid,
                        strategy=strategy,
                        temperature=temperature,
                        top_k=top_k,
                    )
                    token = SequenceToken(TokenKind.STATIC, vocab.id_to_static[value])
                elif expected_kind is TokenKind.POINTER and expected_aux is not None:
                    if expected_aux not in vocab.pointer_role_to_id:
                        raise ValueError(f"Unknown pointer role: {expected_aux}")
                    valid = _pointer_mask(
                        batch,
                        row,
                        expected_aux,
                        vocab,
                        sequence,
                        prevent_repeats=prevent_pointer_repeats,
                    )
                    value, log_probability = _select_index(
                        outputs["pointer_logits"][row, position],
                        valid,
                        strategy=strategy,
                        temperature=temperature,
                        top_k=top_k,
                    )
                    token = SequenceToken(TokenKind.POINTER, value, expected_aux)
                elif expected_kind is TokenKind.GEOMETRY and expected_aux is not None:
                    if expected_aux not in vocab.geometry_group_to_id:
                        raise ValueError(f"Unknown geometry group: {expected_aux}")
                    size = vocab.geometry_specs[expected_aux].codebook_size
                    valid = torch.arange(outputs["geometry_logits"].shape[-1], device=device) < size
                    value, log_probability = _select_index(
                        outputs["geometry_logits"][row, position],
                        valid,
                        strategy=strategy,
                        temperature=temperature,
                        top_k=top_k,
                    )
                    token = SequenceToken(TokenKind.GEOMETRY, value, expected_aux)
                else:
                    raise ValueError("Unable to infer the next token domain")
            except (FloatingPointError, ValueError) as exc:
                errors[row] = str(exc)
                finished[row] = True
                continue
            sequence.append(token)
            log_probabilities[row] += log_probability
            if token.kind is TokenKind.STATIC and token.value == EOS_TOKEN:
                finished[row] = True

    results = []
    for row, sequence in enumerate(sequences):
        reached_eos = bool(sequence[-1].kind is TokenKind.STATIC and sequence[-1].value == EOS_TOKEN)
        error = errors[row]
        if not reached_eos and error is None:
            error = f"Generation reached max_tokens={max_tokens} before <EOS>"
        results.append(GeneratedAction(sequence, reached_eos, error, log_probabilities[row]))
    return results


def reference_sequences_from_batch(
    batch: dict[str, Any],
    vocab: CADVLAVocabulary,
) -> list[list[SequenceToken]]:
    """Reconstruct full BOS-to-EOS references from teacher-forcing tensors."""
    references: list[list[SequenceToken]] = []
    id_to_static = vocab.id_to_static
    id_to_role = vocab.id_to_pointer_role
    id_to_group = vocab.id_to_geometry_group
    for row in range(batch["action_mask"].shape[0]):
        sequence = [SequenceToken(TokenKind.STATIC, BOS_TOKEN)]
        length = int(batch["action_mask"][row].sum().item())
        for column in range(length):
            kind = TokenKind(int(batch["target_kind"][row, column].item()))
            value = int(batch["target_value"][row, column].item())
            aux = int(batch["target_aux"][row, column].item())
            if kind is TokenKind.STATIC:
                sequence.append(SequenceToken(kind, id_to_static[value]))
            elif kind is TokenKind.POINTER:
                sequence.append(SequenceToken(kind, value, id_to_role[aux]))
            elif kind is TokenKind.GEOMETRY:
                raw = None
                if "target_raw_valid" in batch and bool(batch["target_raw_valid"][row, column].item()):
                    raw = {
                        "value": float(batch["target_raw_value"][row, column].item()),
                        "scale": (
                            float(batch["target_raw_scale"][row, column].item())
                            if bool(batch["target_raw_scale_valid"][row, column].item())
                            else None
                        ),
                    }
                sequence.append(SequenceToken(kind, value, id_to_group[aux], raw=raw))
        references.append(sequence)
    return references


def _same_token(left: SequenceToken, right: SequenceToken) -> bool:
    return left.kind is right.kind and left.value == right.value and left.aux == right.aux


def _first_static_with_prefix(tokens: list[SequenceToken], prefix: str) -> str | None:
    for token in tokens:
        if token.kind is TokenKind.STATIC and str(token.value).startswith(prefix):
            return str(token.value)
    return None


def _pointer_pairs(tokens: list[SequenceToken]) -> list[tuple[str, int]]:
    return [
        (str(token.aux or "UNKNOWN_ROLE"), int(token.value))
        for token in tokens
        if token.kind is TokenKind.POINTER
    ]


def _count_entries(tokens: list[SequenceToken]) -> list[tuple[str, int]]:
    entries: list[tuple[str, int]] = []
    for token in tokens:
        if token.kind is not TokenKind.STATIC:
            continue
        parsed = count_from_token(token.value)
        if parsed is not None:
            entries.append(parsed)
    return entries


def _count_entry_error(
    predicted: list[tuple[str, int]],
    reference: list[tuple[str, int]],
) -> tuple[float, float, float]:
    predicted_by_name: dict[str, list[int]] = {}
    for name, value in predicted:
        predicted_by_name.setdefault(name, []).append(value)
    exact = 0.0
    absolute = 0.0
    total = 0.0
    offsets: dict[str, int] = {}
    for name, target in reference:
        offset = offsets.get(name, 0)
        values = predicted_by_name.get(name) or []
        value = values[offset] if offset < len(values) else 0
        offsets[name] = offset + 1
        exact += float(value == target)
        absolute += abs(value - target)
        total += 1.0
    return exact, absolute, total


def generation_metric_sums(
    generated: list[GeneratedAction],
    references: list[list[SequenceToken]],
    vocab: CADVLAVocabulary | None = None,
) -> dict[str, float]:
    if len(generated) != len(references):
        raise ValueError("Generated/reference batch size mismatch")
    sums = {
        "generation_samples": 0.0,
        "generation_finished": 0.0,
        "generation_valid": 0.0,
        "generation_exact": 0.0,
        "generation_token_correct": 0.0,
        "generation_token_total": 0.0,
        "generation_static_correct": 0.0,
        "generation_static_total": 0.0,
        "generation_pointer_correct": 0.0,
        "generation_pointer_total": 0.0,
        "generation_geometry_correct": 0.0,
        "generation_geometry_total": 0.0,
        "generation_geometry_decoded_abs_sum": 0.0,
        "generation_geometry_decoded_count": 0.0,
        "generation_length_abs_error": 0.0,
        "generation_prediction_length_sum": 0.0,
        "generation_reference_length_sum": 0.0,
        "generation_action_samples": 0.0,
        "generation_action_correct": 0.0,
        "generation_operation_samples": 0.0,
        "generation_operation_correct": 0.0,
        "generation_pointer_set_tp": 0.0,
        "generation_pointer_set_predicted": 0.0,
        "generation_pointer_set_reference": 0.0,
        "generation_pointer_duplicate_count": 0.0,
        "generation_pointer_duplicate_free": 0.0,
        "generation_count_correct": 0.0,
        "generation_count_abs_error": 0.0,
        "generation_count_total": 0.0,
        "generation_count_sequence_exact": 0.0,
        "generation_pointer_count_correct": 0.0,
        "generation_pointer_count_total": 0.0,
        "generation_curve_count_correct": 0.0,
        "generation_curve_count_total": 0.0,
    }
    quantizer = TypedScalarQuantizer(vocab.geometry_specs if vocab is not None else None)
    for result, reference in zip(generated, references, strict=True):
        prediction = result.tokens
        sums["generation_samples"] += 1.0
        sums["generation_finished"] += float(result.finished)
        try:
            validate_typed_sequence(prediction)
            sums["generation_valid"] += 1.0
        except ValueError:
            pass
        sums["generation_exact"] += float(
            len(prediction) == len(reference)
            and all(_same_token(left, right) for left, right in zip(prediction, reference, strict=True))
        )
        sums["generation_length_abs_error"] += abs(len(prediction) - len(reference))
        sums["generation_prediction_length_sum"] += len(prediction)
        sums["generation_reference_length_sum"] += len(reference)

        predicted_action = _first_static_with_prefix(prediction, "<ACTION:")
        reference_action = _first_static_with_prefix(reference, "<ACTION:")
        if reference_action is not None:
            sums["generation_action_samples"] += 1.0
            sums["generation_action_correct"] += float(predicted_action == reference_action)
            if vocab is not None and reference_action in vocab.static_to_id:
                token_id = vocab.static_to_id[reference_action]
                sums[f"generation_action_class_{token_id}_samples"] = (
                    sums.get(f"generation_action_class_{token_id}_samples", 0.0) + 1.0
                )
                sums[f"generation_action_class_{token_id}_correct"] = (
                    sums.get(f"generation_action_class_{token_id}_correct", 0.0)
                    + float(predicted_action == reference_action)
                )
            if vocab is not None and predicted_action in vocab.static_to_id:
                predicted_id = vocab.static_to_id[predicted_action]
                sums[f"generation_action_class_{predicted_id}_predicted"] = (
                    sums.get(f"generation_action_class_{predicted_id}_predicted", 0.0) + 1.0
                )
        predicted_operation = _first_static_with_prefix(prediction, "<ENUM:OPERATION=")
        reference_operation = _first_static_with_prefix(reference, "<ENUM:OPERATION=")
        if reference_operation is not None:
            sums["generation_operation_samples"] += 1.0
            sums["generation_operation_correct"] += float(predicted_operation == reference_operation)
            if vocab is not None and reference_operation in vocab.static_to_id:
                token_id = vocab.static_to_id[reference_operation]
                sums[f"generation_operation_class_{token_id}_samples"] = (
                    sums.get(f"generation_operation_class_{token_id}_samples", 0.0) + 1.0
                )
                sums[f"generation_operation_class_{token_id}_correct"] = (
                    sums.get(f"generation_operation_class_{token_id}_correct", 0.0)
                    + float(predicted_operation == reference_operation)
                )
            if vocab is not None and predicted_operation in vocab.static_to_id:
                predicted_id = vocab.static_to_id[predicted_operation]
                sums[f"generation_operation_class_{predicted_id}_predicted"] = (
                    sums.get(f"generation_operation_class_{predicted_id}_predicted", 0.0) + 1.0
                )

        predicted_pointers = _pointer_pairs(prediction)
        reference_pointers = _pointer_pairs(reference)
        predicted_pointer_set = set(predicted_pointers)
        reference_pointer_set = set(reference_pointers)
        sums["generation_pointer_set_tp"] += len(predicted_pointer_set & reference_pointer_set)
        sums["generation_pointer_set_predicted"] += len(predicted_pointer_set)
        sums["generation_pointer_set_reference"] += len(reference_pointer_set)
        duplicate_count = len(predicted_pointers) - len(predicted_pointer_set)
        sums["generation_pointer_duplicate_count"] += duplicate_count
        sums["generation_pointer_duplicate_free"] += float(duplicate_count == 0)

        predicted_counts = _count_entries(prediction)
        reference_counts = _count_entries(reference)
        count_correct, count_abs_error, count_total = _count_entry_error(
            predicted_counts,
            reference_counts,
        )
        sums["generation_count_correct"] += count_correct
        sums["generation_count_abs_error"] += count_abs_error
        sums["generation_count_total"] += count_total
        sums["generation_count_sequence_exact"] += float(predicted_counts == reference_counts)
        predicted_pointer_counts = [item for item in predicted_counts if item[0].startswith("POINTER.")]
        reference_pointer_counts = [item for item in reference_counts if item[0].startswith("POINTER.")]
        pointer_correct, _, pointer_total = _count_entry_error(
            predicted_pointer_counts,
            reference_pointer_counts,
        )
        sums["generation_pointer_count_total"] += pointer_total
        sums["generation_pointer_count_correct"] += pointer_correct
        predicted_curve_counts = [
            item for item in predicted_counts
            if item[0].endswith("CURVES") or item[0].endswith("CURVE_COUNT")
        ]
        reference_curve_counts = [
            item for item in reference_counts
            if item[0].endswith("CURVES") or item[0].endswith("CURVE_COUNT")
        ]
        curve_correct, _, curve_total = _count_entry_error(
            predicted_curve_counts,
            reference_curve_counts,
        )
        sums["generation_curve_count_total"] += curve_total
        sums["generation_curve_count_correct"] += curve_correct
        for position, target in enumerate(reference[1:], start=1):
            correct = position < len(prediction) and _same_token(prediction[position], target)
            sums["generation_token_correct"] += float(correct)
            sums["generation_token_total"] += 1.0
            prefix = {
                TokenKind.STATIC: "generation_static",
                TokenKind.POINTER: "generation_pointer",
                TokenKind.GEOMETRY: "generation_geometry",
            }[target.kind]
            sums[f"{prefix}_correct"] += float(correct)
            sums[f"{prefix}_total"] += 1.0
            if (
                vocab is not None
                and target.kind is TokenKind.GEOMETRY
                and isinstance(target.raw, dict)
                and target.raw.get("value") is not None
                and position < len(prediction)
                and prediction[position].kind is TokenKind.GEOMETRY
                and prediction[position].aux == target.aux
            ):
                group = str(target.aux)
                spec = vocab.geometry_specs[group]
                if spec.transform != "identity_code":
                    decoded = quantizer.decode(
                        int(prediction[position].value),
                        group,
                        scale=target.raw.get("scale"),
                    )
                    target_value = float(target.raw["value"])
                    error = abs(decoded - target_value)
                    if spec.transform == "angle":
                        error = abs(math.atan2(math.sin(decoded - target_value), math.cos(decoded - target_value)))
                    sums["generation_geometry_decoded_abs_sum"] += error
                    sums["generation_geometry_decoded_count"] += 1.0
            if vocab is not None and target.kind is TokenKind.GEOMETRY:
                group = str(target.aux or "GENERIC")
                group_id = vocab.geometry_group_to_id.get(group)
                if group_id is not None:
                    sums[f"generation_geometry_group_{group_id}_total"] = (
                        sums.get(f"generation_geometry_group_{group_id}_total", 0.0) + 1.0
                    )
                    sums[f"generation_geometry_group_{group_id}_correct"] = (
                        sums.get(f"generation_geometry_group_{group_id}_correct", 0.0)
                        + float(correct)
                    )
    return sums


def finalize_generation_metrics(
    sums: dict[str, float],
    prefix: str = "val",
    vocab: CADVLAVocabulary | None = None,
) -> dict[str, float]:
    samples = max(sums.get("generation_samples", 0.0), 1.0)
    tokens = max(sums.get("generation_token_total", 0.0), 1.0)
    static = max(sums.get("generation_static_total", 0.0), 1.0)
    pointer = max(sums.get("generation_pointer_total", 0.0), 1.0)
    geometry = max(sums.get("generation_geometry_total", 0.0), 1.0)
    pointer_set_predicted = max(sums.get("generation_pointer_set_predicted", 0.0), 1.0)
    pointer_set_reference = max(sums.get("generation_pointer_set_reference", 0.0), 1.0)
    pointer_precision = sums.get("generation_pointer_set_tp", 0.0) / pointer_set_predicted
    pointer_recall = sums.get("generation_pointer_set_tp", 0.0) / pointer_set_reference
    metrics = {
        f"{prefix}/generation_samples": sums.get("generation_samples", 0.0),
        f"{prefix}/generation_finished_rate": sums.get("generation_finished", 0.0) / samples,
        f"{prefix}/generation_valid_rate": sums.get("generation_valid", 0.0) / samples,
        f"{prefix}/generation_exact_match": sums.get("generation_exact", 0.0) / samples,
        f"{prefix}/generation_token_accuracy": sums.get("generation_token_correct", 0.0) / tokens,
        f"{prefix}/generation_static_accuracy": sums.get("generation_static_correct", 0.0) / static,
        f"{prefix}/generation_pointer_accuracy": sums.get("generation_pointer_correct", 0.0) / pointer,
        f"{prefix}/generation_geometry_accuracy": sums.get("generation_geometry_correct", 0.0) / geometry,
        f"{prefix}/generation_geometry_decoded_mae": sums.get("generation_geometry_decoded_abs_sum", 0.0)
        / max(sums.get("generation_geometry_decoded_count", 0.0), 1.0),
        f"{prefix}/generation_geometry_decoded_tokens": sums.get("generation_geometry_decoded_count", 0.0),
        f"{prefix}/generation_length_mae": sums.get("generation_length_abs_error", 0.0) / samples,
        f"{prefix}/generation_prediction_length_mean": sums.get("generation_prediction_length_sum", 0.0) / samples,
        f"{prefix}/generation_reference_length_mean": sums.get("generation_reference_length_sum", 0.0) / samples,
        f"{prefix}/generation_action_accuracy": sums.get("generation_action_correct", 0.0)
        / max(sums.get("generation_action_samples", 0.0), 1.0),
        f"{prefix}/generation_operation_accuracy": sums.get("generation_operation_correct", 0.0)
        / max(sums.get("generation_operation_samples", 0.0), 1.0),
        f"{prefix}/generation_pointer_set_precision": pointer_precision,
        f"{prefix}/generation_pointer_set_recall": pointer_recall,
        f"{prefix}/generation_pointer_set_f1": (
            2.0 * pointer_precision * pointer_recall / max(pointer_precision + pointer_recall, 1.0e-12)
        ),
        f"{prefix}/generation_pointer_duplicate_mean": sums.get("generation_pointer_duplicate_count", 0.0) / samples,
        f"{prefix}/generation_pointer_duplicate_free_rate": sums.get("generation_pointer_duplicate_free", 0.0) / samples,
        f"{prefix}/generation_structure_count_accuracy": sums.get("generation_count_correct", 0.0)
        / max(sums.get("generation_count_total", 0.0), 1.0),
        f"{prefix}/generation_structure_count_mae": sums.get("generation_count_abs_error", 0.0)
        / max(sums.get("generation_count_total", 0.0), 1.0),
        f"{prefix}/generation_structure_count_sequence_exact": sums.get("generation_count_sequence_exact", 0.0)
        / samples,
        f"{prefix}/generation_pointer_count_accuracy": sums.get("generation_pointer_count_correct", 0.0)
        / max(sums.get("generation_pointer_count_total", 0.0), 1.0),
        f"{prefix}/generation_curve_count_accuracy": sums.get("generation_curve_count_correct", 0.0)
        / max(sums.get("generation_curve_count_total", 0.0), 1.0),
    }
    group_ids = {
        int(key.split("_")[-2])
        for key in sums
        if key.startswith("generation_geometry_group_") and key.endswith("_total")
    }
    for group_id in sorted(group_ids):
        total = max(sums.get(f"generation_geometry_group_{group_id}_total", 0.0), 1.0)
        group_name = (
            vocab.id_to_geometry_group[group_id]
            if vocab is not None and group_id < len(vocab.id_to_geometry_group)
            else str(group_id)
        )
        metrics[f"{prefix}/generation_geometry_group/{group_name}/accuracy"] = (
            sums.get(f"generation_geometry_group_{group_id}_correct", 0.0) / total
        )
        metrics[f"{prefix}/generation_geometry_group/{group_name}/tokens"] = sums.get(
            f"generation_geometry_group_{group_id}_total", 0.0
        )
    if vocab is not None:
        action_samples = max(sums.get("generation_action_samples", 0.0), 1.0)
        action_recalls = []
        for token, token_id in sorted(vocab.static_to_id.items(), key=lambda item: item[1]):
            if not token.startswith("<ACTION:"):
                continue
            count = sums.get(f"generation_action_class_{token_id}_samples", 0.0)
            if count <= 0.0 and sums.get(f"generation_action_class_{token_id}_predicted", 0.0) <= 0.0:
                continue
            recall = sums.get(f"generation_action_class_{token_id}_correct", 0.0) / max(count, 1.0)
            metrics[f"{prefix}/generation_action/{token}/samples"] = count
            metrics[f"{prefix}/generation_action/{token}/recall"] = recall
            metrics[f"{prefix}/generation_action/{token}/predicted_share"] = sums.get(
                f"generation_action_class_{token_id}_predicted", 0.0
            ) / action_samples
            if count > 0.0:
                action_recalls.append(recall)
        metrics[f"{prefix}/generation_action_macro_recall"] = sum(action_recalls) / max(
            len(action_recalls), 1
        )

        operation_samples = max(sums.get("generation_operation_samples", 0.0), 1.0)
        operation_recalls = []
        for token, token_id in sorted(vocab.static_to_id.items(), key=lambda item: item[1]):
            if not token.startswith("<ENUM:OPERATION="):
                continue
            count = sums.get(f"generation_operation_class_{token_id}_samples", 0.0)
            if count <= 0.0 and sums.get(f"generation_operation_class_{token_id}_predicted", 0.0) <= 0.0:
                continue
            recall = sums.get(f"generation_operation_class_{token_id}_correct", 0.0) / max(count, 1.0)
            metrics[f"{prefix}/generation_operation/{token}/samples"] = count
            metrics[f"{prefix}/generation_operation/{token}/recall"] = recall
            metrics[f"{prefix}/generation_operation/{token}/predicted_share"] = sums.get(
                f"generation_operation_class_{token_id}_predicted", 0.0
            ) / operation_samples
            if count > 0.0:
                operation_recalls.append(recall)
        metrics[f"{prefix}/generation_operation_macro_recall"] = sum(operation_recalls) / max(
            len(operation_recalls), 1
        )
    return metrics
