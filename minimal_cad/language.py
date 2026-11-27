"""Deterministic language contracts for controlled and free-form CAD text.

The free-form variant is still generated from the structured target record. It
is therefore an instruction-conditioning capacity test, not a claim that the
model understands arbitrary human language.
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping


LANGUAGE_SCHEMA = "cad_autonomous.language_condition.v1"
MAX_TOKENS = 20
TEXT_BY_FAMILY = {
    "circle": "create one circular profile on the selected support face and extrude it",
    "two_profiles": "create two closed profiles on the selected support face and extrude the feature",
    "one_hole": "create one outer profile with one inner hole on the selected support face",
    "two_holes": "create one outer profile with two inner holes on the selected support face",
    "mixed_12": "create one circular profile and one rectangular profile on the selected support face",
    "mixed_12_hole": "create one profile with an inner hole and one additional profile on the selected support face",
}
TOKEN_RE = re.compile(r"[a-z0-9]+")
SPECIAL_TOKENS = ("<pad>", "<unk>")
VOCAB = SPECIAL_TOKENS + tuple(sorted({
    token for text in TEXT_BY_FAMILY.values() for token in TOKEN_RE.findall(text)
}))
TOKEN_TO_ID = {token: index for index, token in enumerate(VOCAB)}


def text_for_family(family: str | None) -> str:
    return TEXT_BY_FAMILY.get(str(family),
                              "create the requested sketch feature on the selected support face")


def encode_text(text: str, max_tokens: int = MAX_TOKENS) -> tuple[list[int], list[bool]]:
    if max_tokens < 2:
        raise ValueError("language max_tokens must be at least 2")
    tokens = TOKEN_RE.findall(text.lower())[: max_tokens - 1]
    ids = [TOKEN_TO_ID.get(token, TOKEN_TO_ID["<unk>"]) for token in tokens]
    ids.append(TOKEN_TO_ID["<unk>"])  # final marker keeps every row nonempty
    ids = ids[:max_tokens]
    mask = [True] * len(ids)
    ids.extend([TOKEN_TO_ID["<pad>"]] * (max_tokens - len(ids)))
    mask.extend([False] * (max_tokens - len(mask)))
    return ids, mask


def contract(max_tokens: int = MAX_TOKENS) -> dict:
    return {
        "schema": LANGUAGE_SCHEMA,
        "vocab": list(VOCAB),
        "max_tokens": int(max_tokens),
        "tokenizer": "lowercase_ascii_word_regex_with_unk_marker",
        "source": "controlled_sketch_family_instruction",
    }


FIXED_SCALE_MAX_TOKENS = 24
_FIXED_SCALE_TEXT = {
    "circle": "create one circular profile on the selected support face and extrude it",
    "closed": "create one closed profile on the selected support face and extrude it",
    "curved": "create one curved profile on the selected support face and extrude it",
    "line_arc": "create one closed line and arc profile on the selected support face and extrude it",
    "two_profiles": "create two closed profiles on the selected support face and extrude the feature",
    "one_hole": "create one outer profile with one inner hole on the selected support face",
    "two_holes": "create one outer profile with two inner holes on the selected support face",
    "generic": "create the requested sketch feature on the selected support face",
}


def _row_curve_types(targets: Mapping) -> set[int]:
    curve_type = targets.get("curve_type")
    curve_count = targets.get("curve_count")
    if curve_type is None or curve_count is None:
        return set()
    types = set()
    for pidx in range(curve_type.shape[0]):
        for lidx in range(curve_type.shape[1]):
            count = int(curve_count[pidx, lidx])
            types.update(int(value) for value in curve_type[pidx, lidx, :count].tolist())
    return types


def fixed_text_for_row(row: Mapping) -> str:
    """Map a row to a fixed family-style instruction without scalar labels."""
    metadata = row.get("metadata", {})
    targets = row.get("targets", {})
    known_family = metadata.get("sketch_family")
    if known_family in TEXT_BY_FAMILY:
        return TEXT_BY_FAMILY[known_family]
    profile_count = _target_int(targets, "profile_count", 0)
    loop_count = targets.get("loop_count")
    outer_loops = int(loop_count[0]) if loop_count is not None and len(loop_count) else 0
    curve_types = _row_curve_types(targets)
    if profile_count >= 2:
        family = "two_profiles"
    elif outer_loops >= 3:
        family = "two_holes"
    elif outer_loops == 2:
        family = "one_hole"
    elif curve_types == {2}:
        family = "circle"
    elif curve_types == {1}:
        family = "closed"
    elif curve_types and 3 in curve_types:
        family = "line_arc" if 1 in curve_types else "curved"
    else:
        family = "generic"
    return _FIXED_SCALE_TEXT[family]


def fixed_scale_contract(texts: Iterable[str], max_tokens: int = FIXED_SCALE_MAX_TOKENS) -> dict:
    vocab = set(SPECIAL_TOKENS)
    for text in texts:
        vocab.update(TOKEN_RE.findall(text.lower()))
    ordered = SPECIAL_TOKENS + tuple(sorted(vocab - set(SPECIAL_TOKENS)))
    return {
        "schema": "cad_autonomous.language_condition.fixed_scale.v1",
        "vocab": list(ordered),
        "max_tokens": int(max_tokens),
        "tokenizer": "lowercase_ascii_word_regex_with_unk_marker",
        "source": "fixed_topology_family_instruction",
        "semantic_fields": ["profile_topology", "support_face_intent"],
        "target_conditioned": True,
    }


def encode_fixed_scale_text(text: str, vocab: Iterable[str], max_tokens: int = FIXED_SCALE_MAX_TOKENS) -> tuple[list[int], list[bool]]:
    if max_tokens < 2:
        raise ValueError("fixed scale language max_tokens must be at least 2")
    token_to_id = {token: index for index, token in enumerate(vocab)}
    tokens = TOKEN_RE.findall(text.lower())[: max_tokens - 1]
    ids = [token_to_id.get(token, token_to_id["<unk>"]) for token in tokens]
    ids.append(token_to_id["<unk>"])
    ids = ids[:max_tokens]
    mask = [True] * len(ids)
    ids.extend([token_to_id["<pad>"]] * (max_tokens - len(ids)))
    mask.extend([False] * (max_tokens - len(mask)))
    return ids, mask


# The free contract intentionally uses a larger context and varied wording.
# Numeric values are represented as separate word tokens so a tokenizer does
# not silently discard the requested extrusion distance.
FREE_MAX_TOKENS = 48
FREE_TOKEN_RE = re.compile(r"[a-z]+(?:-[a-z]+)?|[0-9]+(?:\.[0-9]+)?")

_OPERATION_WORDS = {
    1: ("create a new body", "start a new body"),
    2: ("join it to the body", "add material to the body", "merge it into the body"),
    3: ("cut the body", "remove material from the body", "subtract it from the body"),
    4: ("keep the intersection", "intersect it with the body", "keep only the common volume"),
}
_DIRECTION_WORDS = {
    1: ("along the positive face normal", "outward from the support face", "in the forward normal direction"),
    2: ("opposite the face normal", "backward from the support face", "in the reverse normal direction"),
    3: ("symmetrically about the support face", "on both sides of the support face"),
}


def _target_int(targets: Mapping, key: str, default: int = 0) -> int:
    value = targets.get(key, default)
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def _target_float(targets: Mapping, key: str, default: float = 0.0) -> float:
    value = targets.get(key, default)
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _geometry_phrase(targets: Mapping, family: str | None, variant: int) -> str:
    """Describe topology without exposing raw FSQ bins."""
    profiles = _target_int(targets, "profile_count", 1)
    loop_count = targets.get("loop_count")
    curve_count = targets.get("curve_count")
    loops = [int(v) for v in (loop_count.flatten().tolist() if hasattr(loop_count, "flatten") else loop_count or [])]
    curves = [int(v) for v in (curve_count.flatten().tolist() if hasattr(curve_count, "flatten") else curve_count or [])]
    outer = loops[0] if loops else 1
    inner = max(0, outer - 1)
    arc_like = sum(curves[1:]) if curves else 0
    if profiles >= 2:
        choices = (
            f"two separate closed profiles with {outer} loop(s) each",
            "two independent closed sketch regions",
            "a pair of closed profiles on one sketch plane",
        )
        return choices[variant % len(choices)]
    if inner > 0:
        choices = (
            f"one outer boundary and {inner} inner opening(s)",
            f"a closed outer loop with {inner} hole(s)",
            f"one profile containing {inner} enclosed hole(s)",
        )
        return choices[variant % len(choices)]
    if arc_like > 0 or family in {"mixed_12", "mixed_12_hole"}:
        choices = (
            "one closed outline made from straight and curved segments",
            "a mixed line-and-arc profile with one outer loop",
            "one closed contour combining linear and rounded sections",
        )
        return choices[variant % len(choices)]
    choices = (
        "one closed circular profile",
        "a single round outer loop",
        "one closed profile with a circular boundary",
    )
    return choices[variant % len(choices)]


def free_text_for_row(row: Mapping, variant: int = 0) -> str:
    """Render a varied natural-language CAD instruction from one cache row.

    This uses target fields only to construct the *instruction* supplied to the
    model. It does not alter observations or labels. The exact distance is
    included deliberately because a real CAD command commonly specifies it;
    results must therefore be interpreted as a language-conditioned upper-bound
    experiment rather than a pure vision-only generalization test.
    """
    metadata = row.get("metadata", {})
    targets = row.get("targets", {})
    family = metadata.get("sketch_family")
    operation = _target_int(targets, "operation")
    direction = _target_int(targets, "direction")
    distance = _target_float(targets, "distance_mm")
    geometry = _geometry_phrase(targets, family, variant)
    op = _OPERATION_WORDS.get(operation, ("perform the requested feature",))[variant % len(_OPERATION_WORDS.get(operation, ("perform the requested feature",)))]
    direction_phrase = _DIRECTION_WORDS.get(direction, ("in the requested direction",))[variant % len(_DIRECTION_WORDS.get(direction, ("in the requested direction",)))]
    distance_text = f"{abs(distance):.2f} mm"
    templates = (
        "On the selected support face, sketch {geometry}. Then perform a one-sided {distance} extrusion to {op} {direction}.",
        "Use the chosen planar face as the sketch support: make {geometry}; {op} with a one-sided {distance} extrusion {direction}.",
        "The requested edit is {geometry} on the current support surface. Apply a one-sided {distance} feature to {op} {direction}.",
        "Please build {geometry} from the selected face and extrude it {distance} {direction}; {op}.",
        "Starting at the support face, create {geometry}. The feature extends {distance} and travels {direction} to {op}.",
        "For this CAD step, place {geometry} on the chosen face, then use a one-sided {distance} extrusion to {op} {direction}.",
    )
    text = templates[variant % len(templates)].format(
        geometry=geometry, op=op, distance=distance_text, direction=direction_phrase)
    return " ".join(text.split())


def free_tokenize(text: str) -> list[str]:
    return FREE_TOKEN_RE.findall(text.lower())


def free_contract(texts: Iterable[str], max_tokens: int = FREE_MAX_TOKENS) -> dict:
    vocab = {"<pad>", "<unk>", "<eos>"}
    for text in texts:
        vocab.update(free_tokenize(text))
    ordered = ("<pad>", "<unk>", "<eos>") + tuple(sorted(vocab - {"<pad>", "<unk>", "<eos>"}))
    return {
        "schema": "cad_autonomous.language_condition.free.v1",
        "vocab": list(ordered),
        "max_tokens": int(max_tokens),
        "tokenizer": "lowercase_ascii_words_hyphenated_numbers_with_eos",
        "source": "structured_target_to_varied_natural_language_instruction",
        "semantic_fields": ["profile_topology", "operation", "distance_mm", "direction"],
        "target_conditioned": True,
    }


def encode_free_text(text: str, vocab: Iterable[str], max_tokens: int = FREE_MAX_TOKENS) -> tuple[list[int], list[bool]]:
    if max_tokens < 2:
        raise ValueError("free language max_tokens must be at least 2")
    token_to_id = {token: index for index, token in enumerate(vocab)}
    tokens = free_tokenize(text)[: max_tokens - 1]
    ids = [token_to_id.get(token, token_to_id["<unk>"]) for token in tokens]
    ids.append(token_to_id["<eos>"])
    ids = ids[:max_tokens]
    mask = [True] * len(ids)
    ids.extend([token_to_id["<pad>"]] * (max_tokens - len(ids)))
    mask.extend([False] * (max_tokens - len(mask)))
    return ids, mask
