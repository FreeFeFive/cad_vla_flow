"""Dataset contract for point-only Fusion 360 CAD-VLA training.

The policy sees only the current and goal surface point clouds plus language
and history.  The next state is loaded only to derive supervision for the
goal-side action region; it is never returned as a model input.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from cad_foundation.vla.dataset import LazyJSONLRows
from cad_foundation.vla.io import iter_jsonl
from cad_foundation.vla.point_delta import (
    build_goal_action_mask,
    load_change_supervision,
    load_surface_points,
    point_cloud_scale,
)


VOCAB_SCHEMA = "cad_vla.fusion_point_delta_vocab.v1"
DATASET_SCHEMA = "cad_vla.fusion_point_delta_batch.v1"
FUSION_TO_STEP_LENGTH = 10.0

DEFAULT_OPERATIONS = (
    "<UNKNOWN_OPERATION>",
    "NewBodyFeatureOperation",
    "JoinFeatureOperation",
    "CutFeatureOperation",
    "IntersectFeatureOperation",
)

DEFAULT_EXTENT_TYPES = (
    "<UNKNOWN_EXTENT>",
    "DistanceExtentType",
    "ThroughAllExtentType",
    "ToEntityExtentType",
    "TwoSidesExtentType",
    "SymmetricExtentType",
)


def _ordered_values(values: Iterable[str], defaults: tuple[str, ...]) -> list[str]:
    unique = {str(value) for value in values if str(value)}
    output = [value for value in defaults if value in unique or value.startswith("<UNKNOWN")]
    output.extend(sorted(unique.difference(output)))
    return output


@dataclass(frozen=True)
class FusionPointDeltaVocabulary:
    operations: list[str]
    extent_types: list[str]
    operation_counts: list[int] = field(default_factory=list)
    extent_counts: list[int] = field(default_factory=list)
    schema: str = VOCAB_SCHEMA

    @property
    def operation_to_id(self) -> dict[str, int]:
        return {value: index for index, value in enumerate(self.operations)}

    @property
    def extent_to_id(self) -> dict[str, int]:
        return {value: index for index, value in enumerate(self.extent_types)}

    def operation_id(self, value: Any) -> int:
        mapping = self.operation_to_id
        return mapping.get(str(value), mapping["<UNKNOWN_OPERATION>"])

    def extent_id(self, value: Any) -> int:
        mapping = self.extent_to_id
        return mapping.get(str(value), mapping["<UNKNOWN_EXTENT>"])

    @staticmethod
    def _balanced_weights(
        counts: list[int],
        *,
        power: float,
        maximum: float,
    ) -> list[float]:
        if not counts or not any(counts):
            return [1.0 for _ in counts]
        positive = [count for count in counts if count > 0]
        reference = float(sum(positive)) / max(len(positive), 1)
        weights = [
            min((reference / max(float(count), 1.0)) ** float(power), float(maximum))
            if count > 0
            else 0.0
            for count in counts
        ]
        mean = sum(weights) / max(sum(weight > 0.0 for weight in weights), 1)
        return [weight / max(mean, 1.0e-8) for weight in weights]

    def operation_weights(self, *, power: float = 0.5, maximum: float = 5.0) -> list[float]:
        counts = self.operation_counts or [0 for _ in self.operations]
        return self._balanced_weights(counts, power=power, maximum=maximum)

    def extent_weights(self, *, power: float = 0.5, maximum: float = 5.0) -> list[float]:
        counts = self.extent_counts or [0 for _ in self.extent_types]
        return self._balanced_weights(counts, power=power, maximum=maximum)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "FusionPointDeltaVocabulary":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != VOCAB_SCHEMA:
            raise ValueError(f"Unsupported point-delta vocabulary schema: {payload.get('schema')}")
        return cls(
            operations=[str(value) for value in payload["operations"]],
            extent_types=[str(value) for value in payload["extent_types"]],
            operation_counts=[int(value) for value in payload.get("operation_counts") or []],
            extent_counts=[int(value) for value in payload.get("extent_counts") or []],
        )

    @classmethod
    def build(cls, manifest: Path) -> "FusionPointDeltaVocabulary":
        operations: list[str] = []
        extent_types: list[str] = []
        for row in iter_jsonl(manifest):
            action = row.get("macro_action") or {}
            operations.append(str(action.get("operation") or "<UNKNOWN_OPERATION>"))
            extent_types.append(str(action.get("extent_type") or "<UNKNOWN_EXTENT>"))
        operation_values = _ordered_values(operations, DEFAULT_OPERATIONS)
        extent_values = _ordered_values(extent_types, DEFAULT_EXTENT_TYPES)
        operation_counter = Counter(operations)
        extent_counter = Counter(extent_types)
        return cls(
            operations=operation_values,
            extent_types=extent_values,
            operation_counts=[int(operation_counter.get(value, 0)) for value in operation_values],
            extent_counts=[int(extent_counter.get(value, 0)) for value in extent_values],
        )


def _manifest_offsets(path: Path, max_rows: int | None) -> list[int]:
    offsets: list[int] = []
    with path.open("rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if line.strip():
                offsets.append(offset)
            if max_rows is not None and len(offsets) >= max_rows:
                break
    return offsets


def _stable_seed(value: str, seed: int, epoch: int) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "little") + int(seed) + int(epoch) * 1_000_003) % (2**32 - 1)


def _finite(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _vector(mapping: dict[str, Any], prefix: str) -> np.ndarray | None:
    values = [_finite(mapping.get(f"{prefix}_{axis}")) for axis in ("x", "y", "z")]
    if any(value is None for value in values):
        return None
    return np.asarray(values, dtype=np.float32)


def _sample_indices(
    count: int,
    size: int,
    *,
    rng: np.random.Generator,
    positive: np.ndarray | None = None,
    positive_fraction: float = 0.25,
) -> np.ndarray:
    if count <= 0:
        return np.zeros(size, dtype=np.int64)
    all_indices = np.arange(count, dtype=np.int64)
    if positive is None or not bool(np.asarray(positive).any()):
        return rng.choice(all_indices, size=size, replace=count < size)
    positive_indices = all_indices[np.asarray(positive).astype(bool)]
    negative_indices = all_indices[~np.asarray(positive).astype(bool)]
    positive_count = min(
        positive_indices.shape[0],
        max(1, int(round(size * max(0.0, min(float(positive_fraction), 1.0))))),
    )
    if negative_indices.shape[0] == 0:
        return rng.choice(positive_indices, size=size, replace=positive_indices.shape[0] < size)
    selected_positive = rng.choice(
        positive_indices,
        size=positive_count,
        replace=positive_indices.shape[0] < positive_count,
    )
    negative_count = size - positive_count
    selected_negative = rng.choice(
        negative_indices,
        size=negative_count,
        replace=negative_indices.shape[0] < negative_count,
    )
    selected = np.concatenate([selected_positive, selected_negative])
    rng.shuffle(selected)
    return selected.astype(np.int64, copy=False)


def _prompt_for_row(
    row: dict[str, Any],
    history: list[str],
    template: str,
    *,
    instruction: str | None = None,
) -> str:
    selected_instruction = str(
        instruction
        if instruction is not None
        else row.get("instruction") or "Reconstruct the target CAD model."
    )
    history_text = ", ".join(history) if history else "none"
    return template.format(
        instruction=selected_instruction,
        history=history_text,
        step_index=int(row.get("step_index") or 0),
    )


def _instruction_for_row(
    row: dict[str, Any],
    *,
    training: bool,
    mode: str,
    seed: int,
    epoch: int,
) -> str:
    canonical = str(row.get("instruction") or "Reconstruct the target CAD model.")
    raw_variants = row.get("instruction_variants") or []
    variants = [
        str(value).strip()
        for value in raw_variants
        if isinstance(value, str) and str(value).strip()
    ]
    if canonical and canonical not in variants:
        variants.insert(0, canonical)
    if not variants:
        variants = [canonical]

    normalized_mode = str(mode).strip().lower()
    if normalized_mode in {"first", "canonical", "none"}:
        return canonical
    if normalized_mode == "random_train" and not training:
        return canonical
    if normalized_mode not in {"random", "random_train"}:
        raise ValueError(
            "instruction_variant_mode must be one of "
            "canonical|random|random_train"
        )
    design_key = str(row.get("design_id") or row.get("sample_id") or "")
    index = _stable_seed(design_key, seed, epoch) % len(variants)
    return variants[index]


class FusionPointDeltaDataset(Dataset):
    """Current/goal point-cloud policy data with next-state-only supervision."""

    def __init__(
        self,
        manifest: Path,
        vocab: FusionPointDeltaVocabulary,
        *,
        tokenizer: Any | None,
        num_points: int = 4096,
        max_text_tokens: int = 160,
        seed: int = 20260726,
        training: bool = False,
        positive_sample_fraction: float = 0.25,
        goal_normal_threshold: float = 0.70,
        prompt_template: str = (
            "Design instruction: {instruction}\n"
            "Previous operations: {history}\n"
            "Predict the next sketch-extrude operation."
        ),
        instruction_variant_mode: str = "random_train",
        max_rows: int | None = None,
    ) -> None:
        self.manifest = manifest.resolve()
        self.vocab = vocab
        self.tokenizer = tokenizer
        self.num_points = int(num_points)
        self.max_text_tokens = int(max_text_tokens)
        self.seed = int(seed)
        self.training = bool(training)
        self.positive_sample_fraction = float(positive_sample_fraction)
        self.goal_normal_threshold = float(goal_normal_threshold)
        self.prompt_template = str(prompt_template)
        self.instruction_variant_mode = str(instruction_variant_mode)
        self.epoch = 0
        offsets = _manifest_offsets(self.manifest, max_rows)
        self.rows = LazyJSONLRows(self.manifest, offsets)
        self.history_by_sample = self._build_histories()

    def _build_histories(self) -> dict[str, list[str]]:
        trajectories: dict[str, list[tuple[int, str, str]]] = {}
        for row in self.rows:
            action = row.get("macro_action") or {}
            design_id = str(row.get("design_id") or "")
            sample_id = str(row.get("sample_id") or "")
            operation = str(action.get("operation") or "<UNKNOWN_OPERATION>")
            trajectories.setdefault(design_id, []).append(
                (int(row.get("step_index") or 0), sample_id, operation)
            )
        output: dict[str, list[str]] = {}
        for values in trajectories.values():
            history: list[str] = []
            for _, sample_id, operation in sorted(values):
                output[sample_id] = list(history)
                history.append(operation)
        return output

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def _tokenize(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        if self.tokenizer is None:
            values = [
                1 + int.from_bytes(
                    hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(),
                    "little",
                ) % 8191
                for token in prompt.split()
            ][: self.max_text_tokens]
            if not values:
                values = [1]
        else:
            encoded = self.tokenizer(
                prompt,
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_text_tokens,
                return_attention_mask=True,
            )
            values = list(encoded["input_ids"])
        ids = torch.zeros(self.max_text_tokens, dtype=torch.long)
        mask = torch.zeros(self.max_text_tokens, dtype=torch.bool)
        length = min(len(values), self.max_text_tokens)
        ids[:length] = torch.as_tensor(values[:length], dtype=torch.long)
        mask[:length] = True
        return ids, mask

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        sample_id = str(row.get("sample_id") or index)
        current = load_surface_points(Path(row["current"]["surface_point_path"]))
        goal = load_surface_points(Path(row["goal"]["surface_point_path"]))
        change = load_change_supervision(Path(row["change_supervision_path"]))

        goal_min = goal["points"].min(axis=0)
        goal_max = goal["points"].max(axis=0)
        center = 0.5 * (goal_min + goal_max)
        scale = point_cloud_scale(goal["points"])
        if not math.isfinite(scale) or scale <= 1.0e-8:
            raise ValueError(f"{sample_id}: invalid goal point scale {scale}")

        current_removed = np.asarray(change["current_removed_mask"]).astype(np.uint8)
        next_added = np.asarray(change["next_added_mask"]).astype(np.uint8)
        tolerance = float(np.asarray(change.get("distance_tolerance", scale * 2.5e-4)).item())
        normal_threshold = float(
            np.asarray(change.get("normal_threshold", self.goal_normal_threshold)).item()
        )
        if "goal_added_mask" in change:
            goal_added = np.asarray(change["goal_added_mask"]).astype(np.uint8)
            if goal_added.shape[0] != goal["points"].shape[0]:
                raise ValueError(
                    f"{sample_id}: cached goal mask has {goal_added.shape[0]} points, "
                    f"expected {goal['points'].shape[0]}"
                )
            goal_label_confidence = float(
                np.asarray(change.get("goal_added_confidence", 0.0)).item()
            )
        else:
            next_state = load_surface_points(Path(row["next"]["surface_point_path"]))
            goal_added, goal_label_confidence = build_goal_action_mask(
                goal,
                next_state,
                next_added,
                tolerance=tolerance,
                normal_threshold=max(normal_threshold, self.goal_normal_threshold),
            )

        rng = np.random.default_rng(
            _stable_seed(
                sample_id,
                self.seed,
                self.epoch if self.training else 0,
            )
        )
        current_indices = _sample_indices(
            current["points"].shape[0],
            self.num_points,
            rng=rng,
            positive=current_removed if self.training else None,
            positive_fraction=self.positive_sample_fraction,
        )
        goal_indices = _sample_indices(
            goal["points"].shape[0],
            self.num_points,
            rng=rng,
            positive=goal_added if self.training else None,
            positive_fraction=self.positive_sample_fraction,
        )

        current_points_raw = current["points"][current_indices]
        goal_points_raw = goal["points"][goal_indices]
        current_points = (current_points_raw - center[None, :]) / scale
        goal_points = (goal_points_raw - center[None, :]) / scale

        target = row.get("target_action") or {}
        geometry = target.get("geometry") or {}
        theta = target.get("theta") or {}
        axis = _vector(geometry, "sketch_normal")
        axis_valid = axis is not None and float(np.linalg.norm(axis)) > 1.0e-8
        if axis_valid:
            axis = axis / np.linalg.norm(axis)
        else:
            axis = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
        origin = _vector(geometry, "sketch_origin")
        origin_valid = origin is not None
        if origin_valid:
            origin_step = origin * FUSION_TO_STEP_LENGTH
            origin_normalized = (origin_step - center) / scale
        else:
            origin_step = center.copy()
            origin_normalized = np.zeros(3, dtype=np.float32)

        distance_fusion = _finite(theta.get("distance_one"))
        distance_step = (
            abs(distance_fusion) * FUSION_TO_STEP_LENGTH
            if distance_fusion is not None
            else 0.0
        )
        distance_valid = distance_fusion is not None and distance_step > 1.0e-8
        distance_normalized = distance_step / scale if distance_valid else 0.0
        taper = _finite(theta.get("taper_angle_one"))
        taper_valid = taper is not None
        action = row.get("macro_action") or {}

        instruction = _instruction_for_row(
            row,
            training=self.training,
            mode=self.instruction_variant_mode,
            seed=self.seed,
            epoch=self.epoch,
        )
        prompt = _prompt_for_row(
            row,
            self.history_by_sample.get(sample_id, []),
            self.prompt_template,
            instruction=instruction,
        )
        text_ids, text_mask = self._tokenize(prompt)
        return {
            "schema": DATASET_SCHEMA,
            "sample_id": sample_id,
            "design_id": str(row.get("design_id") or ""),
            "step_index": int(row.get("step_index") or 0),
            "instruction": instruction,
            "prompt": prompt,
            "current_points": torch.from_numpy(current_points.astype(np.float32)),
            "current_normals": torch.from_numpy(current["normals"][current_indices].astype(np.float32)),
            "current_surface_type_ids": torch.from_numpy(
                current["surface_type_ids"][current_indices].astype(np.int64)
            ),
            "current_change_target": torch.from_numpy(
                current_removed[current_indices].astype(np.float32)
            ),
            "goal_points": torch.from_numpy(goal_points.astype(np.float32)),
            "goal_normals": torch.from_numpy(goal["normals"][goal_indices].astype(np.float32)),
            "goal_surface_type_ids": torch.from_numpy(
                goal["surface_type_ids"][goal_indices].astype(np.int64)
            ),
            "goal_change_target": torch.from_numpy(goal_added[goal_indices].astype(np.float32)),
            "goal_change_confidence": torch.tensor(goal_label_confidence, dtype=torch.float32),
            "point_mask": torch.ones(self.num_points, dtype=torch.bool),
            "text_ids": text_ids,
            "text_mask": text_mask,
            "operation_target": torch.tensor(
                self.vocab.operation_id(action.get("operation")),
                dtype=torch.long,
            ),
            "extent_target": torch.tensor(
                self.vocab.extent_id(action.get("extent_type")),
                dtype=torch.long,
            ),
            "axis_target": torch.from_numpy(axis.astype(np.float32)),
            "axis_valid": torch.tensor(axis_valid, dtype=torch.bool),
            "origin_target": torch.from_numpy(origin_normalized.astype(np.float32)),
            "origin_valid": torch.tensor(origin_valid, dtype=torch.bool),
            "distance_target": torch.tensor(distance_normalized, dtype=torch.float32),
            "distance_valid": torch.tensor(distance_valid, dtype=torch.bool),
            "taper_target": torch.tensor(float(taper or 0.0), dtype=torch.float32),
            "taper_valid": torch.tensor(taper_valid, dtype=torch.bool),
            "normalization_center": torch.from_numpy(center.astype(np.float32)),
            "normalization_scale": torch.tensor(scale, dtype=torch.float32),
            "target_distance_step": torch.tensor(distance_step, dtype=torch.float32),
            "target_origin_step": torch.from_numpy(origin_step.astype(np.float32)),
            "current_surface_path": str(row["current"]["surface_point_path"]),
            "goal_surface_path": str(row["goal"]["surface_point_path"]),
            "current_step_path": str(row["current"]["step_path"]),
            "goal_step_path": str(row["goal"]["step_path"]),
            "change_supervision_path": str(row["change_supervision_path"]),
        }


def fusion_point_delta_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        raise ValueError("Cannot collate an empty point-delta batch")
    tensor_keys = [
        key
        for key, value in items[0].items()
        if isinstance(value, torch.Tensor)
    ]
    output: dict[str, Any] = {
        key: torch.stack([item[key] for item in items], dim=0)
        for key in tensor_keys
    }
    for key in items[0]:
        if key not in output:
            output[key] = [item[key] for item in items]
    return output
