"""Datasets and collation for typed autoregressive CAD-VLA training."""

from __future__ import annotations

import json
import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from cad_foundation.data.cad_geometry_quality import (
    DEFAULT_MAX_ABS_COORDINATE,
    DEFAULT_MAX_ENTITY_FEATURE_ABS,
    DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO,
    DEFAULT_MAX_VOLUME_TO_GOAL_CUBE_RATIO,
    inspect_cad_vla_row,
)
from cad_foundation.vla.io import (
    deterministic_sample,
    iter_jsonl,
    joint_goal_normalize,
    load_point_cloud,
    resolve_path,
    stable_text_ids,
)
from cad_foundation.vla.schema import TokenKind, deserialize_tokens
from cad_foundation.vla.vocab import CADVLAVocabulary

#实体来源（fusion，flluma，brep，zero_to_cad_history）编码为整数
SOURCE_TO_ID = {
    "unknown": 0,
    "canonical": 1,
    "fusion_history": 2,
    "flluma_history": 3,
    "brep": 4,
    "zero_to_cad_history": 5,
}
#监督目标名称
EFFECT_TARGET_NAMES = (
    "execution_success",
    "goal_improvement",
    "goal_distance_after",
    "constraint_satisfaction",
    "program_cost",
)

#加载json rows时使用的懒加载类，支持随机访问，也就是可以通过索引访问jsonl文件中的行，而不需要一次性加载整个文件到内存中
class LazyJSONLRows(Sequence[dict[str, Any]]):
    """Random-access JSONL rows backed by byte offsets instead of Python dicts."""

    def __init__(self, path: Path, offsets: list[int]) -> None:
        self.path = path.resolve()
        self.offsets = offsets
        self._handle: Any | None = None
        self._handle_pid: int | None = None

    def __len__(self) -> int:
        return len(self.offsets)

    def _process_handle(self) -> Any:
        pid = os.getpid()
        if self._handle is None or self._handle_pid != pid or self._handle.closed:
            if self._handle is not None and not self._handle.closed:
                self._handle.close()
            self._handle = self.path.open("rb")
            self._handle_pid = pid
        return self._handle

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self[item] for item in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        handle = self._process_handle()
        handle.seek(self.offsets[index])
        line = handle.readline()
        if not line:
            raise RuntimeError(f"Manifest changed after indexing: {self.path}")
        return json.loads(line)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        with self.path.open("rb") as handle:
            for offset in self.offsets:
                handle.seek(offset)
                line = handle.readline()
                if not line:
                    raise RuntimeError(f"Manifest changed after indexing: {self.path}")
                yield json.loads(line)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_handle"] = None
        state["_handle_pid"] = None
        return state

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None and not handle.closed:
            handle.close()

#初始化CAD-VLA数据集类，继承自torch.utils.data.Dataset
class CADVLADataset(Dataset):
    def __init__(
        self,
        manifest: Path,
        vocab: CADVLAVocabulary,
        *,
        roots: list[Path] | None = None,
        num_points: int = 2048,
        max_text_tokens: int = 128,
        text_hash_buckets: int = 32768,
        max_history_tokens: int = 128,
        max_action_tokens: int = 384,
        max_entities: int = 256,
        load_brep: bool = True,
        require_goal_points: bool = True,
        shuffle_entities: bool = False,
        entity_shuffle_seed: int = 0,
        max_refinement_values: int = 240,
        max_positive_sequences: int = 4,
        max_preference_candidates: int = 8,
        lazy_manifest: bool = False,
        max_manifest_rows: int | None = None,
        hf_tokenizer_path: str | Path | None = None,
        hf_tokenizer_local_files_only: bool = True,
        hf_tokenizer_trust_remote_code: bool = False,
        hf_tokenizer_use_fast: bool = True,
        text_apply_chat_template: bool = False,
        text_system_prompt: str = "",
        text_prompt_template: str = "{instruction}",
        validate_data_quality: bool = True,
        max_entity_feature_abs: float = DEFAULT_MAX_ENTITY_FEATURE_ABS,
        max_abs_coordinate: float = DEFAULT_MAX_ABS_COORDINATE,
        max_spatial_to_goal_ratio: float = DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO,
        max_volume_to_goal_cube_ratio: float = DEFAULT_MAX_VOLUME_TO_GOAL_CUBE_RATIO,
        max_quality_examples: int = 20,
        quarantine_invalid_episode_suffix: bool = True,
    ) -> None:
        self.manifest = manifest
        self.vocab = vocab
        self.roots = [manifest.parent, Path.cwd(), *(roots or [])]
        self.num_points = int(num_points)
        self.max_text_tokens = int(max_text_tokens)
        self.text_hash_buckets = int(text_hash_buckets)
        self.max_history_tokens = int(max_history_tokens)
        self.max_action_tokens = int(max_action_tokens)
        self.max_entities = int(max_entities)
        self.load_brep = bool(load_brep)
        self.shuffle_entities = bool(shuffle_entities)
        self.entity_shuffle_seed = int(entity_shuffle_seed)
        self.max_refinement_values = int(max_refinement_values)
        self.max_positive_sequences = max(int(max_positive_sequences), 1)
        self.max_preference_candidates = max(int(max_preference_candidates), 1)
        self.lazy_manifest = bool(lazy_manifest)
        self.max_manifest_rows = (
            max(int(max_manifest_rows), 1) if max_manifest_rows is not None else None
        )
        self.hf_tokenizer_path = (
            str(Path(os.path.expanduser(os.path.expandvars(str(hf_tokenizer_path)))).resolve())
            if hf_tokenizer_path is not None
            else None
        )
        self.hf_tokenizer_local_files_only = bool(hf_tokenizer_local_files_only)
        self.hf_tokenizer_trust_remote_code = bool(hf_tokenizer_trust_remote_code)
        self.hf_tokenizer_use_fast = bool(hf_tokenizer_use_fast)
        self.text_apply_chat_template = bool(text_apply_chat_template)
        self.text_system_prompt = str(text_system_prompt)
        self.text_prompt_template = str(text_prompt_template)
        self.validate_data_quality = bool(validate_data_quality)
        self.max_entity_feature_abs = float(max_entity_feature_abs)
        self.max_abs_coordinate = float(max_abs_coordinate)
        self.max_spatial_to_goal_ratio = float(max_spatial_to_goal_ratio)
        self.max_volume_to_goal_cube_ratio = float(max_volume_to_goal_cube_ratio)
        self.max_quality_examples = max(int(max_quality_examples), 0)
        self.quarantine_invalid_episode_suffix = bool(quarantine_invalid_episode_suffix)
        for name in (
            "max_entity_feature_abs",
            "max_abs_coordinate",
            "max_spatial_to_goal_ratio",
            "max_volume_to_goal_cube_ratio",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        self._hf_tokenizer: Any | None = None
        eager_rows: list[dict[str, Any]] = []
        lazy_offsets: list[int] = []
        skipped_reasons = {
            "sequence_too_short": 0,
            "sequence_too_long": 0,
            "missing_goal_points": 0,
        }
        quality_examples: list[dict[str, Any]] = []
        quarantined_episodes: set[str] = set()
        pointer_rows = 0
        pointer_tokens = 0
        geometry_modes: Counter[str] = Counter()
        accepted_sources: list[str] = []
        accepted_actions: list[str] = []

        def accept_row(row: dict[str, Any], offset: int | None = None) -> None:
            nonlocal pointer_rows, pointer_tokens
            dataset_name = str(row.get("dataset", "")).lower()
            episode_id = str(row.get("episode_id", ""))
            if (
                self.quarantine_invalid_episode_suffix
                and dataset_name == "zero_to_cad"
                and episode_id in quarantined_episodes
            ):
                key = "quality_quarantined_episode_suffix"
                skipped_reasons[key] = skipped_reasons.get(key, 0) + 1
                return
            if self.validate_data_quality:
                quality_issue = inspect_cad_vla_row(
                    row,
                    max_entity_feature_abs=self.max_entity_feature_abs,
                    max_abs_coordinate=self.max_abs_coordinate,
                    max_spatial_to_goal_ratio=self.max_spatial_to_goal_ratio,
                    max_volume_to_goal_cube_ratio=self.max_volume_to_goal_cube_ratio,
                )
                if quality_issue is not None:
                    key = f"quality_{quality_issue.code}"
                    skipped_reasons[key] = skipped_reasons.get(key, 0) + 1
                    if (
                        self.quarantine_invalid_episode_suffix
                        and dataset_name == "zero_to_cad"
                        and episode_id
                    ):
                        quarantined_episodes.add(episode_id)
                    if len(quality_examples) < self.max_quality_examples:
                        quality_examples.append(
                            {
                                "sample_id": str(row.get("sample_id", "")),
                                "episode_id": episode_id,
                                "dataset": dataset_name,
                                "step_index": row.get("step_index"),
                                "issue": quality_issue.to_dict(),
                            }
                        )
                    return
            sequence = row.get("target_sequence") or []
            if len(sequence) < 2:
                skipped_reasons["sequence_too_short"] += 1
                return
            if len(sequence) > self.max_action_tokens:
                skipped_reasons["sequence_too_long"] += 1
                return
            goal_path = resolve_path((row.get("goal") or {}).get("point_path"), self.roots)
            if require_goal_points and (goal_path is None or not goal_path.exists()):
                skipped_reasons["missing_goal_points"] += 1
                return
            row_pointer_tokens = sum(
                str(token.get("kind", "")).lower() == "pointer" for token in sequence
            )
            pointer_rows += int(row_pointer_tokens > 0)
            pointer_tokens += row_pointer_tokens
            geometry_modes[str((row.get("geometry_tokenizer") or {}).get("mode", "unknown"))] += 1
            accepted_sources.append(dataset_name or "unknown")
            accepted_actions.append(str((row.get("target_ir") or {}).get("action") or "unknown").lower())
            if offset is None:
                eager_rows.append(row)
            else:
                lazy_offsets.append(offset)

        if self.lazy_manifest:
            with manifest.open("rb") as handle:
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    if line.strip():
                        accept_row(json.loads(line), offset)
                        if self.max_manifest_rows is not None and len(lazy_offsets) >= self.max_manifest_rows:
                            break
            self.rows: Sequence[dict[str, Any]] = LazyJSONLRows(manifest, lazy_offsets)
        else:
            for row in iter_jsonl(manifest):
                accept_row(row)
                if self.max_manifest_rows is not None and len(eager_rows) >= self.max_manifest_rows:
                    break
            self.rows = eager_rows
        self.skipped_reasons = skipped_reasons
        self.skipped_rows = sum(skipped_reasons.values())
        self.pointer_rows = pointer_rows
        self.pointer_tokens = pointer_tokens
        self.geometry_tokenizer_modes = dict(geometry_modes)
        self.row_sources = accepted_sources
        self.row_actions = accepted_actions
        grouped_indices: dict[str, list[int]] = defaultdict(list)
        for index, source in enumerate(self.row_sources):
            grouped_indices[source].append(index)
        self.source_indices = dict(grouped_indices)
        self.source_counts = {source: len(indices) for source, indices in self.source_indices.items()}
        self.quality_examples = quality_examples
        self.quarantined_episodes = len(quarantined_episodes)
        if not self.rows:
            raise ValueError(f"No usable CAD-VLA rows in {manifest}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        # Tokenizers are opened independently in each DataLoader worker.
        state["_hf_tokenizer"] = None
        return state

    def _get_hf_tokenizer(self) -> Any:
        if self.hf_tokenizer_path is None:
            return None
        if self._hf_tokenizer is None:
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "Qwen text tokenization requires transformers>=4.51.0. "
                    "Install requirements-qwen-cad-vla.txt."
                ) from exc
            tokenizer = AutoTokenizer.from_pretrained(
                self.hf_tokenizer_path,
                local_files_only=self.hf_tokenizer_local_files_only,
                trust_remote_code=self.hf_tokenizer_trust_remote_code,
                use_fast=self.hf_tokenizer_use_fast,
            )
            if tokenizer.pad_token_id is None:
                if tokenizer.eos_token_id is not None:
                    tokenizer.pad_token = tokenizer.eos_token
                elif tokenizer.unk_token_id is not None:
                    tokenizer.pad_token = tokenizer.unk_token
                else:
                    raise ValueError("Qwen tokenizer has no pad, EOS, or unknown token")
            self._hf_tokenizer = tokenizer
        return self._hf_tokenizer

    def _encode_text(self, instruction: str) -> tuple[torch.Tensor, torch.Tensor]:
        tokenizer = self._get_hf_tokenizer()
        if tokenizer is None:
            return stable_text_ids(
                instruction,
                buckets=self.text_hash_buckets,
                max_tokens=self.max_text_tokens,
            )
        prompt = self.text_prompt_template.replace("{instruction}", instruction)
        if self.text_apply_chat_template:
            messages = []
            if self.text_system_prompt:
                messages.append({"role": "system", "content": self.text_system_prompt})
            messages.append({"role": "user", "content": prompt})
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        elif self.text_system_prompt:
            prompt = f"{self.text_system_prompt}\n{prompt}"
        encoded = tokenizer(
            prompt,
            add_special_tokens=not self.text_apply_chat_template,
            max_length=self.max_text_tokens,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return encoded["input_ids"][0].long(), encoded["attention_mask"][0].bool()
    #点云加载，将当前点云和目标点云加载为torch张量，并进行归一化和采样
    def _load_points(self, row: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        current_path = resolve_path((row.get("current") or {}).get("point_path"), self.roots)
        goal_path = resolve_path((row.get("goal") or {}).get("point_path"), self.roots)
        current = load_point_cloud(current_path if current_path and current_path.exists() else None)
        goal = load_point_cloud(goal_path if goal_path and goal_path.exists() else None)
        current, goal, normalization = joint_goal_normalize(current, goal)
        current_sampled, current_mask = deterministic_sample(current, self.num_points, f"{row['sample_id']}:current")
        goal_sampled, goal_mask = deterministic_sample(goal, self.num_points, f"{row['sample_id']}:goal")
        return (
            torch.from_numpy(current_sampled),
            torch.from_numpy(current_mask),
            torch.from_numpy(goal_sampled),
            torch.from_numpy(goal_mask),
            normalization,
        )

    def _compact_entities_and_sequence(
        self,
        row: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[Any]]:
        entities, sequences = self._compact_entities_and_sequences(
            row,
            [deserialize_tokens(row.get("target_sequence") or [])],
        )
        return entities, sequences[0]

    def _compact_entities_and_sequences(
        self,
        row: dict[str, Any],
        sequences: list[list[Any]],
    ) -> tuple[list[dict[str, Any]], list[list[Any]]]:
        entities = list(row.get("entities") or [])
        target_entity_ids = {
            int(token.value)
            for sequence in sequences
            for token in sequence
            if token.kind is TokenKind.POINTER
        }
        if target_entity_ids and max(target_entity_ids) >= len(entities):
            raise ValueError(f"Pointer target outside entity table in {row.get('sample_id')}")
        if len(entities) > self.max_entities:
            required = sorted(target_entity_ids)
            keep = required + [index for index in range(len(entities)) if index not in target_entity_ids]
            keep = keep[: self.max_entities]
            if not target_entity_ids.issubset(set(keep)):
                raise ValueError(f"max_entities={self.max_entities} cannot retain all pointer targets")
        else:
            keep = list(range(len(entities)))

        old_to_new = {old: new for new, old in enumerate(keep)}
        compact = []
        for new_id, old_id in enumerate(keep):
            entity = dict(entities[old_id])
            entity["local_id"] = new_id
            compact.append(entity)
        remapped_sequences = [
            [
                type(token)(token.kind, old_to_new[int(token.value)], token.aux, token.raw)
                if token.kind is TokenKind.POINTER
                else token
                for token in sequence
            ]
            for sequence in sequences
        ]

        if self.shuffle_entities and len(compact) > 1:
            sample_id = str(row.get("sample_id", ""))
            digest = hashlib.blake2b(
                f"{self.entity_shuffle_seed}:{sample_id}".encode("utf-8"),
                digest_size=8,
            ).digest()
            rng = np.random.default_rng(int.from_bytes(digest, "little", signed=False))
            permutation = rng.permutation(len(compact)).tolist()
            compact_to_shuffled = {old: new for new, old in enumerate(permutation)}
            compact = [dict(compact[old]) for old in permutation]
            for new_id, entity in enumerate(compact):
                entity["local_id"] = new_id
            remapped_sequences = [
                [
                    type(token)(token.kind, compact_to_shuffled[int(token.value)], token.aux, token.raw)
                    if token.kind is TokenKind.POINTER
                    else token
                    for token in sequence
                ]
                for sequence in remapped_sequences
            ]
        return compact, remapped_sequences

    @staticmethod
    def _sequence_payload(value: Any) -> list[dict[str, Any]] | None:
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            candidate = value.get("target_sequence", value.get("sequence"))
            return candidate if isinstance(candidate, list) else None
        return None

    def _row_sequence_sets(
        self,
        row: dict[str, Any],
    ) -> tuple[list[list[Any]], list[tuple[list[Any], float]]]:
        primary = deserialize_tokens(row.get("target_sequence") or [])
        positives = [primary]
        seen = {json.dumps(row.get("target_sequence") or [], sort_keys=True)}
        for payload in row.get("valid_target_sequences") or []:
            sequence_payload = self._sequence_payload(payload)
            if not sequence_payload:
                continue
            key = json.dumps(sequence_payload, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            sequence = deserialize_tokens(sequence_payload)
            if 2 <= len(sequence) <= self.max_action_tokens:
                positives.append(sequence)
            if len(positives) >= self.max_positive_sequences:
                break
        preferences: list[tuple[list[Any], float]] = []
        for payload in row.get("candidate_preferences") or []:
            sequence_payload = self._sequence_payload(payload)
            if not sequence_payload:
                continue
            sequence = deserialize_tokens(sequence_payload)
            if not 2 <= len(sequence) <= self.max_action_tokens:
                continue
            score = float(payload.get("score", payload.get("total_score", 0.0)))
            if not np.isfinite(score):
                continue
            preferences.append((sequence, score))
            if len(preferences) >= self.max_preference_candidates:
                break
        return positives, preferences

    def _encode_sequence_set(
        self,
        sequences: list[list[Any]],
        maximum: int,
    ) -> dict[str, torch.Tensor]:
        encoded = [self._encode_action(sequence) for sequence in sequences[:maximum]]
        if not encoded:
            raise ValueError("A sequence set must contain at least one sequence")
        keys = list(encoded[0])
        result = {
            key: torch.stack([
                item[key] if index < len(encoded) else encoded[0][key]
                for index, item in enumerate(encoded + [encoded[0]] * (maximum - len(encoded)))
            ])
            for key in keys
        }
        result["valid"] = torch.tensor(
            [index < len(encoded) for index in range(maximum)],
            dtype=torch.bool,
        )
        return result

    def _encode_action(self, sequence: list[Any]) -> dict[str, torch.Tensor]:
        input_tokens = sequence[:-1]
        target_tokens = sequence[1:]
        length = min(len(input_tokens), self.max_action_tokens - 1)
        shape = (self.max_action_tokens - 1,)
        input_kind = torch.full(shape, int(TokenKind.PAD), dtype=torch.long)
        input_value = torch.zeros(shape, dtype=torch.long)
        input_aux = torch.zeros(shape, dtype=torch.long)
        target_kind = torch.full(shape, int(TokenKind.PAD), dtype=torch.long)
        target_value = torch.zeros(shape, dtype=torch.long)
        target_aux = torch.zeros(shape, dtype=torch.long)
        target_raw_value = torch.zeros(shape, dtype=torch.float32)
        target_raw_scale = torch.zeros(shape, dtype=torch.float32)
        target_raw_valid = torch.zeros(shape, dtype=torch.bool)
        target_raw_scale_valid = torch.zeros(shape, dtype=torch.bool)
        action_mask = torch.zeros(shape, dtype=torch.bool)

        def encode_one(token: Any) -> tuple[int, int, int]:
            if token.kind is TokenKind.STATIC:
                return int(TokenKind.STATIC), self.vocab.static_id(str(token.value)), 0
            if token.kind is TokenKind.POINTER:
                return int(TokenKind.POINTER), int(token.value), self.vocab.role_id(str(token.aux))
            if token.kind is TokenKind.GEOMETRY:
                return int(TokenKind.GEOMETRY), int(token.value), self.vocab.group_id(str(token.aux))
            raise ValueError(f"Unsupported token kind {token.kind}")

        for index in range(length):
            input_kind[index], input_value[index], input_aux[index] = encode_one(input_tokens[index])
            target_kind[index], target_value[index], target_aux[index] = encode_one(target_tokens[index])
            raw = target_tokens[index].raw
            if target_tokens[index].kind is TokenKind.GEOMETRY and isinstance(raw, dict):
                value = raw.get("value")
                scale = raw.get("scale")
                if value is not None and np.isfinite(float(value)):
                    target_raw_value[index] = float(value)
                    target_raw_valid[index] = True
                if scale is not None and np.isfinite(float(scale)):
                    target_raw_scale[index] = float(scale)
                    target_raw_scale_valid[index] = True
            action_mask[index] = True
        return {
            "input_kind": input_kind,
            "input_value": input_value,
            "input_aux": input_aux,
            "target_kind": target_kind,
            "target_value": target_value,
            "target_aux": target_aux,
            "target_raw_value": target_raw_value,
            "target_raw_scale": target_raw_scale,
            "target_raw_valid": target_raw_valid,
            "target_raw_scale_valid": target_raw_scale_valid,
            "action_mask": action_mask,
        }

    def _load_brep_graph(self, row: dict[str, Any]) -> dict[str, torch.Tensor] | None:
        if not self.load_brep:
            return None
        path = resolve_path((row.get("current") or {}).get("brep_graph_path"), self.roots)
        if path is None or not path.exists():
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        required = [
            "global_features",
            "vertex_features",
            "edge_features",
            "face_features",
            "edge_vertex_index",
            "face_edge_index",
            "wire_edge_index",
            "wire_face_index",
            "wire_is_outer",
        ]
        if any(key not in payload for key in required):
            return None
        return {key: payload[key] for key in required}

    def _encode_refinement_target(self, row: dict[str, Any]) -> dict[str, torch.Tensor]:
        payload = row.get("refinement_target") or {}
        values = list(payload.get("values") or [])[: self.max_refinement_values]
        masks = list(payload.get("mask") or [])[: self.max_refinement_values]
        scales = list(payload.get("scales") or [])[: self.max_refinement_values]
        target = torch.zeros(self.max_refinement_values, dtype=torch.float32)
        mask = torch.zeros(self.max_refinement_values, dtype=torch.bool)
        scale = torch.ones(self.max_refinement_values, dtype=torch.float32)
        for index, value in enumerate(values):
            if index >= len(masks) or not bool(masks[index]):
                continue
            numeric = float(value)
            if not np.isfinite(numeric):
                continue
            target[index] = numeric
            mask[index] = True
            if index < len(scales) and np.isfinite(float(scales[index])):
                scale[index] = float(scales[index])
        return {
            "refinement_target": target,
            "refinement_mask": mask,
            "refinement_scale": scale,
        }

    @staticmethod
    def _encode_effect_target(row: dict[str, Any]) -> dict[str, torch.Tensor]:
        payload = row.get("effect_target") or row.get("executor_supervision") or {}
        target = torch.zeros(len(EFFECT_TARGET_NAMES), dtype=torch.float32)
        mask = torch.zeros(len(EFFECT_TARGET_NAMES), dtype=torch.bool)
        for index, name in enumerate(EFFECT_TARGET_NAMES):
            value = payload.get(name)
            if value is None:
                continue
            numeric = float(value)
            if np.isfinite(numeric):
                target[index] = numeric
                mask[index] = True
        score = payload.get("score", row.get("candidate_score"))
        score_target = torch.tensor(0.0, dtype=torch.float32)
        score_valid = torch.tensor(False, dtype=torch.bool)
        if score is not None and np.isfinite(float(score)):
            score_target.fill_(float(score))
            score_valid.fill_(True)
        return {
            "effect_target": target,
            "effect_mask": mask,
            "candidate_score_target": score_target,
            "candidate_score_valid": score_valid,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        current_points, current_point_mask, goal_points, goal_point_mask, normalization = self._load_points(row)
        positive_sequences, preference_pairs = self._row_sequence_sets(row)
        all_sequences = positive_sequences + [sequence for sequence, _ in preference_pairs]
        entities, remapped = self._compact_entities_and_sequences(row, all_sequences)
        positive_sequences = remapped[: len(positive_sequences)]
        preference_sequences = remapped[len(positive_sequences):]
        sequence = positive_sequences[0]
        entity_features = torch.tensor(
            [entity.get("numeric_features") or [0.0] * 32 for entity in entities],
            dtype=torch.float32,
        )
        if entity_features.numel() and not torch.isfinite(entity_features).all():
            bad = (~torch.isfinite(entity_features)).nonzero(as_tuple=False)[0].tolist()
            raise FloatingPointError(
                "Non-finite entity feature escaped manifest validation: "
                f"sample_id={row.get('sample_id')} entity_index={bad[0]} feature_index={bad[1]}"
            )
        entity_type_ids = torch.tensor(
            [self.vocab.entity_type_id(str(entity.get("entity_type"))) for entity in entities],
            dtype=torch.long,
        )
        entity_source_ids = torch.tensor(
            [SOURCE_TO_ID.get(str(entity.get("source", "unknown")).lower(), 0) for entity in entities],
            dtype=torch.long,
        )
        stable_to_local = {str(entity.get("stable_id")): local_id for local_id, entity in enumerate(entities)}
        entity_parent_ids = torch.tensor(
            [stable_to_local.get(str(entity.get("parent_stable_id")), -1) for entity in entities],
            dtype=torch.long,
        )
        text_ids, text_mask = self._encode_text(str(row.get("instruction") or ""))
        history_values = [self.vocab.static_id(str(token)) for token in (row.get("history_static_tokens") or [])]
        history_values = history_values[-self.max_history_tokens :]
        history_ids = torch.zeros(self.max_history_tokens, dtype=torch.long)
        history_mask = torch.zeros(self.max_history_tokens, dtype=torch.bool)
        if history_values:
            history_ids[: len(history_values)] = torch.tensor(history_values, dtype=torch.long)
            history_mask[: len(history_values)] = True
        item = {
            "sample_id": str(row["sample_id"]),
            "dataset": str(row.get("dataset")),
            "episode_id": str(row.get("episode_id")),
            "current_points": current_points.float(),
            "current_point_mask": current_point_mask,
            "goal_points": goal_points.float(),
            "goal_point_mask": goal_point_mask,
            "text_ids": text_ids,
            "text_mask": text_mask,
            "history_ids": history_ids,
            "history_mask": history_mask,
            "entity_features": entity_features,
            "entity_type_ids": entity_type_ids,
            "entity_source_ids": entity_source_ids,
            "entity_parent_ids": entity_parent_ids,
            "normalization": normalization,
            "target_ir": row.get("target_ir") or {},
            "entities": entities,
            "instruction": str(row.get("instruction") or ""),
            "current": dict(row.get("current") or {}),
            "next": dict(row.get("next") or {}),
            "goal": dict(row.get("goal") or {}),
            "geometry_tokenizer": dict(row.get("geometry_tokenizer") or {}),
            **self._encode_refinement_target(row),
            **self._encode_effect_target(row),
            **self._encode_action(sequence),
        }
        positive_encoded = self._encode_sequence_set(positive_sequences, self.max_positive_sequences)
        for key, value in positive_encoded.items():
            item[f"positive_{key}"] = value
        preference_source = preference_sequences or [sequence]
        preference_encoded = self._encode_sequence_set(preference_source, self.max_preference_candidates)
        preference_valid = torch.zeros(self.max_preference_candidates, dtype=torch.bool)
        preference_scores = torch.zeros(self.max_preference_candidates, dtype=torch.float32)
        for candidate_index, (_, score) in enumerate(preference_pairs[: self.max_preference_candidates]):
            preference_valid[candidate_index] = True
            preference_scores[candidate_index] = float(score)
        for key, value in preference_encoded.items():
            if key == "valid":
                continue
            item[f"preference_{key}"] = value
        item["preference_valid"] = preference_valid
        item["preference_score"] = preference_scores
        brep = self._load_brep_graph(row)
        if brep is not None:
            item["brep_graph"] = brep
        return item


def _pad_2d(items: list[torch.Tensor], *, value: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    max_length = max((item.shape[0] for item in items), default=0)
    feature_dim = items[0].shape[1] if items and items[0].ndim == 2 else 0
    out = torch.full((len(items), max_length, feature_dim), value, dtype=items[0].dtype if items else torch.float32)
    mask = torch.zeros((len(items), max_length), dtype=torch.bool)
    for index, item in enumerate(items):
        out[index, : item.shape[0]] = item
        mask[index, : item.shape[0]] = True
    return out, mask


def _pad_1d(items: list[torch.Tensor], max_length: int, *, value: int = 0) -> torch.Tensor:
    out = torch.full((len(items), max_length), value, dtype=items[0].dtype)
    for index, item in enumerate(items):
        out[index, : item.shape[0]] = item
    return out


def _pad_pairs(items: list[torch.Tensor]) -> torch.Tensor:
    max_pairs = max((item.shape[1] for item in items), default=0)
    out = torch.full((len(items), 2, max_pairs), -1, dtype=torch.long)
    for index, item in enumerate(items):
        out[index, :, : item.shape[1]] = item.long()
    return out


def collate_brep_graphs(graphs: list[dict[str, torch.Tensor] | None]) -> dict[str, torch.Tensor] | None:
    if not any(graph is not None for graph in graphs):
        return None
    template = next(graph for graph in graphs if graph is not None)
    assert template is not None
    normalized = []
    for graph in graphs:
        if graph is not None:
            normalized.append(graph)
            continue
        normalized.append({
            "global_features": torch.zeros_like(template["global_features"]),
            "vertex_features": torch.empty((0, template["vertex_features"].shape[-1])),
            "edge_features": torch.empty((0, template["edge_features"].shape[-1])),
            "face_features": torch.empty((0, template["face_features"].shape[-1])),
            "edge_vertex_index": torch.empty((2, 0), dtype=torch.long),
            "face_edge_index": torch.empty((2, 0), dtype=torch.long),
            "wire_edge_index": torch.empty((2, 0), dtype=torch.long),
            "wire_face_index": torch.empty((0,), dtype=torch.long),
            "wire_is_outer": torch.empty((0,), dtype=torch.bool),
        })
    vertex, vertex_mask = _pad_2d([graph["vertex_features"].float() for graph in normalized])
    edge, edge_mask = _pad_2d([graph["edge_features"].float() for graph in normalized])
    face, face_mask = _pad_2d([graph["face_features"].float() for graph in normalized])
    max_wires = max((graph["wire_face_index"].shape[0] for graph in normalized), default=0)
    wire_face = torch.full((len(normalized), max_wires), -1, dtype=torch.long)
    wire_outer = torch.zeros((len(normalized), max_wires), dtype=torch.bool)
    wire_mask = torch.zeros((len(normalized), max_wires), dtype=torch.bool)
    for index, graph in enumerate(normalized):
        count = graph["wire_face_index"].shape[0]
        wire_face[index, :count] = graph["wire_face_index"].long()
        wire_outer[index, :count] = graph["wire_is_outer"].bool()
        wire_mask[index, :count] = True
    return {
        "global_features": torch.stack([graph["global_features"].float() for graph in normalized]),
        "vertex_features": vertex,
        "vertex_mask": vertex_mask,
        "edge_features": edge,
        "edge_mask": edge_mask,
        "face_features": face,
        "face_mask": face_mask,
        "edge_vertex_index": _pad_pairs([graph["edge_vertex_index"] for graph in normalized]),
        "face_edge_index": _pad_pairs([graph["face_edge_index"] for graph in normalized]),
        "wire_edge_index": _pad_pairs([graph["wire_edge_index"] for graph in normalized]),
        "wire_face_index": wire_face,
        "wire_is_outer": wire_outer,
        "wire_mask": wire_mask,
    }


def balanced_source_indices(
    dataset: CADVLADataset,
    *,
    sources: list[str] | None = None,
    samples_per_source: int = 0,
    total_samples: int = 0,
    seed: int = 0,
    shuffle: bool = False,
) -> list[int]:
    """Return deterministic round-robin indices across the requested sources."""

    selected_sources = [str(source).lower() for source in (sources or sorted(dataset.source_indices))]
    groups: dict[str, list[int]] = {}
    rng = random.Random(int(seed))
    for source in selected_sources:
        indices = list(dataset.source_indices.get(source, []))
        if shuffle:
            rng.shuffle(indices)
        if samples_per_source > 0:
            indices = indices[: int(samples_per_source)]
        if indices:
            groups[source] = indices
    if not groups:
        raise ValueError(f"None of the requested validation sources are present: {selected_sources}")

    limit = int(total_samples)
    offsets = {source: 0 for source in groups}
    output: list[int] = []
    while limit <= 0 or len(output) < limit:
        advanced = False
        for source in selected_sources:
            indices = groups.get(source)
            if not indices:
                continue
            offset = offsets[source]
            if offset >= len(indices):
                continue
            output.append(indices[offset])
            offsets[source] = offset + 1
            advanced = True
            if limit > 0 and len(output) >= limit:
                break
        if not advanced:
            break
    return output


def cad_vla_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    entity_features, entity_mask = _pad_2d([item["entity_features"] for item in batch])
    max_entities = entity_features.shape[1]
    entity_type_ids = _pad_1d([item["entity_type_ids"] for item in batch], max_entities)
    entity_source_ids = _pad_1d([item["entity_source_ids"] for item in batch], max_entities)
    entity_parent_ids = _pad_1d([item["entity_parent_ids"] for item in batch], max_entities, value=-1)
    tensor_keys = [
        "current_points",
        "current_point_mask",
        "goal_points",
        "goal_point_mask",
        "text_ids",
        "text_mask",
        "history_ids",
        "history_mask",
        "input_kind",
        "input_value",
        "input_aux",
        "target_kind",
        "target_value",
        "target_aux",
        "target_raw_value",
        "target_raw_scale",
        "target_raw_valid",
        "target_raw_scale_valid",
        "action_mask",
        "refinement_target",
        "refinement_mask",
        "refinement_scale",
        "effect_target",
        "effect_mask",
        "candidate_score_target",
        "candidate_score_valid",
    ]
    sequence_tensor_names = [
        "input_kind", "input_value", "input_aux", "target_kind", "target_value", "target_aux",
        "target_raw_value", "target_raw_scale", "target_raw_valid", "target_raw_scale_valid", "action_mask",
    ]
    tensor_keys.extend([f"positive_{name}" for name in sequence_tensor_names])
    tensor_keys.extend([f"preference_{name}" for name in sequence_tensor_names])
    tensor_keys.extend(["positive_valid", "preference_valid", "preference_score"])
    out: dict[str, Any] = {key: torch.stack([item[key] for item in batch]) for key in tensor_keys}
    out.update({
        "entity_features": entity_features,
        "entity_mask": entity_mask,
        "entity_type_ids": entity_type_ids,
        "entity_source_ids": entity_source_ids,
        "entity_parent_ids": entity_parent_ids,
        "sample_id": [item["sample_id"] for item in batch],
        "dataset": [item["dataset"] for item in batch],
        "episode_id": [item["episode_id"] for item in batch],
        "normalization": [item["normalization"] for item in batch],
        "target_ir": [item["target_ir"] for item in batch],
        "entities": [item["entities"] for item in batch],
        "instruction": [item["instruction"] for item in batch],
        "current": [item["current"] for item in batch],
        "next": [item["next"] for item in batch],
        "goal": [item["goal"] for item in batch],
        "geometry_tokenizer": [item["geometry_tokenizer"] for item in batch],
    })
    brep = collate_brep_graphs([item.get("brep_graph") for item in batch])
    if brep is not None:
        out["brep_graph"] = brep
    return out
