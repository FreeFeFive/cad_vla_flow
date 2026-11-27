"""Shared typed FSQ for scalar CAD geometry from multiple datasets.

The older Fusion tokenizer encodes a fixed 68-position sketch/extrude layout.
This tokenizer instead operates on one normalized continuous field at a time,
which lets Fusion 360 and Zero-to-CAD use the same finite quantization grid
without forcing their native action schemas into the same fixed-size vector.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn

from cad_foundation.models.typed_fsq_geometry import FiniteScalarQuantizer
from cad_foundation.vla.quantization import TypedScalarQuantizer
from cad_foundation.vla.schema import canonical_group, canonical_name


JOINT_FSQ_VERSION = "joint_typed_fsq_v7"
CONTINUOUS_BASE_GROUPS = (
    "LENGTH",
    "COORDINATE",
    "ANGLE",
    "ANGLE_DEGREES",
    "RATIO",
    "POSITIVE",
    "GENERIC",
)
GEOMETRY_FAMILIES = ("FRAME", "SKETCH", "FEATURE", "TRANSFORM")

_FRAME_WORDS = {
    "axis", "basis", "frame", "normal", "origin", "plane", "support", "u_axis", "v_axis",
}
_SKETCH_WORDS = {
    "bbox", "circle", "curve", "ellipse", "loop", "profile", "sketch", "spline",
}
_TRANSFORM_WORDS = {
    "matrix", "pattern", "placement", "quaternion", "rotation", "scale", "transform", "translation",
}


def _field_words(field: str) -> set[str]:
    normalized = canonical_name(field).lower().replace("/", ".").replace(":", ".")
    return {part for part in normalized.replace("[", ".").replace("]", ".").split(".") if part}


def geometry_family(field: str) -> str:
    words = _field_words(field)
    joined = "_".join(sorted(words))
    if words & _FRAME_WORDS or any(word in joined for word in _FRAME_WORDS):
        return "FRAME"
    if words & _SKETCH_WORDS or any(word in joined for word in _SKETCH_WORDS):
        return "SKETCH"
    if words & _TRANSFORM_WORDS or any(word in joined for word in _TRANSFORM_WORDS):
        return "TRANSFORM"
    return "FEATURE"


def joint_group_name(base_group: str, field: str) -> str:
    base = canonical_group(base_group)
    if base not in CONTINUOUS_BASE_GROUPS:
        raise ValueError(f"Joint FSQ does not accept non-continuous group {base!r}")
    return canonical_group(f"JOINT_{geometry_family(field)}_{base}")


def default_joint_group_names() -> tuple[str, ...]:
    return tuple(
        canonical_group(f"JOINT_{family}_{base_group}")
        for family in GEOMETRY_FAMILIES
        for base_group in CONTINUOUS_BASE_GROUPS
    )


def stable_field_bucket(field: str, bucket_count: int) -> int:
    if bucket_count < 1:
        raise ValueError("field hash bucket count must be positive")
    digest = hashlib.blake2b(canonical_name(field).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False) % int(bucket_count)


@dataclass(frozen=True)
class JointFSQGroupSpec:
    name: str
    family: str
    base_group: str
    codebook_size: int

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "base_group": self.base_group,
            "codebook_size": self.codebook_size,
            "transform": "identity_code",
            "tokenizer": JOINT_FSQ_VERSION,
        }


def group_specs(group_names: Iterable[str], codebook_size: int) -> dict[str, JointFSQGroupSpec]:
    specs: dict[str, JointFSQGroupSpec] = {}
    for raw_name in group_names:
        name = canonical_group(raw_name)
        parts = name.split("_", 2)
        if len(parts) != 3 or parts[0] != "JOINT":
            raise ValueError(f"Invalid joint FSQ group name {name!r}")
        family, base_group = parts[1], parts[2]
        if family not in GEOMETRY_FAMILIES or base_group not in CONTINUOUS_BASE_GROUPS:
            raise ValueError(f"Unsupported joint FSQ group {name!r}")
        specs[name] = JointFSQGroupSpec(name, family, base_group, int(codebook_size))
    return specs


class JointTypedFSQTokenizer(nn.Module):
    """A type- and field-conditioned scalar autoencoder with an FSQ bottleneck."""

    def __init__(
        self,
        *,
        group_names: Iterable[str] = default_joint_group_names(),
        levels: Iterable[int] = (8, 5, 5, 5),
        hidden_dim: int = 192,
        group_embedding_dim: int = 32,
        field_embedding_dim: int = 32,
        field_hash_buckets: int = 4096,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.group_names = tuple(canonical_group(name) for name in group_names)
        if len(set(self.group_names)) != len(self.group_names):
            raise ValueError("joint FSQ group names must be unique")
        self.group_to_id = {name: index for index, name in enumerate(self.group_names)}
        self.field_hash_buckets = int(field_hash_buckets)
        self.fsq = FiniteScalarQuantizer(levels)
        self.group_embedding = nn.Embedding(len(self.group_names), int(group_embedding_dim))
        self.field_embedding = nn.Embedding(self.field_hash_buckets, int(field_embedding_dim))
        context_dim = int(group_embedding_dim) + int(field_embedding_dim)
        self.encoder = nn.Sequential(
            nn.Linear(1 + context_dim, int(hidden_dim)),
            nn.SiLU(),
            nn.LayerNorm(int(hidden_dim)),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), self.fsq.dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.fsq.dim + context_dim, int(hidden_dim)),
            nn.SiLU(),
            nn.LayerNorm(int(hidden_dim)),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), 1),
            nn.Tanh(),
        )
        self._config = {
            "levels": list(self.fsq.levels),
            "hidden_dim": int(hidden_dim),
            "group_embedding_dim": int(group_embedding_dim),
            "field_embedding_dim": int(field_embedding_dim),
            "field_hash_buckets": self.field_hash_buckets,
            "dropout": float(dropout),
        }

    @property
    def codebook_size(self) -> int:
        return int(self.fsq.codebook_size)

    def group_id(self, group: str) -> int:
        name = canonical_group(group)
        if name not in self.group_to_id:
            raise KeyError(f"Joint FSQ checkpoint does not contain group {name!r}")
        return self.group_to_id[name]

    def _context(self, group_ids: torch.Tensor, field_ids: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.group_embedding(group_ids.long()), self.field_embedding(field_ids.long())), dim=-1)

    def forward(
        self,
        values: torch.Tensor,
        group_ids: torch.Tensor,
        field_ids: torch.Tensor,
        *,
        quantize: bool = True,
    ) -> dict[str, torch.Tensor]:
        values = values.float().reshape(-1).clamp(-1.0, 1.0)
        context = self._context(group_ids.reshape(-1), field_ids.reshape(-1))
        encoded = self.encoder(torch.cat((values.unsqueeze(-1), context.float()), dim=-1))
        if quantize:
            codes, indices = self.fsq.quantize(encoded)
        else:
            codes = self.fsq.bounded(encoded)
            levels = self.fsq.levels_tensor.to(device=codes.device, dtype=codes.dtype)
            digits = ((codes.float() + 1.0) * 0.5 * (levels - 1.0)).round().long()
            indices = self.fsq.digits_to_indices(digits)
        reconstructed = self.decoder(torch.cat((codes.float(), context.float()), dim=-1)).squeeze(-1)
        return {
            "reconstructed": reconstructed,
            "indices": indices,
            "codes": codes,
            "encoded": encoded,
        }

    @torch.no_grad()
    def encode_indices(
        self,
        values: torch.Tensor,
        group_ids: torch.Tensor,
        field_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self(values, group_ids, field_ids, quantize=True)["indices"]

    @torch.no_grad()
    def decode_indices(
        self,
        indices: torch.Tensor,
        group_ids: torch.Tensor,
        field_ids: torch.Tensor,
    ) -> torch.Tensor:
        context = self._context(group_ids.reshape(-1), field_ids.reshape(-1))
        codes = self.fsq.indices_to_codes(indices.reshape(-1)).to(context.device)
        return self.decoder(torch.cat((codes.float(), context.float()), dim=-1)).squeeze(-1)

    def checkpoint_metadata(self) -> dict[str, Any]:
        return {
            "schema": JOINT_FSQ_VERSION,
            "group_names": list(self.group_names),
            "model_config": dict(self._config),
            "group_specs": {
                name: spec.to_json()
                for name, spec in group_specs(self.group_names, self.codebook_size).items()
            },
        }

    @classmethod
    def from_checkpoint_payload(cls, payload: dict[str, Any]) -> "JointTypedFSQTokenizer":
        schema = str(payload.get("schema") or payload.get("tokenizer_schema") or "")
        if schema != JOINT_FSQ_VERSION:
            raise ValueError(f"Expected {JOINT_FSQ_VERSION}, got {schema!r}")
        config = dict(payload.get("model_config") or {})
        model = cls(group_names=payload["group_names"], **config)
        state = payload.get("model") or payload.get("tokenizer_state_dict")
        if not isinstance(state, dict):
            raise ValueError("Joint FSQ checkpoint is missing model state")
        model.load_state_dict(state, strict=True)
        return model

    @classmethod
    def load(cls, path: Path, *, map_location: str | torch.device = "cpu") -> "JointTypedFSQTokenizer":
        try:
            payload = torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location=map_location)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid joint FSQ checkpoint at {path}")
        return cls.from_checkpoint_payload(payload)


class JointTypedFSQValueDecoder:
    """Decode generated joint-FSQ codes back to physical scalar values."""

    def __init__(self, model: JointTypedFSQTokenizer, *, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.specs = group_specs(self.model.group_names, self.model.codebook_size)
        self.scalar_quantizer = TypedScalarQuantizer()

    @classmethod
    def load(cls, checkpoint: Path, *, device: str | torch.device = "cpu") -> "JointTypedFSQValueDecoder":
        return cls(JointTypedFSQTokenizer.load(checkpoint), device=device)

    @torch.no_grad()
    def decode(self, *, group: str, field: str, code: int, scale: float | None = None) -> float:
        name = canonical_group(group)
        spec = self.specs.get(name)
        if spec is None:
            raise KeyError(f"Unknown joint FSQ group {name!r}")
        group_ids = torch.tensor([self.model.group_id(name)], dtype=torch.long, device=self.device)
        field_ids = torch.tensor(
            [stable_field_bucket(field, self.model.field_hash_buckets)], dtype=torch.long, device=self.device
        )
        indices = torch.tensor([int(code)], dtype=torch.long, device=self.device)
        normalized = float(self.model.decode_indices(indices, group_ids, field_ids)[0].item())
        if not math.isfinite(normalized):
            raise FloatingPointError(f"Joint FSQ decoded a non-finite value for {name}:{field}")
        return self.scalar_quantizer.denormalize(normalized, spec.base_group, scale=scale)
