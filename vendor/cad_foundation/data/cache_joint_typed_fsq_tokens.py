"""Rewrite fixed-scalar CAD-VLA manifests with frozen joint typed-FSQ v7 codes."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from cad_foundation.models.joint_typed_fsq import (
    JOINT_FSQ_VERSION,
    JointTypedFSQTokenizer,
    group_specs,
    joint_group_name,
    stable_field_bucket,
)
from cad_foundation.vla.io import iter_jsonl
from cad_foundation.vla.quantization import TypedScalarQuantizer
from cad_foundation.vla.schema import (
    SequenceToken,
    TokenKind,
    geometry,
    geometry_slot_parts,
    geometry_slot_token,
    static,
    validate_sequence,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache joint typed-FSQ v7 codes into a CAD-VLA manifest")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--max-pending-rows", type=int, default=1024)
    return parser.parse_args()


def _checkpoint_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _descriptors(tokens: list[SequenceToken]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    pending_slot: tuple[int, str, str | None] | None = None
    for index, token in enumerate(tokens):
        if token.kind is TokenKind.STATIC:
            parts = geometry_slot_parts(token.value)
            pending_slot = (index, parts[0], parts[1]) if parts is not None else None
            continue
        if token.kind is not TokenKind.GEOMETRY:
            pending_slot = None
            continue
        raw = dict(token.raw) if isinstance(token.raw, dict) else {}
        if raw.get("value") is None:
            raise ValueError(
                "Joint FSQ caching requires fixed-scalar source manifests with raw values; "
                "do not pass an existing Fusion V6 FSQ manifest"
            )
        if pending_slot is None:
            raise ValueError(f"Geometry token at position {index} has no preceding slot")
        slot_index, slot_group, slot_field = pending_slot
        base_group = str(token.aux or slot_group)
        field = str(slot_field or raw.get("field") or "unknown")
        numeric = float(raw["value"])
        if not math.isfinite(numeric):
            raise ValueError(f"Non-finite geometry target {numeric} at {field}")
        scale = raw.get("scale")
        values.append(
            {
                "token_index": index,
                "slot_index": slot_index,
                "base_group": base_group,
                "field": field,
                "value": numeric,
                "scale": float(scale) if scale is not None else None,
                "raw": raw,
            }
        )
        pending_slot = None
    return values


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    manifest = args.manifest.expanduser().resolve()
    output = args.out.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu")
    model = JointTypedFSQTokenizer.load(checkpoint).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    scalar_quantizer = TypedScalarQuantizer()
    specs = group_specs(model.group_names, model.codebook_size)
    checkpoint_sha256 = _checkpoint_hash(checkpoint)
    stats: Counter[str] = Counter()

    pending: list[dict[str, Any]] = []
    pending_values = 0

    def flush(stream) -> None:
        nonlocal pending_values
        if not pending:
            return
        flat: list[tuple[dict[str, Any], dict[str, Any]]] = []
        normalized_values: list[float] = []
        group_ids: list[int] = []
        field_ids: list[int] = []
        for item in pending:
            for descriptor in item["descriptors"]:
                joint_group = joint_group_name(descriptor["base_group"], descriptor["field"])
                descriptor["joint_group"] = joint_group
                normalized_values.append(
                    scalar_quantizer.normalize(
                        descriptor["value"], descriptor["base_group"], scale=descriptor["scale"]
                    )
                )
                group_ids.append(model.group_id(joint_group))
                field_ids.append(stable_field_bucket(descriptor["field"], model.field_hash_buckets))
                flat.append((item, descriptor))
        if flat:
            with torch.no_grad():
                codes = model.encode_indices(
                    torch.tensor(normalized_values, dtype=torch.float32, device=device),
                    torch.tensor(group_ids, dtype=torch.long, device=device),
                    torch.tensor(field_ids, dtype=torch.long, device=device),
                ).cpu().tolist()
            for code, normalized, (item, descriptor) in zip(codes, normalized_values, flat):
                tokens = item["tokens"]
                joint_group = descriptor["joint_group"]
                field = descriptor["field"]
                tokens[descriptor["slot_index"]] = static(geometry_slot_token(joint_group, field))
                raw = dict(descriptor["raw"])
                raw.update(
                    {
                        "tokenizer": JOINT_FSQ_VERSION,
                        "base_group": descriptor["base_group"],
                        "field": field,
                        "value": descriptor["value"],
                        "scale": descriptor["scale"],
                        "normalized_value": float(normalized),
                    }
                )
                tokens[descriptor["token_index"]] = geometry(int(code), joint_group, raw=raw)
                item["used_groups"].add(joint_group)
                stats[f"geometry/{item['row'].get('dataset', 'unknown')}/{joint_group}"] += 1

        for item in pending:
            tokens = item["tokens"]
            validate_sequence(tokens)
            row = item["row"]
            row["target_sequence"] = [token.to_json() for token in tokens]
            row["geometry_group_specs"] = {
                name: specs[name].to_json() for name in sorted(item["used_groups"])
            }
            row["geometry_tokenizer"] = {
                "mode": JOINT_FSQ_VERSION,
                "layout": "typed_scalar_field_v1",
                "checkpoint_sha256": checkpoint_sha256,
                "levels": list(model.fsq.levels),
                "field_hash_buckets": model.field_hash_buckets,
                "shared_sources": ["fusion360", "zero_to_cad"],
            }
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            stats[f"rows/{row.get('dataset', 'unknown')}"] += 1
        pending.clear()
        pending_values = 0

    with output.open("w", encoding="utf-8") as stream:
        for row in iter_jsonl(manifest):
            tokens = [SequenceToken.from_json(item) for item in row.get("target_sequence") or []]
            descriptors = _descriptors(tokens)
            pending.append({"row": row, "tokens": tokens, "descriptors": descriptors, "used_groups": set()})
            pending_values += len(descriptors)
            if pending_values >= args.batch_size or len(pending) >= args.max_pending_rows:
                flush(stream)
        flush(stream)

    summary = {
        "schema": f"{JOINT_FSQ_VERSION}.cache_summary.v1",
        "manifest": str(manifest),
        "output": str(output),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "stats": dict(stats),
    }
    summary_path = args.summary or output.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
