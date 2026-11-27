"""Content-addressed frozen-feature shards for datasets larger than one cache."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import torch


INDEX_SCHEMA = "cad_autonomous.sharded_frozen_cache.v1"
SHARD_SCHEMA = "cad_autonomous.frozen_feature_shard.v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ShardedRows(Sequence[Mapping[str, Any]]):
    """Lazy random-access rows with a small per-process shard cache."""

    def __init__(
        self,
        index_path: Path,
        descriptors: list[dict[str, Any]],
        *,
        limit: int = 0,
        verify_hashes: bool = True,
        cached_shards: int = 1,
    ) -> None:
        self.index_path = index_path.resolve()
        self.descriptors = []
        remaining = limit if limit > 0 else sum(int(item["rows"]) for item in descriptors)
        for descriptor in descriptors:
            if remaining <= 0:
                break
            count = min(int(descriptor["rows"]), remaining)
            copied = dict(descriptor, rows=count)
            path = Path(str(copied["path"]))
            if not path.is_absolute():
                path = self.index_path.parent / path
            copied["resolved_path"] = path.resolve()
            if not copied["resolved_path"].is_file():
                raise FileNotFoundError(f"frozen feature shard is missing: {copied['resolved_path']}")
            if copied["resolved_path"].stat().st_size != int(copied["size_bytes"]):
                raise ValueError(f"frozen feature shard size changed: {copied['resolved_path']}")
            if verify_hashes and file_sha256(copied["resolved_path"]) != copied["sha256"]:
                raise ValueError(f"frozen feature shard hash changed: {copied['resolved_path']}")
            self.descriptors.append(copied)
            remaining -= count
        self._length = sum(int(item["rows"]) for item in self.descriptors)
        self._offsets = []
        cursor = 0
        for descriptor in self.descriptors:
            self._offsets.append(cursor)
            cursor += int(descriptor["rows"])
        self._cache: OrderedDict[int, list[Mapping[str, Any]]] = OrderedDict()
        self._cached_shards = max(1, int(cached_shards))

    def __len__(self) -> int:
        return self._length

    def _load(self, shard_index: int) -> list[Mapping[str, Any]]:
        rows = self._cache.pop(shard_index, None)
        if rows is None:
            descriptor = self.descriptors[shard_index]
            payload = torch.load(
                descriptor["resolved_path"], map_location="cpu", weights_only=False, mmap=True
            )
            if payload.get("schema") != SHARD_SCHEMA:
                raise ValueError(f"unknown frozen feature shard: {descriptor['resolved_path']}")
            rows = payload.get("rows")
            if not isinstance(rows, list) or len(rows) < int(descriptor["rows"]):
                raise ValueError(f"frozen feature shard row count differs: {descriptor['resolved_path']}")
            rows = rows[: int(descriptor["rows"])]
        self._cache[shard_index] = rows
        while len(self._cache) > self._cached_shards:
            self._cache.popitem(last=False)
        return rows

    def shard_rows(self, shard_index: int) -> list[Mapping[str, Any]]:
        return self._load(shard_index)

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step != 1:
                return [self[position] for position in range(start, stop, step)]
            return [self[position] for position in range(start, stop)]
        position = int(index)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError(position)
        for shard_index in range(len(self.descriptors) - 1, -1, -1):
            offset = self._offsets[shard_index]
            if position >= offset:
                return self._load(shard_index)[position - offset]
        raise IndexError(position)

    def __iter__(self) -> Iterator[Mapping[str, Any]]:
        for shard_index in range(len(self.descriptors)):
            yield from self._load(shard_index)


def load_sharded_cache(
    path: str | Path,
    *,
    train_limit: int = 0,
    val_limit: int = 0,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    index_path = Path(path).resolve()
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if payload.get("schema") != INDEX_SCHEMA or payload.get("status") != "COMPLETE":
        raise ValueError("unknown or incomplete sharded frozen cache")
    splits = payload.get("splits") or {}
    result = {key: value for key, value in payload.items() if key != "splits"}
    for split, limit in (("train", train_limit), ("val", val_limit)):
        descriptors = (splits.get(split) or {}).get("shards") or []
        if not descriptors:
            raise ValueError(f"sharded cache has no {split} shards")
        result[split] = ShardedRows(
            index_path,
            descriptors,
            limit=limit,
            verify_hashes=verify_hashes,
        )
    result["cache_index_path"] = str(index_path)
    return result
