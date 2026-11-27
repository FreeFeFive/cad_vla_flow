from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from minimal_cad.batched import RowBatches
from minimal_cad.data import load_cache
from minimal_cad.sharded_cache import INDEX_SCHEMA, SHARD_SCHEMA


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row(value: int) -> dict:
    return {
        "features": {"x": torch.tensor(value)},
        "targets": {"y": torch.tensor(value)},
        "metadata": {"sample_id": str(value)},
    }


def _index(tmp_path: Path) -> Path:
    split_descriptors = {}
    for split, values in (("train", range(5)), ("val", range(5, 8))):
        descriptors = []
        for shard_index, start in enumerate(range(0, len(values), 2)):
            rows = [_row(value) for value in list(values)[start:start + 2]]
            path = tmp_path / f"{split}_{shard_index:03d}.pt"
            torch.save({"schema": SHARD_SCHEMA, "split": split, "rows": rows}, path)
            descriptors.append({
                "path": path.name,
                "rows": len(rows),
                "size_bytes": path.stat().st_size,
                "sha256": _digest(path),
            })
        split_descriptors[split] = {"rows": len(values), "shards": descriptors}
    index = tmp_path / "cache_index.json"
    index.write_text(json.dumps({
        "schema": INDEX_SCHEMA,
        "status": "COMPLETE",
        "spec": {},
        "splits": split_descriptors,
    }))
    return index


def test_sharded_cache_loads_lazily_and_honours_limits(tmp_path: Path):
    cache = load_cache(_index(tmp_path), train_limit=3, val_limit=2)
    assert len(cache["train"]) == 3
    assert len(cache["val"]) == 2
    assert [int(row["features"]["x"]) for row in cache["train"]] == [0, 1, 2]


def test_sharded_batches_visit_every_row_once_per_epoch(tmp_path: Path):
    rows = load_cache(_index(tmp_path), train_limit=5, val_limit=1)["train"]
    batches = RowBatches(rows, "cpu", 2)
    observed = []
    while batches.epochs < 1 or batches.shard_pending or batches.active_shard_pending:
        observed.extend(batches.next()["features"]["x"].tolist())
    assert sorted(observed) == list(range(5))
    assert batches.epochs == 1


def test_sharded_cache_rejects_modified_shard(tmp_path: Path):
    index = _index(tmp_path)
    shard = tmp_path / "train_000.pt"
    shard.write_bytes(shard.read_bytes() + b"changed")
    try:
        load_cache(index, train_limit=1, val_limit=1)
    except ValueError as error:
        assert "size changed" in str(error)
    else:
        raise AssertionError("modified shard was accepted")
