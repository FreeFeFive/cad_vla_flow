"""Memory-mapped balanced dataset for the joint typed-FSQ corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class JointFSQCorpusDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, index_path: Path, *, split: str, samples_per_epoch: int | None = None) -> None:
        self.index_path = index_path.expanduser().resolve()
        payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.group_names = tuple(payload["group_names"])
        self.group_to_id = {name: index for index, name in enumerate(self.group_names)}
        source_names = sorted({str(entry["source"]) for entry in payload["entries"]})
        self.source_names = tuple(source_names)
        self.source_to_id = {name: index for index, name in enumerate(self.source_names)}
        root = self.index_path.parent
        self.buckets: list[dict[str, Any]] = []
        for entry in payload["entries"]:
            if str(entry["split"]) != str(split):
                continue
            values = np.load(root / entry["values"], mmap_mode="r")
            fields = np.load(root / entry["fields"], mmap_mode="r")
            if len(values) != len(fields) or len(values) == 0:
                continue
            self.buckets.append(
                {
                    "values": values,
                    "fields": fields,
                    "group_id": self.group_to_id[str(entry["group"])],
                    "source_id": self.source_to_id[str(entry["source"])],
                }
            )
        if not self.buckets:
            raise ValueError(f"Joint FSQ corpus has no {split!r} buckets")
        natural = sum(len(bucket["values"]) for bucket in self.buckets)
        self.samples_per_epoch = int(samples_per_epoch or natural)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        bucket_index = int(index) % len(self.buckets)
        cycle = int(index) // len(self.buckets)
        bucket = self.buckets[bucket_index]
        local_index = (cycle * 2_654_435_761 + bucket_index * 97_531) % len(bucket["values"])
        return {
            "value": torch.tensor(float(bucket["values"][local_index]), dtype=torch.float32),
            "field_id": torch.tensor(int(bucket["fields"][local_index]), dtype=torch.long),
            "group_id": torch.tensor(int(bucket["group_id"]), dtype=torch.long),
            "source_id": torch.tensor(int(bucket["source_id"]), dtype=torch.long),
        }
