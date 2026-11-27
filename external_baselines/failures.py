"""Narrow memory-failure classification shared by rollout and result audits."""
from __future__ import annotations

import re

import torch

from .native_codec import RepresentationError

_TYPED_MEMORY = re.compile(r"(?:^|:)\s*(?:(?:torch|torch\.cuda)\.)?(?:OutOfMemoryError|MemoryError)\s*:")
_REPRESENTATION = re.compile(r"(?:^|:)\s*RepresentationError\s*:")
_CUDA_MEMORY = re.compile(r"\bCUDA(?:\s+error)?\s*:?\s*out\s+of\s+memory\b", re.IGNORECASE)


def is_infrastructure_oom(error):
    """Recognize typed memory failures and their persistent error receipts.

    Prediction representation errors keep their own category. Generic runtime,
    geometry, and capacity errors are not reclassified through vague keywords.
    """
    if isinstance(error, RepresentationError):
        return False
    if isinstance(error, (MemoryError, torch.OutOfMemoryError)):
        return True
    if isinstance(error, BaseException):
        return isinstance(error, RuntimeError) and bool(
            _CUDA_MEMORY.search(str(error)) or _TYPED_MEMORY.search(str(error)))
    if isinstance(error, str):
        return not _REPRESENTATION.search(error) and bool(
            _TYPED_MEMORY.search(error) or _CUDA_MEMORY.search(error))
    return False


def infrastructure_oom_receipts(value, path="report"):
    """Find old or new OOM receipts, including nested executor failures."""
    found = []
    if isinstance(value, dict):
        if value.get("failure_kind") == "infrastructure_oom" or is_infrastructure_oom(value.get("error")):
            found.append(dict(path=path, error=value.get("error")))
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                found.extend(infrastructure_oom_receipts(item, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, (dict, list)):
                found.extend(infrastructure_oom_receipts(item, f"{path}[{index}]"))
    return found
