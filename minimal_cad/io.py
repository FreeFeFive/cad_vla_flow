"""Small standard-library receipts; no run or dataset is overwritten."""

import hashlib
import json
import os
from pathlib import Path

import torch


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def source_hashes(root):
    return {str(path.relative_to(root)): digest(path)
            for folder in ("minimal_cad", "tools", "tests")
            for path in sorted((Path(root) / folder).glob("*.py"))}


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temp, path)


def append_json(path, payload):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def atomic_checkpoint(path, payload):
    path = Path(path)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def tensor_digest(model, *, exclude_prefix=()):
    hasher = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if name.startswith(exclude_prefix):
            continue
        value = tensor.detach().cpu().contiguous()
        hasher.update(name.encode())
        hasher.update(str(value.dtype).encode())
        hasher.update(str(tuple(value.shape)).encode())
        hasher.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return hasher.hexdigest()


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move(child, device) for key, child in value.items()}
    if isinstance(value, list):
        return [move(child, device) for child in value]
    return value
