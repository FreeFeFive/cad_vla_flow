from pathlib import Path

import torch

from tools.build_language_fixed_scale import build


def _row(profile_count: int) -> dict:
    return {
        "features": {"memory": torch.zeros(2, 3)},
        "targets": {
            "profile_count": torch.tensor(profile_count),
            "loop_count": torch.tensor([1, 0]),
            "curve_count": torch.zeros(2, 3, dtype=torch.long),
            "curve_type": torch.zeros(2, 3, 16, dtype=torch.long),
        },
        "metadata": {},
    }


def test_fixed_language_builder_accepts_non_512_bounded_cache(tmp_path: Path):
    source = tmp_path / "source.pt"
    torch.save({
        "schema": "test",
        "spec": {"model_config": {"architecture_version": 3}},
        "train": [_row(1), _row(2)],
        "val": [_row(1)],
    }, source)

    output = tmp_path / "language"
    build(source, output)
    result = torch.load(output / "cache.pt", map_location="cpu", weights_only=False)

    assert len(result["train"]) == 2
    assert len(result["val"]) == 1
    assert result["spec"]["model_config"]["use_language"] is True
    assert result["train"][0]["features"]["language_token_ids"].shape == (24,)
    assert "language_token_ids" not in torch.load(
        source, map_location="cpu", weights_only=False
    )["train"][0]["features"]
