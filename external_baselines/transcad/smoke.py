"""Small CPU configuration/input validation and one train/free-decode update."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .codec import from_deepcad
from .model import TransCAD, TransCADConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-architecture", action="store_true",
                        help="Keep published network widths/depths; still use only 32 input points")
    parser.add_argument("--output", type=Path, help="new JSON receipt; refuses to overwrite")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261018)
    config = (TransCADConfig(max_steps=5, max_primitives=4) if args.paper_architecture
              else TransCADConfig.smoke())
    vector = np.full((5, 17), -1.0)
    vector[:, 0] = [4, 2, 5, 3, 3]
    vector[1, [1, 2, 5]] = [128.25, 128.125, 12.25]
    vector[2, 6:] = [128, 128, 128, 128, 128, 128, 120, 10, 128, 1, 0]
    target = from_deepcad(vector, max_steps=config.max_steps,
                          max_primitives=config.max_primitives).targets()
    target = {key: tensor.unsqueeze(0) for key, tensor in target.items()}
    current, goal = torch.rand(1, 32, 3), torch.rand(1, 32, 3)
    words = torch.tensor([[1, 2, 0, 0]])
    model = TransCAD(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    output = model(current, goal, task_tokens=words, target_types=target["types"])
    losses = model.loss(output, target)
    if not torch.isfinite(losses["loss"]):
        raise RuntimeError("nonfinite CPU smoke loss")
    losses["loss"].backward()
    gradient = sum(float(p.grad.abs().sum()) for p in model.point_encoder.parameters()
                   if p.grad is not None)
    optimizer.step()
    sample = model.sample(current, goal, task_tokens=words)
    receipt = dict(device="cpu", seed=20261018, input_points=32,
                          paper_architecture=args.paper_architecture,
                          parameters=sum(p.numel() for p in model.parameters()),
                          losses={k: float(v.detach()) for k, v in losses.items()},
                          point_encoder_gradient_l1=gradient,
                          free_types=sample["types"].tolist(),
                          refined_shape=list(sample["loop_coords"].shape),
                          note="One synthetic update validates execution only; no training-quality claim")
    rendered = json.dumps(receipt, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
