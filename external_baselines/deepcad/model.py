"""Official DeepCAD AE followed by independent PointNet++ latent regression.

The point branch receives current/goal clouds and the existing task hint for
the continuation task. AE reconstruction is never used as point performance.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from external_baselines.native_codec import ARGUMENT_MASK
from external_baselines.transcad.pointnet import PointNetPlusPlus
from .pointnet import OfficialPC2CADEncoder


@dataclass(frozen=True)
class DeepCADConfig:
    width: int = 256
    latent_width: int = 256
    encoder_layers: int = 4
    decoder_layers: int = 4
    heads: int = 8
    feedforward: int = 512
    dropout: float = 0.1
    max_length: int = 60
    max_groups: int = 30
    task_vocab_size: int = 31
    command_weight: float = 1.0
    parameter_weight: float = 2.0
    point_encoder_variant: str = "official_pc2cad"


def _official_transformer():
    # Keep upstream modules untouched; fail explicitly if its cadlib name has
    # already been taken by an unrelated package in this Python process.
    project = Path(__file__).resolve().parents[2]
    official = project / "third_party" / "DeepCAD"
    if not (official / "model" / "autoencoder.py").is_file():
        raise RuntimeError("official DeepCAD checkout is required under third_party/DeepCAD")
    loaded = sys.modules.get("cadlib.macro")
    if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(official):
        raise RuntimeError("another cadlib.macro conflicts with official DeepCAD")
    if str(official) not in sys.path:
        sys.path.insert(0, str(official))
    from third_party.DeepCAD.model.autoencoder import CADTransformer
    from third_party.DeepCAD.model.model_utils import _get_padding_mask, _get_visibility_mask
    return CADTransformer, _get_padding_mask, _get_visibility_mask


class DeepCADContinuation(nn.Module):
    def __init__(self, config: DeepCADConfig = DeepCADConfig()):
        super().__init__()
        self.config = config
        transformer, self._padding, self._visibility = _official_transformer()
        cfg = SimpleNamespace(args_dim=256, n_args=16, n_commands=6,
            n_layers=config.encoder_layers, n_layers_decode=config.decoder_layers,
            n_heads=config.heads, dim_feedforward=config.feedforward,
            d_model=config.width, dropout=config.dropout, dim_z=config.latent_width,
            use_group_emb=True, max_num_groups=config.max_groups,
            max_total_len=config.max_length)
        self.autoencoder = transformer(cfg)
        # Both variants own independent DeepCAD weights. Legacy exists only
        # for explicit compatibility with checkpoints predating this field.
        if config.point_encoder_variant == "official_pc2cad":
            self.point_encoder = OfficialPC2CADEncoder(config.latent_width)
        elif config.point_encoder_variant == "legacy_transcad":
            self.point_encoder = PointNetPlusPlus(d_model=config.latent_width)
        else:
            raise ValueError("point_encoder_variant must be official_pc2cad or legacy_transcad")
        self.spatial_embedding = nn.Linear(6, config.latent_width)
        self.task_embedding = nn.Embedding(config.task_vocab_size, config.latent_width, padding_idx=0)
        self.latent_regressor = nn.Sequential(nn.Linear(config.latent_width * 3, 512),
            nn.ReLU(), nn.Linear(512, config.latent_width), nn.Tanh())
        self.register_buffer("argument_mask", torch.tensor(ARGUMENT_MASK.copy()))
        self.phase = "autoencoder"
        self.set_phase(self.phase)

    def set_phase(self, phase: str):
        if phase not in ("autoencoder", "point_regression"):
            raise ValueError("phase must be autoencoder or point_regression")
        self.phase = phase
        for parameter in self.autoencoder.parameters():
            parameter.requires_grad_(phase == "autoencoder")
        for module in (self.point_encoder, self.spatial_embedding, self.task_embedding, self.latent_regressor):
            for parameter in module.parameters():
                parameter.requires_grad_(phase == "point_regression")
        if phase == "point_regression":
            self.autoencoder.eval()
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.phase == "point_regression":
            self.autoencoder.eval()
        return self

    def encode_cad(self, commands, parameters):
        return self.autoencoder(commands, parameters, encode_mode=True)[:, 0]

    def point_latent(self, current_points, goal_points, task_tokens=None):
        current = self.point_encoder.global_embedding(current_points)
        goal = self.point_encoder.global_embedding(goal_points)
        current_center = current_points[..., :3].mean(1)
        goal_center = goal_points[..., :3].mean(1)
        current = current + self.spatial_embedding(torch.cat((current_center - goal_center, goal_center), -1))
        if task_tokens is None:
            hint = torch.zeros_like(current)
        else:
            valid = (task_tokens != 0).unsqueeze(-1)
            hint = (self.task_embedding(task_tokens) * valid).sum(1) / valid.sum(1).clamp_min(1)
        return self.latent_regressor(torch.cat((current, goal, hint), -1))

    def reconstruction_loss(self, commands, parameters):
        output = self.autoencoder(commands, parameters)
        # Exactly upstream CADLoss masking, including its extended EOS mask.
        visibility = self._visibility(commands, seq_dim=-1)
        # Upstream's overlapping in-place add is rejected by modern PyTorch.
        # Preserve its exact three-position extension using a separate tensor.
        base = self._padding(commands, seq_dim=-1)
        positions = base.clone()
        positions[:, 3:] = (base[:, 3:] + base[:, :-3]).clamp(max=1)
        positions = positions.bool() & visibility[:, None]
        active = self.argument_mask[commands]
        if not positions.any() or not active.any():
            raise ValueError("empty native CAD training sequence")
        command_loss = F.cross_entropy(output["command_logits"][positions], commands[positions])
        parameter_loss = F.cross_entropy(output["args_logits"][active], parameters[active] + 1)
        return {"loss": self.config.command_weight * command_loss + self.config.parameter_weight * parameter_loss,
                "command_loss": command_loss, "parameter_loss": parameter_loss}

    def loss(self, commands, parameters, current_points=None, goal_points=None, *, task_tokens=None):
        if self.phase == "autoencoder":
            return self.reconstruction_loss(commands, parameters)
        if current_points is None or goal_points is None:
            raise ValueError("point regression needs current and goal observations")
        with torch.no_grad():
            target = self.encode_cad(commands, parameters)
        prediction = self.point_latent(current_points, goal_points, task_tokens)
        loss = F.mse_loss(prediction, target)
        return {"loss": loss, "latent_mse": loss}

    @torch.no_grad()
    def sample(self, current_points, goal_points, *, task_tokens=None):
        latent = self.point_latent(current_points, goal_points, task_tokens)
        output = self.autoencoder(None, None, z=latent[:, None], return_tgt=False)
        commands = output["command_logits"].argmax(-1)
        parameters = output["args_logits"].argmax(-1) - 1
        parameters = parameters.masked_fill(~self.argument_mask[commands], -1)
        # Do not add EOS, replace invalid active -1, or constrain Boolean/plane.
        return {"commands": commands, "parameters": parameters,
                "condition_embedding": latent}
