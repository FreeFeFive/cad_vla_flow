"""CDDM-PC: command diffusion followed by command-conditioned parameter diffusion.

The native denoising mechanisms follow Pan et al., arXiv:2605.05031.
The two-cloud continuation condition is a task adaptation; see SPECIFICATION.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping

import torch
from torch import nn

from .diffusion import DiscreteChain, base_kernel, late_schedule, layoutdiffusion_type_schedule
from ..native_codec import RepresentationError


# Official DeepCAD order: L,A,C,EOS,SOL,EXT; argument slots are unchanged.
COMMAND_SLOTS = ((0, 1), (0, 1, 2, 3), (0, 1, 4), (), (), tuple(range(5, 16)))
COORDINATE, DIMENSION, FLAG, BOOLEAN, EXTENT = range(5)
SLOT_KINDS = (COORDINATE, COORDINATE, DIMENSION, FLAG, DIMENSION,
              COORDINATE, COORDINATE, COORDINATE, COORDINATE, COORDINATE,
              COORDINATE, DIMENSION, DIMENSION, DIMENSION, BOOLEAN, EXTENT)
BOOLEAN_SIZES = {FLAG: 2, BOOLEAN: 4, EXTENT: 3}


@dataclass
class CDDMConfig:
    hidden_dim: int = 256
    command_layers: int = 8
    parameter_layers: int = 4
    heads: int = 8  # Unspecified by CDDM; recorded implementation choice.
    ffn_multiplier: int = 4
    dropout: float = 0.1
    diffusion_steps: int = 100
    max_commands: int = 60
    max_parameters: int = 280
    bins: int = 256
    gaussian_variance: float = 2.0
    scale_smoothness: float = 1.0
    schedule: str = "layoutdiffusion_type"
    schedule_power: float = 4.0  # Used only for the explicit power-schedule control.
    # Counts/probabilities over native values, estimated only on the training set.
    boolean_priors: dict[str, list[float]] = field(default_factory=dict)
    uniform_parameter_kernel: bool = False  # Mechanism ablation only.
    task_vocab_size: int = 31  # Shared continuation-task hint, 0=padding.


@dataclass
class PackedParameters:
    values: torch.Tensor
    mask: torch.Tensor
    command_indices: torch.Tensor
    slots: torch.Tensor
    kinds: torch.Tensor


class ParameterCapacityError(ValueError):
    """A valid command tensor requires more parameter tokens than configured."""

    def __init__(self, effective_parameter_count, capacity):
        self.effective_parameter_count = int(effective_parameter_count)
        self.capacity = int(capacity)
        super().__init__(f"effective parameter count {self.effective_parameter_count} exceeds {self.capacity}")


def pack_parameters(commands, parameters=None, *, max_parameters=280):
    """Flatten effective slots only; SOL/EOS have no diffusion tokens.

    Parameters are [B,L,16], inactive slots -1. Masks depend on commands,
    not on parameter contents, so invalid active labels fail loudly.
    """
    if commands.ndim != 2 or ((commands < 0) | (commands > 5)).any():
        raise ValueError("commands must have shape [B,L] with IDs 0..5")
    if parameters is not None and parameters.shape != (*commands.shape, 16):
        raise ValueError("parameters must have shape [B,L,16]")
    locations = []
    for row in commands.tolist():
        locations.append([(i, slot) for i, command in enumerate(row)
                          for slot in COMMAND_SLOTS[command]])
    width = max(1, max(map(len, locations), default=0))
    if width > max_parameters:
        raise ParameterCapacityError(width, max_parameters)
    device, batch = commands.device, commands.shape[0]
    values = torch.zeros(batch, width, dtype=torch.long, device=device)
    mask = torch.zeros(batch, width, dtype=torch.bool, device=device)
    indices = torch.zeros_like(values)
    slots = torch.zeros_like(values)
    for b, row in enumerate(locations):
        if row:
            ij = torch.tensor(row, device=device)
            indices[b, :len(row)], slots[b, :len(row)] = ij.unbind(-1)
            mask[b, :len(row)] = True
            if parameters is not None:
                values[b, :len(row)] = parameters[b, ij[:, 0], ij[:, 1]]
    kinds = torch.tensor(SLOT_KINDS, device=device)[slots]
    return PackedParameters(values, mask, indices, slots, kinds)


def unpack_parameters(packed, values, command_count):
    result = torch.full((values.shape[0], command_count, 16), -1,
                        dtype=torch.long, device=values.device)
    for b in range(values.shape[0]):
        active = packed.mask[b]
        result[b, packed.command_indices[b, active], packed.slots[b, active]] = values[b, active]
    return result


def local_attention_mask(command_indices):
    """True means forbidden: distinct command INSTANCES cannot interact locally."""
    return command_indices[:, :, None] != command_indices[:, None, :]


class PointNetCondition(nn.Module):
    """Separate current/goal PointNet branches with global max pooling.

    Both point clouds must use the same task coordinate frame. No per-cloud
    recentering or inference-time target-label information is used.
    """
    def __init__(self, width):
        super().__init__()
        self.pointnet = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128),
                                      nn.ReLU(), nn.Linear(128, width))
        self.source_embedding = nn.Embedding(2, width)
        self.fuse = nn.Sequential(nn.Linear(width * 2, width), nn.ReLU(), nn.Linear(width, width))

    def forward(self, current, goal):
        for cloud in (current, goal):
            if cloud.ndim != 3 or cloud.shape[-1] < 3 or cloud.shape[1] < 1:
                raise ValueError("point clouds must have shape [B,N,>=3], N>0")
            if not torch.isfinite(cloud[..., :3]).all():
                raise ValueError("point clouds must be finite")
        features = [self.pointnet(cloud[..., :3]).amax(1) for cloud in (current, goal)]
        tokens = torch.stack(features, 1) + self.source_embedding.weight[None]
        embedding = self.fuse(torch.cat(features, -1))
        return tokens, embedding


class Stylization(nn.Module):
    """LayerNorm(x)*(1+scale(t))+shift(t), CDDM Eq.12."""
    def __init__(self, width, steps):
        super().__init__()
        self.width, self.steps = width, steps
        self.norm = nn.LayerNorm(width)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, value, time):
        half = self.width // 2
        frequencies = torch.exp(torch.arange(half, device=value.device) * (-math.log(10000) / max(1, half - 1)))
        angles = time[:, None].float() * frequencies[None]
        encoded = torch.cat((angles.sin(), angles.cos()), -1)
        if encoded.shape[-1] != self.width:
            encoded = torch.nn.functional.pad(encoded, (0, self.width - encoded.shape[-1]))
        scale, shift = self.time(encoded).chunk(2, -1)
        return self.norm(value) * (1 + scale[:, None]) + shift[:, None]


class DenoisingBlock(nn.Module):
    def __init__(self, config, *, local=False):
        super().__init__()
        width = config.hidden_dim
        self.heads = config.heads
        self.global_attention = nn.MultiheadAttention(width, config.heads, dropout=config.dropout, batch_first=True)
        self.local_attention = (nn.MultiheadAttention(width, config.heads, dropout=config.dropout, batch_first=True)
                                if local else None)
        self.cross_attention = nn.MultiheadAttention(width, config.heads, dropout=config.dropout, batch_first=True)
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(4)])
        self.feedforward = nn.Sequential(nn.Linear(width, width * config.ffn_multiplier), nn.GELU(),
                                         nn.Dropout(config.dropout), nn.Linear(width * config.ffn_multiplier, width))
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x, condition, *, padding=None, command_indices=None, condition_padding=None):
        # Empty parameter sequences carry one dummy, ignored by all losses.
        safe_padding = padding.clone() if padding is not None else None
        if safe_padding is not None:
            safe_padding[safe_padding.all(-1), 0] = False
        z = self.norms[0](x)
        x = x + self.drop(self.global_attention(z, z, z, key_padding_mask=safe_padding, need_weights=False)[0])
        if self.local_attention is not None:
            mask = local_attention_mask(command_indices)
            if safe_padding is not None:
                # Padding queries attend their own dummy, preventing all-masked
                # softmax; padding keys cannot affect active queries.
                mask = mask | safe_padding[:, None, :]
                diagonal = torch.arange(x.shape[1], device=x.device)
                mask[:, diagonal, diagonal] = False
            z = self.norms[1](x)
            x = x + self.drop(self.local_attention(z, z, z, attn_mask=mask.repeat_interleave(self.heads, 0),
                                                   need_weights=False)[0])
        z = self.norms[2](x)
        if condition_padding is not None:
            condition_padding = condition_padding.clone()
            condition_padding[condition_padding.all(-1), 0] = False
        x = x + self.drop(self.cross_attention(z, condition, condition,
                                               key_padding_mask=condition_padding, need_weights=False)[0])
        return x + self.drop(self.feedforward(self.norms[3](x)))


class CascadedDiscreteDiffusion(nn.Module):
    def __init__(self, config: CDDMConfig | None = None):
        super().__init__()
        self.config = config or CDDMConfig()
        c = self.config
        if c.bins != 256:
            raise ValueError("native CDDM parameters use 256 bins")
        if c.hidden_dim % c.heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if c.schedule == "layoutdiffusion_type":
            alpha, gamma = layoutdiffusion_type_schedule(c.diffusion_steps)
            # Eq.5 has a_t*I+b_t*1+c_t*absorb. Our generic Eq.6 wrapper
            # factors out (1-c_t), hence a_t/(1-c_t) inside its base kernel.
            command_alpha = (alpha / (1 - gamma)).clamp(0, 1)
        elif c.schedule == "power_control":
            alpha, gamma = late_schedule(c.diffusion_steps, c.schedule_power)
            command_alpha = alpha
        else:
            raise ValueError("unknown diffusion schedule")
        self.command_chain = DiscreteChain(base_kernel("uniform", 6), command_alpha, gamma)
        chains = [DiscreteChain(base_kernel(kind, variance=c.gaussian_variance,
                                            smoothness=c.scale_smoothness), alpha, gamma)
                  for kind in ("coordinate", "dimension")]
        for kind in (FLAG, BOOLEAN, EXTENT):
            count = BOOLEAN_SIZES[kind]
            counts = torch.as_tensor(c.boolean_priors.get(str(kind), [1.] * count), dtype=torch.float64)
            if counts.shape != (count,) or counts.sum() <= 0 or (counts < 0).any():
                raise ValueError(f"invalid train-only prior for parameter kind {kind}")
            prior = torch.zeros(256, dtype=torch.float64)
            prior[:count] = counts / counts.sum()
            # Boolean priors may contain zero-frequency valid categories.
            valid = torch.arange(256) < count
            chains.append(DiscreteChain(base_kernel("boolean", prior=prior), alpha, gamma, valid=valid))
        if c.uniform_parameter_kernel:
            # Explicit ablation, never the default CDDM mechanism.
            chains[:2] = [DiscreteChain(base_kernel("uniform", 256), alpha, gamma) for _ in range(2)]
        self.parameter_chains = nn.ModuleList(chains)
        width = c.hidden_dim
        self.condition = PointNetCondition(width)
        self.task_embedding = nn.Embedding(c.task_vocab_size, width, padding_idx=0)
        self.command_embedding = nn.Embedding(7, width)
        self.command_positions = nn.Embedding(c.max_commands, width)
        self.command_stylization = Stylization(width, c.diffusion_steps)
        self.command_blocks = nn.ModuleList([DenoisingBlock(c) for _ in range(c.command_layers)])
        self.command_head = nn.Linear(width, 6)
        self.parameter_embedding = nn.Embedding(257, width)
        self.slot_embedding = nn.Embedding(16, width)
        self.parameter_positions = nn.Embedding(c.max_parameters, width)
        self.parameter_stylization = Stylization(width, c.diffusion_steps)
        self.parameter_blocks = nn.ModuleList([DenoisingBlock(c, local=True) for _ in range(c.parameter_layers)])
        self.parameter_head = nn.Linear(width, 256)

    @staticmethod
    def estimate_boolean_priors(commands, parameters):
        """Return counts to place in CDDMConfig, using training examples only."""
        packed = pack_parameters(commands, parameters, max_parameters=commands.shape[1] * 16)
        counts = {}
        for kind, size in BOOLEAN_SIZES.items():
            selected = packed.mask & (packed.kinds == kind)
            values = packed.values[selected]
            if ((values < 0) | (values >= size)).any():
                raise ValueError("invalid native boolean training value")
            observed = torch.bincount(values, minlength=size).double()
            # A kind absent from training cannot yield an empirical prior.
            # Uniform fallback is explicit for this empty-kind case only.
            counts[str(kind)] = (observed if observed.sum() else torch.ones(size)).tolist()
        return counts

    def encode_condition(self, current_points, goal_points, task_tokens=None):
        tokens, embedding = self.condition(current_points, goal_points)
        if task_tokens is not None:
            if task_tokens.ndim != 2 or task_tokens.shape[0] != current_points.shape[0]:
                raise ValueError("task_tokens must have shape [B,T]")
            active = task_tokens != 0
            language = (self.task_embedding(task_tokens) * active[..., None]).sum(1)
            language = language / active.sum(1).clamp_min(1)[:, None]
            tokens = tokens + language[:, None]
            embedding = embedding + language
        return tokens, embedding

    def command_logits(self, noisy, time, condition_tokens):
        positions = torch.arange(noisy.shape[1], device=noisy.device)
        x = self.command_embedding(noisy) + self.command_positions(positions)[None]
        x = self.command_stylization(x, time)
        for block in self.command_blocks:
            x = block(x, condition_tokens)
        return self.command_head(x), x

    def parameter_logits(self, noisy, time, commands, packed, condition_embedding):
        positions = torch.arange(noisy.shape[1], device=noisy.device)
        x = (self.parameter_embedding(noisy) + self.slot_embedding(packed.slots)
             + self.parameter_positions(positions)[None])
        x = self.parameter_stylization(x, time)
        command_features = (self.command_embedding(commands)
                            + self.command_positions(torch.arange(commands.shape[1], device=commands.device))[None])
        command_features = self.command_stylization(command_features, time)
        # Section III-C repeats each clean command once per effective argument;
        # preserve that multiplicity rather than attending to one key per type.
        command_features = command_features.gather(
            1, packed.command_indices[..., None].expand(-1, -1, command_features.shape[-1]))
        # Conditional CDDM Eq.15: command features + global PointNet condition.
        cross_condition = command_features + condition_embedding[:, None]
        for block in self.parameter_blocks:
            x = block(x, cross_condition, padding=~packed.mask, command_indices=packed.command_indices,
                      condition_padding=~packed.mask)
        logits = self.parameter_head(x)
        ids = torch.arange(256, device=logits.device)
        for kind, size in BOOLEAN_SIZES.items():
            invalid = (packed.kinds == kind)[..., None] & (ids >= size)
            logits = logits.masked_fill(invalid, -1e9)
        return logits

    def loss(self, commands, parameters, current_points, goal_points, *, times=None, generator=None, task_tokens=None):
        c = self.config
        if commands.shape[1] > c.max_commands:
            raise ValueError("command length exceeds configured maximum")
        packed = pack_parameters(commands, parameters, max_parameters=c.max_parameters)
        active = packed.values[packed.mask]
        if ((active < 0) | (active > 255)).any():
            raise ValueError("active parameters must use native 0..255 bins")
        for kind, size in BOOLEAN_SIZES.items():
            if (packed.values[packed.mask & (packed.kinds == kind)] >= size).any():
                raise ValueError("native boolean value outside its valid categories")
        batch = commands.shape[0]
        time = (torch.randint(1, c.diffusion_steps + 1, (batch,), device=commands.device, generator=generator)
                if times is None else times.to(device=commands.device))
        if time.shape != (batch,) or ((time < 1) | (time > c.diffusion_steps)).any():
            raise ValueError("times must have shape [B] and values 1..T")
        command_time = time[:, None].expand_as(commands)
        noisy_commands = self.command_chain.q_sample(commands, command_time, generator=generator)
        tokens, embedding = self.encode_condition(current_points, goal_points, task_tokens)
        command_logits, _ = self.command_logits(noisy_commands, time, tokens)
        command_loss = self.command_chain.loss(command_logits, commands, noisy_commands, command_time).mean()
        parameter_time = time[:, None].expand_as(packed.values)
        noisy_parameters = torch.zeros_like(packed.values)
        for kind, chain in enumerate(self.parameter_chains):
            selected = packed.mask & (packed.kinds == kind)
            if selected.any():
                noisy_parameters[selected] = chain.q_sample(packed.values[selected], parameter_time[selected], generator=generator)
        # Training conditions parameter diffusion on CLEAN commands (Algorithm1).
        logits = self.parameter_logits(noisy_parameters, time, commands, packed, embedding)
        parameter_losses = []
        for kind, chain in enumerate(self.parameter_chains):
            selected = packed.mask & (packed.kinds == kind)
            if selected.any():
                parameter_losses.append(chain.loss(logits[selected], packed.values[selected],
                                                   noisy_parameters[selected], parameter_time[selected]))
        parameter_loss = torch.cat(parameter_losses).mean() if parameter_losses else logits.sum() * 0
        return {"loss": command_loss + parameter_loss, "command_loss": command_loss,
                "parameter_loss": parameter_loss, "condition_embedding": embedding,
                "parameter_count": int(packed.mask.sum())}

    def forward(self, commands, parameters, current_points, goal_points, **kwargs):
        return self.loss(commands, parameters, current_points, goal_points, **kwargs)

    @torch.no_grad()
    def sample(self, current_points, goal_points, *, max_commands=None, generator=None, task_tokens=None):
        """Free two-stage sampling; no GT next action, grammar recovery, or retry."""
        c = self.config
        count = c.max_commands if max_commands is None else max_commands
        if count < 1 or count > c.max_commands:
            raise ValueError("invalid sample command length")
        batch, device = current_points.shape[0], current_points.device
        tokens, embedding = self.encode_condition(current_points, goal_points, task_tokens)
        commands = torch.full((batch, count), 6, dtype=torch.long, device=device)
        for t in range(c.diffusion_steps, 0, -1):
            time = torch.full((batch,), t, dtype=torch.long, device=device)
            logits, _ = self.command_logits(commands, time, tokens)
            commands = self.command_chain.reverse_sample(logits.softmax(-1), commands,
                                                          time[:, None].expand_as(commands), generator=generator)
        # EOS is the native padding marker. A sampled EOS terminates the sequence;
        # suffix tokens are not allowed to generate extra commands after EOS.
        raw_commands = commands.clone()
        after_eos = (commands == 3).cumsum(-1) > 0
        commands = commands.masked_fill(after_eos, 3)
        try:
            packed = pack_parameters(commands, max_parameters=c.max_parameters)
        except ParameterCapacityError as error:
            failure = RepresentationError(f"cddm_predicted_parameter_capacity:{error}")
            failure.raw_prediction = {
                "raw_commands": raw_commands, "commands": commands.clone(),
                "parameters": None, "parameter_phase_started": False,
                "effective_parameter_count": error.effective_parameter_count,
                "capacity": error.capacity,
            }
            raise failure from error
        values = torch.full_like(packed.values, 256)
        for t in range(c.diffusion_steps, 0, -1):
            time = torch.full((batch,), t, dtype=torch.long, device=device)
            logits = self.parameter_logits(values, time, commands, packed, embedding)
            for kind, chain in enumerate(self.parameter_chains):
                selected = packed.mask & (packed.kinds == kind)
                if selected.any():
                    values[selected] = chain.reverse_sample(logits[selected].softmax(-1), values[selected],
                                                            time[:, None].expand_as(values)[selected], generator=generator)
        return {"commands": commands, "parameters": unpack_parameters(packed, values, count),
                "condition_embedding": embedding}
