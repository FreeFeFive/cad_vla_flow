"""ReACT core with an explicitly documented DeepCAD continuation adapter.

Paper defaults: modified DGCNN k=60; width 256; 8 command fusion layers
(cross-attention from layer 2); 2 scaffold CA blocks; 4 causal trajectory
layers. The point backbone's unspecified channels and head counts are recorded
in SPECIFICATION.md. No Ours encoder, feature cache, or residual Flow is used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Mapping, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ReACTConfig:
    width: int = 256
    point_channels: int = 6
    point_neighbors: int = 60
    edge_channels: tuple[int, ...] = (64, 64, 128, 256)
    fusion_layers: int = 8
    cross_attention_from: int = 2  # One-based, as in the paper.
    scaffold_layers: int = 2
    trajectory_layers: int = 4
    heads: int = 8
    ffn_multiplier: int = 4
    dropout: float = 0.1
    max_sequence: int = 256
    command_count: int = 6
    parameter_slots: int = 2  # Native px/py path; continuation() selects 16.
    parameter_bins: int = 256
    label_smoothing: float = 0.1
    knn_chunk_size: int = 512
    point_count: int = 4096  # Paper's input sampling count; smoke can reduce it.
    use_current_state: bool = False
    task_vocab_size: int = 31
    task_max_tokens: int = 24

    @classmethod
    def continuation(cls, **overrides):
        """Explicit DeepCAD command+16-field continuation representation."""
        return cls(**({"parameter_slots": 16, "use_current_state": True} | overrides))

    def __post_init__(self):
        if self.width % self.heads or self.width < self.heads:
            raise ValueError("width must be divisible by heads")
        if self.parameter_bins != 256:
            raise ValueError("ReACT uses 8-bit (256-bin) parameters")
        if min(self.fusion_layers, self.scaffold_layers, self.trajectory_layers,
               self.parameter_slots, self.max_sequence, self.point_neighbors) < 1:
            raise ValueError("layer counts, slots, context length and k must be positive")
        if not 1 <= self.cross_attention_from <= self.fusion_layers:
            raise ValueError("cross_attention_from must index a fusion layer")
        if self.point_channels not in (3, 6):
            raise ValueError("point_channels must be xyz or xyz+normal")


def _gather_neighbors(features: Tensor, indices: Tensor) -> Tensor:
    batch = torch.arange(features.shape[0], device=features.device)[:, None, None]
    return features[batch, indices]


def _knn(features: Tensor, k: int, chunk_size: int) -> Tensor:
    # Neighbor selection is discrete; gradients run through gathered features.
    with torch.no_grad():
        return torch.cat([
            torch.cdist(chunk, features).topk(min(k, features.shape[1]), largest=False).indices
            for chunk in features.split(chunk_size, dim=1)
        ], dim=1)


class EdgeConvolution(nn.Module):
    def __init__(self, incoming: int, outgoing: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * incoming, outgoing), nn.LayerNorm(outgoing),
                                 nn.LeakyReLU(0.2), nn.Linear(outgoing, outgoing),
                                 nn.LayerNorm(outgoing), nn.LeakyReLU(0.2))

    def forward(self, x: Tensor, neighbors: int, chunk_size: int) -> Tensor:
        indices = _knn(x, neighbors, chunk_size)
        adjacent = _gather_neighbors(x, indices)
        central = x[:, :, None].expand_as(adjacent)
        return self.mlp(torch.cat((central, adjacent - central), dim=-1)).amax(2)


class DGCNNEncoder(nn.Module):
    """Dynamic feature-space EdgeConv, retaining per-input-point features."""
    def __init__(self, config: ReACTConfig):
        super().__init__()
        self.config = config
        channels = (config.point_channels,) + config.edge_channels
        self.edges = nn.ModuleList(EdgeConvolution(a, b) for a, b in zip(channels, channels[1:]))
        self.project = nn.Sequential(nn.Linear(sum(config.edge_channels), config.width),
                                     nn.LayerNorm(config.width), nn.LeakyReLU(0.2))

    def forward(self, points: Tensor) -> Tensor:
        if points.ndim != 3 or not points.shape[1] or points.shape[-1] != self.config.point_channels:
            raise ValueError(f"points must be nonempty [B,N,{self.config.point_channels}]")
        if not torch.isfinite(points).all():
            raise ValueError("point input contains nonfinite coordinates/features")
        features, outputs = points, []
        for edge in self.edges:
            features = edge(features, self.config.point_neighbors, self.config.knn_chunk_size)
            outputs.append(features)
        return self.project(torch.cat(outputs, dim=-1))


class CausalBlock(nn.Module):
    def __init__(self, config: ReACTConfig, cross: bool = False):
        super().__init__()
        width = config.width
        self.norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, config.heads, config.dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(width) if cross else None
        self.cross_attention = (nn.MultiheadAttention(width, config.heads, config.dropout, batch_first=True)
                                if cross else None)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * config.ffn_multiplier),
                                nn.GELU(), nn.Dropout(config.dropout),
                                nn.Linear(width * config.ffn_multiplier, width), nn.Dropout(config.dropout))

    def forward(self, x: Tensor, padding: Tensor, memory: Tensor | None = None) -> Tensor:
        causal = torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool).triu(1)
        safe_padding = padding.clone()
        safe_padding[:, 0] = False
        normalized = self.norm(x)
        x = x + self.self_attention(normalized, normalized, normalized,
                                    attn_mask=causal, key_padding_mask=safe_padding, need_weights=False)[0]
        if self.cross_attention is not None:
            if memory is None:
                raise ValueError("point-command fusion needs point features")
            x = x + self.cross_attention(self.cross_norm(x), memory, memory, need_weights=False)[0]
        return (x + self.ff(x)).masked_fill(padding[..., None], 0)


class ScaffoldAttention(nn.Module):
    def __init__(self, config: ReACTConfig):
        super().__init__()
        self.null = nn.Parameter(torch.zeros(1, 1, config.width))
        self.norms = nn.ModuleList(nn.LayerNorm(config.width) for _ in range(config.scaffold_layers))
        self.attention = nn.ModuleList(nn.MultiheadAttention(config.width, config.heads, config.dropout,
                                                            batch_first=True)
                                       for _ in range(config.scaffold_layers))
        self.ffs = nn.ModuleList(nn.Sequential(nn.LayerNorm(config.width),
                                              nn.Linear(config.width, config.width * config.ffn_multiplier),
                                              nn.GELU(), nn.Linear(config.width * config.ffn_multiplier,
                                                                   config.width))
                                 for _ in range(config.scaffold_layers))

    def forward(self, points: Tensor, scaffold: Tensor) -> Tensor:
        if scaffold.shape != points.shape[:2]:
            raise ValueError("scaffold mask must align with encoded goal points")
        present = scaffold.any(-1)
        # Null key keeps an empty initial scaffold finite; its output is zeroed.
        memory = torch.cat((self.null.expand(points.shape[0], -1, -1), points), dim=1)
        padding = torch.cat((present[:, None], ~scaffold.bool()), dim=1)
        x = points
        for norm, attention, ff in zip(self.norms, self.attention, self.ffs):
            x = x + attention(norm(x), memory, memory, key_padding_mask=padding, need_weights=False)[0]
            x = x + ff(x)
        return x.amax(1) * present[:, None]


class ReACTModel(nn.Module):
    def __init__(self, config: ReACTConfig = ReACTConfig()):
        super().__init__()
        self.config = config
        width = config.width
        self.point_encoder = DGCNNEncoder(config)
        self.command_embedding = nn.Embedding(config.command_count + 1, width)
        self.parameter_embeddings = nn.ModuleList(nn.Embedding(257, width, padding_idx=0)
                                                   for _ in range(config.parameter_slots))
        self.position = nn.Embedding(config.max_sequence, width)
        self.modality = nn.Embedding(3, width)
        self.fusion = nn.ModuleList(CausalBlock(config, cross=i + 1 >= config.cross_attention_from)
                                    for i in range(config.fusion_layers))
        self.scaffold_attention = ScaffoldAttention(config)
        self.state_projection = nn.Linear(2 * width, width)
        self.current_projection = nn.Linear(width, width)  # Continuation adapter.
        self.task_embedding = nn.Embedding(config.task_vocab_size, width, padding_idx=0)
        self.rtg_embedding = nn.Linear(1, width)
        self.trajectory = nn.ModuleList(CausalBlock(config) for _ in range(config.trajectory_layers))
        self.output_norm = nn.LayerNorm(width)
        self.command_head = nn.Linear(width, config.command_count)
        self.parameter_heads = nn.ModuleList(nn.Linear(width, 256) for _ in range(config.parameter_slots))

    def encode_points(self, current_points: Tensor, goal_points: Tensor) -> dict[str, Tensor]:
        goal = self.point_encoder(goal_points)
        current = (self.point_encoder(current_points).amax(1) if self.config.use_current_state
                   else goal.new_zeros(goal.shape[0], self.config.width))
        return {"goal": goal, "current": current}

    def _embed_actions(self, commands: Tensor, parameters: Tensor) -> Tensor:
        if commands.ndim != 2 or parameters.shape != (*commands.shape, self.config.parameter_slots):
            raise ValueError("commands [B,T] and parameters [B,T,slots] required")
        if ((commands < 0) | (commands >= self.config.command_count)).any():
            raise ValueError("command index out of vocabulary; padding uses padding_mask")
        if ((parameters < -1) | (parameters > 255)).any():
            raise ValueError("parameters must be 8-bit or -1 for inactive slots")
        result = self.command_embedding(commands.long())
        for slot, embedding in enumerate(self.parameter_embeddings):
            result = result + embedding(parameters[..., slot].long() + 1)
        return result

    def forward(self, current_points: Tensor, goal_points: Tensor, commands: Tensor,
                parameters: Tensor, returns_to_go: Tensor, scaffold_masks: Tensor,
                padding_mask: Tensor | None = None, *,
                encoded_points: Mapping[str, Tensor] | None = None,
                task_tokens: Tensor | None = None) -> dict[str, Tensor]:
        """Predict a_t at state_t, before observing a_t or any future action.

        ``scaffold_masks[:,t]`` must contain only LBPs from actions strictly
        before t. Use geometry.scaffold_before_actions on offline loop masks.
        Padding mask is True for padded positions. No GT parent/code inputs.
        """
        batch, time = commands.shape
        if not 0 < time <= self.config.max_sequence:
            raise ValueError("sequence length is outside configured context")
        if returns_to_go.shape != commands.shape or not torch.isfinite(returns_to_go).all():
            raise ValueError("returns_to_go must be finite [B,T]")
        if scaffold_masks.shape != (batch, time, goal_points.shape[1]):
            raise ValueError("scaffold_masks must be [B,T,number_of_goal_points]")
        if padding_mask is None:
            padding_mask = torch.zeros_like(commands, dtype=torch.bool)
        if padding_mask.shape != commands.shape:
            raise ValueError("padding_mask must be [B,T]")
        encoded = self.encode_points(current_points, goal_points) if encoded_points is None else encoded_points
        action = self._embed_actions(commands, parameters).masked_fill(padding_mask[..., None], 0)
        bos_ids = torch.full((batch, 1), self.config.command_count, device=commands.device, dtype=torch.long)
        shifted = torch.cat((self.command_embedding(bos_ids), action[:, :-1]), dim=1)
        position = self.position(torch.arange(time, device=commands.device))[None]
        fusion = shifted + position
        for layer in self.fusion:
            fusion = layer(fusion, padding_mask, encoded["goal"])
        scaffold = torch.stack([self.scaffold_attention(encoded["goal"], scaffold_masks[:, t])
                                for t in range(time)], dim=1)
        state = self.state_projection(torch.cat((fusion, scaffold), dim=-1))
        if self.config.use_current_state:
            state = state + self.current_projection(encoded["current"])[:, None]
        if task_tokens is not None:
            if (task_tokens.ndim != 2 or task_tokens.shape[0] != batch
                    or task_tokens.shape[1] > self.config.task_max_tokens
                    or ((task_tokens < 0) | (task_tokens >= self.config.task_vocab_size)).any()):
                raise ValueError("task_tokens must be [B,<=24] within the configured task vocabulary")
            task_mask = task_tokens != 0
            task = (self.task_embedding(task_tokens.long()) * task_mask[..., None]).sum(1)
            task = task / task_mask.sum(1, keepdim=True).clamp_min(1)
            state = state + task[:, None]
        rtg = self.rtg_embedding(returns_to_go[..., None].to(state.dtype))
        # The action being supervised appears after the state used to predict
        # it, so teacher-forced actions cannot leak through a residual path.
        triplets = torch.stack((rtg, state, action), dim=2)
        triplets = triplets + position[:, :, None] + self.modality.weight[None, None]
        sequence = triplets.reshape(batch, 3 * time, self.config.width)
        padding = padding_mask[..., None].expand(-1, -1, 3).reshape(batch, 3 * time)
        for layer in self.trajectory:
            sequence = layer(sequence, padding)
        hidden = self.output_norm(sequence.reshape(batch, time, 3, self.config.width)[:, :, 1])
        return {"command_logits": self.command_head(hidden),
                "parameter_logits": torch.stack([head(hidden) for head in self.parameter_heads], dim=2),
                "condition_embedding": hidden, "state_embedding": state,
                "scaffold_embedding": scaffold}

    def loss(self, output: Mapping[str, Tensor], commands: Tensor, parameters: Tensor,
             parameter_mask: Tensor | None = None, padding_mask: Tensor | None = None) -> dict[str, Tensor]:
        if padding_mask is None:
            padding_mask = torch.zeros_like(commands, dtype=torch.bool)
        valid = ~padding_mask
        if parameter_mask is None:
            parameter_mask = parameters >= 0
        active = parameter_mask.bool() & valid[..., None] & (parameters >= 0)
        command_loss = (F.cross_entropy(output["command_logits"][valid], commands[valid],
                                       label_smoothing=self.config.label_smoothing) if valid.any()
                        else output["command_logits"].sum() * 0)
        parameter_loss = (F.cross_entropy(output["parameter_logits"][active], parameters[active],
                                         label_smoothing=self.config.label_smoothing) if active.any()
                          else output["parameter_logits"].sum() * 0)
        return {"loss": command_loss + parameter_loss, "command_loss": command_loss,
                "parameter_loss": parameter_loss, "active_parameters": active.sum()}

    @torch.no_grad()
    def generate(self, current_points: Tensor, goal_points: Tensor, *, initial_return: Tensor,
                 initial_scaffold: Tensor | None = None, max_new_tokens: int = 64,
                 stop_command_ids: Sequence[int] = (3,),
                 feedback_fn: Callable[[Tensor, Tensor], Mapping[str, Tensor]] | None = None,
                 diagnostic_static_scaffold: bool = False,
                 history_commands: Tensor | None = None, history_parameters: Tensor | None = None,
                 history_returns: Tensor | None = None,
                 history_scaffolds: Tensor | None = None,
                 task_tokens: Tensor | None = None,
                 parameter_mask_by_command: Tensor | None = None) -> dict[str, Tensor | dict]:
        """Free greedy generation, with predicted-geometry feedback at each step.

        feedback_fn sees only generated/prefix commands and parameters and must
        return ``reward[B]`` and ``lbp_mask[B,N]`` (zero for non-loop steps).
        It may use the known task target, never GT future actions/states. The
        codec is responsible for interpreting predicted sketch/EXT geometry.
        The default stop id 3 is DeepCAD EOS; callers may also stop at EXT.
        """
        if self.training:
            raise ValueError("call eval() before free generation")
        if feedback_fn is None and not diagnostic_static_scaffold:
            raise ValueError("free ReACT decoding requires predicted-geometry feedback; static mode is diagnostic")
        if max_new_tokens < 1 or not stop_command_ids:
            raise ValueError("positive token budget and explicit stop commands required")
        if any(command < 0 or command >= self.config.command_count for command in stop_command_ids):
            raise ValueError("stop commands must be in the command vocabulary")
        batch, count = goal_points.shape[:2]
        device = goal_points.device
        if initial_return.shape != (batch,) or not torch.isfinite(initial_return).all():
            raise ValueError("initial_return must be explicit finite [B]")
        if initial_scaffold is None:
            initial_scaffold = torch.zeros(batch, count, dtype=torch.bool, device=device)
        scaffold = initial_scaffold.bool().clone()
        if scaffold.shape != (batch, count):
            raise ValueError("initial_scaffold must be [B,N]")
        if (parameter_mask_by_command is not None and parameter_mask_by_command.shape
                != (self.config.command_count, self.config.parameter_slots)):
            raise ValueError("parameter_mask_by_command must be [command_count,parameter_slots]")
        if history_commands is None:
            if any(x is not None for x in (history_parameters, history_returns, history_scaffolds)):
                raise ValueError("history requires commands, parameters, returns and exclusive scaffolds together")
            commands = torch.empty(batch, 0, dtype=torch.long, device=device)
            parameters = torch.empty(batch, 0, self.config.parameter_slots, dtype=torch.long, device=device)
            returns = initial_return[:, None][:, :0]
            scaffolds = scaffold[:, None][:, :0]
        else:
            if any(x is None for x in (history_parameters, history_returns, history_scaffolds)):
                raise ValueError("history requires commands, parameters, returns and exclusive scaffolds together")
            commands, parameters = history_commands.clone(), history_parameters.clone()
            returns, scaffolds = history_returns.clone(), history_scaffolds.clone()
        prefix = commands.shape[1]
        if prefix + max_new_tokens > self.config.max_sequence:
            raise ValueError("prefix plus generation budget exceeds model context")
        encoded = self.encode_points(current_points, goal_points)
        remaining = initial_return.clone()
        stopped = torch.zeros(batch, dtype=torch.bool, device=device)
        lengths = torch.zeros(batch, dtype=torch.long, device=device)
        last_condition = goal_points.new_zeros(batch, self.config.width)
        generated, generated_params = [], []
        feedback_calls = 0
        for _ in range(max_new_tokens):
            dummy = torch.zeros(batch, 1, dtype=torch.long, device=device)
            dummy_params = torch.full((batch, 1, self.config.parameter_slots), -1, dtype=torch.long, device=device)
            commands = torch.cat((commands, dummy), dim=1)
            parameters = torch.cat((parameters, dummy_params), dim=1)
            returns = torch.cat((returns, remaining[:, None]), dim=1)
            scaffolds = torch.cat((scaffolds, scaffold[:, None]), dim=1)
            output = self(current_points, goal_points, commands, parameters, returns, scaffolds,
                          encoded_points=encoded, task_tokens=task_tokens)
            command = output["command_logits"][:, -1].argmax(-1)
            parameter = output["parameter_logits"][:, -1].argmax(-1)
            if parameter_mask_by_command is not None:
                parameter = parameter.masked_fill(~parameter_mask_by_command[command].bool(), -1)
            command = torch.where(stopped, torch.full_like(command, stop_command_ids[0]), command)
            parameter = parameter.masked_fill(stopped[:, None], -1)
            commands[:, -1], parameters[:, -1] = command, parameter
            generated.append(command)
            generated_params.append(parameter)
            lengths += ~stopped
            last_condition = torch.where(stopped[:, None], last_condition,
                                         output["condition_embedding"][:, -1])
            if feedback_fn is not None:
                feedback = feedback_fn(commands.clone(), parameters.clone())
                lbp, reward = feedback["lbp_mask"], feedback["reward"]
                if lbp.shape != scaffold.shape or reward.shape != remaining.shape or not torch.isfinite(reward).all():
                    raise ValueError("feedback must return finite reward[B] and lbp_mask[B,N]")
                scaffold |= lbp.bool() & (~stopped[:, None])
                remaining = remaining - reward * (~stopped)
                feedback_calls += 1
            stop = torch.zeros_like(stopped)
            for stop_id in stop_command_ids:
                stop |= command == stop_id
            stopped |= stop
            if stopped.all():
                break
        return {"commands": torch.stack(generated, dim=1),
                "parameters": torch.stack(generated_params, dim=1), "lengths": lengths,
                "condition_embedding": last_condition, "scaffold_mask": scaffold,
                "remaining_return": remaining,
                "metadata": {"config": asdict(self.config), "decode": "greedy_free",
                             "feedback_calls": feedback_calls,
                             "diagnostic_static_scaffold": diagnostic_static_scaffold}}

    def sample(self, current_points: Tensor, goal_points: Tensor, **kwargs):
        """Alias for the public greedy free-generation interface."""
        return self.generate(current_points, goal_points, **kwargs)
