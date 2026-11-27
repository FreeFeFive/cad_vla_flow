"""Typed task-level MoE mapper for CAD inverse dynamics."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from cad_foundation.models.process_prior_mapper import ProcessPriorMapper
from cad_foundation.models.numerics import bounded_tensor


def _finite_tensor(value: torch.Tensor, *, clip: float | None = None) -> torch.Tensor:
    # V5 preserves non-finite values; strict checks happen at loss/step boundaries.
    return bounded_tensor(value, clip=clip)


class ResidualExpert(nn.Module):
    """Small residual MLP used as one soft MoE expert."""

    def __init__(self, hidden_dim: int, expert_ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, expert_ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expert_ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _finite_tensor(x + self.net(_finite_tensor(x)))


class SoftMoE(nn.Module):
    """Soft top-k mixture of residual MLP experts.

    This is intentionally task-level MoE: callers decide which typed hidden goes
    to which MoE group, instead of routing every latent token freely.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_experts: int,
        expert_ffn_dim: int,
        top_k: int = 2,
        dropout: float = 0.1,
        router_temperature: float = 1.0,
        use_load_balance_loss: bool = False,
        router_logit_clip: float = 30.0,
    ) -> None:
        super().__init__()
        if num_experts <= 0:
            raise ValueError("SoftMoE requires at least one expert")
        self.hidden_dim = hidden_dim
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.router_temperature = max(float(router_temperature), 1.0e-6)
        self.use_load_balance_loss = bool(use_load_balance_loss)
        self.router_logit_clip = max(float(router_logit_clip), 1.0)
        self.router = nn.Linear(hidden_dim, self.num_experts)
        self.experts = nn.ModuleList(
            [ResidualExpert(hidden_dim, expert_ffn_dim, dropout) for _ in range(self.num_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = _finite_tensor(x)
        router_logits = self.router(x)
        router_logits_fp32 = _finite_tensor(router_logits, clip=self.router_logit_clip).float()
        router_weights = torch.softmax(router_logits_fp32 / self.router_temperature, dim=-1).to(dtype=x.dtype)
        if 0 < self.top_k < self.num_experts:
            values, indices = torch.topk(router_weights, k=self.top_k, dim=-1)
            sparse_weights = torch.zeros_like(router_weights).scatter(-1, indices, values)
            router_weights = sparse_weights / sparse_weights.sum(dim=-1, keepdim=True).clamp(min=1.0e-8)

        expert_outputs = torch.stack([_finite_tensor(expert(x)) for expert in self.experts], dim=-2)
        output = _finite_tensor((expert_outputs * router_weights.unsqueeze(-1)).sum(dim=-2))

        reduce_dims = tuple(range(router_weights.ndim - 1))
        expert_usage = router_weights.mean(dim=reduce_dims) if reduce_dims else router_weights
        load_balance_loss = self.num_experts * expert_usage.float().pow(2).sum()
        usage_entropy = -(
            expert_usage.float() * expert_usage.float().clamp(min=1.0e-8).log()
        ).sum() / torch.log(torch.tensor(float(self.num_experts), device=x.device))

        # A perfectly balanced usage histogram can be healthy, but it can also be
        # the trivial result of all router logits being exactly zero.  Expose both
        # the global usage and per-row router statistics so the training monitor
        # can distinguish those cases.
        flat_router_logits = router_logits_fp32.reshape(-1, self.num_experts)
        flat_router_weights = router_weights.float().reshape(-1, self.num_experts)
        per_row_logit_std = flat_router_logits.std(dim=-1, unbiased=False)
        router_zero_logits_fraction = (
            flat_router_logits.abs().amax(dim=-1) <= 1.0e-12
        ).float().mean()
        router_exact_uniform_fraction = (per_row_logit_std <= 1.0e-8).float().mean()
        router_weight_entropy = -(
            flat_router_weights.clamp(min=1.0e-8)
            * flat_router_weights.clamp(min=1.0e-8).log()
        ).sum(dim=-1).mean() / torch.log(
            torch.tensor(float(self.num_experts), device=x.device)
        )
        debug = {
            "router_logits": router_logits_fp32,
            "router_weights": router_weights,
            "expert_usage": expert_usage,
            "load_balance_loss": load_balance_loss if self.use_load_balance_loss else load_balance_loss.detach(),
            "usage_entropy": usage_entropy,
            "max_usage": expert_usage.max(),
            "router_logits_std": flat_router_logits.std(unbiased=False),
            "router_zero_logits_fraction": router_zero_logits_fraction,
            "router_exact_uniform_fraction": router_exact_uniform_fraction,
            "router_weight_entropy": router_weight_entropy,
        }
        return output, debug


class ContextSoftMoE(nn.Module):
    """Condition a typed hidden with task context, then apply SoftMoE."""

    def __init__(
        self,
        hidden_dim: int,
        context_slots: int,
        *,
        enabled: bool,
        num_experts: int,
        expert_ffn_dim: int,
        top_k: int,
        dropout: float,
        router_temperature: float,
        use_load_balance_loss: bool,
        router_logit_clip: float = 30.0,
        conditioned_clip: float = 100.0,
    ) -> None:
        super().__init__()
        self.enabled = bool(enabled)
        self.hidden_dim = hidden_dim
        self.context_slots = max(0, int(context_slots))
        self.conditioned_clip = max(float(conditioned_clip), 1.0)
        if self.enabled:
            self.context_adapter = nn.Sequential(
                nn.LayerNorm(hidden_dim * (self.context_slots + 1)),
                nn.Linear(hidden_dim * (self.context_slots + 1), hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.moe = SoftMoE(
                hidden_dim=hidden_dim,
                num_experts=num_experts,
                expert_ffn_dim=expert_ffn_dim,
                top_k=top_k,
                dropout=dropout,
                router_temperature=router_temperature,
                use_load_balance_loss=use_load_balance_loss,
                router_logit_clip=router_logit_clip,
            )
        else:
            self.context_adapter = None
            self.moe = None

    def _flatten_context(self, x: torch.Tensor, context: torch.Tensor | None) -> torch.Tensor:
        if self.context_slots == 0:
            return x.new_zeros(*x.shape[:-1], 0)
        batch_size = x.shape[0]
        if context is None:
            context = x.new_zeros(batch_size, self.context_slots, self.hidden_dim)
        if context.ndim != 3:
            raise ValueError(f"Expected context [batch, slots, hidden], got {tuple(context.shape)}")
        if context.shape[1] != self.context_slots:
            raise ValueError(f"Expected {self.context_slots} context slots, got {context.shape[1]}")
        flat = context.reshape(batch_size, self.context_slots * self.hidden_dim)
        if x.ndim == 3:
            flat = flat[:, None, :].expand(-1, x.shape[1], -1)
        return _finite_tensor(flat)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not self.enabled or self.moe is None or self.context_adapter is None:
            return x, {}
        x = _finite_tensor(x)
        context_flat = self._flatten_context(x, context)
        conditioned = _finite_tensor(
            x + self.context_adapter(torch.cat([x, context_flat], dim=-1)),
            clip=self.conditioned_clip,
        )
        return self.moe(conditioned)


def _group_config(global_cfg: dict[str, Any], name: str) -> dict[str, Any]:
    group = global_cfg.get(name) or {}
    return group if isinstance(group, dict) else {}


def _make_context(*items: torch.Tensor) -> torch.Tensor:
    return torch.stack(items, dim=1)


def _aggregate_moe_debug(
    debug_by_group: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    losses = [
        payload["load_balance_loss"]
        for payload in debug_by_group.values()
        if isinstance(payload, dict) and isinstance(payload.get("load_balance_loss"), torch.Tensor)
    ]
    if losses:
        loss = torch.stack([item.float() for item in losses]).mean()
    else:
        loss = torch.zeros((), dtype=torch.float32, device=device)
    usage_metrics: dict[str, torch.Tensor] = {}
    for group_name, payload in debug_by_group.items():
        if not isinstance(payload, dict):
            continue
        for metric_name in (
            "usage_entropy",
            "max_usage",
            "gt_route_rate",
            "intent_token_norm",
            "router_logits_std",
            "router_zero_logits_fraction",
            "router_exact_uniform_fraction",
            "router_weight_entropy",
        ):
            value = payload.get(metric_name)
            if isinstance(value, torch.Tensor):
                usage_metrics[f"{group_name}_{metric_name}"] = value.float()
    return loss, usage_metrics


class ProcessPriorMapperMoE(ProcessPriorMapper):
    """ProcessPriorMapper with typed task-level MoE refiners before heads."""

    def __init__(self, *args: Any, moe_cfg: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        moe_cfg = moe_cfg or {}
        self.moe_cfg = moe_cfg
        top_k = int(moe_cfg.get("top_k", 2))
        router_temperature = float(moe_cfg.get("router_temperature", 1.0))
        use_load_balance_loss = bool(moe_cfg.get("use_load_balance_loss", False))
        default_ffn_dim = int(moe_cfg.get("expert_ffn_dim", self.hidden_dim * 4))
        default_num_experts = int(moe_cfg.get("num_experts", 4))

        def make_group(name: str, context_slots: int) -> ContextSoftMoE:
            group = _group_config(moe_cfg, name)
            return ContextSoftMoE(
                hidden_dim=self.hidden_dim,
                context_slots=context_slots,
                enabled=bool(group.get("enabled", True)),
                num_experts=int(group.get("num_experts", default_num_experts)),
                expert_ffn_dim=int(group.get("expert_ffn_dim", default_ffn_dim)),
                top_k=int(group.get("top_k", top_k)),
                dropout=float(group.get("dropout", moe_cfg.get("dropout", 0.1))),
                router_temperature=float(group.get("router_temperature", router_temperature)),
                use_load_balance_loss=bool(group.get("use_load_balance_loss", use_load_balance_loss)),
                router_logit_clip=float(group.get("router_logit_clip", moe_cfg.get("router_logit_clip", 30.0))),
                conditioned_clip=float(group.get("conditioned_clip", moe_cfg.get("conditioned_clip", 100.0))),
            )

        self.operation_moe = make_group("operation", 3)
        self.extent_theta_moe = make_group("extent_theta", 1)
        self.plane_moe = make_group("plane", 2)
        self.profile_range_moe = make_group("profile_range", 3)
        self.count_topology_moe = make_group("count_topology", 2)
        self.curve_type_moe = make_group("curve_type", 3)
        self.curve_geometry_moe = make_group("curve_geometry", 4)

    def forward(
        self,
        current: torch.Tensor,
        next_tokens: torch.Tensor,
        goal: torch.Tensor,
        metadata: torch.Tensor | None = None,
        metadata_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        if current.ndim != 3:
            raise ValueError(f"Expected [batch, tokens, dim], got {tuple(current.shape)}")
        batch_size = current.shape[0]
        state_memory, transition_memory, goal_memory = self.build_grouped_memory(current, next_tokens, goal)
        transition_pool = transition_memory.mean(dim=1)

        stage1_queries = self.expand_queries(
            torch.cat([self.anchor_query, self.plane_query, self.profile_range_query], dim=0),
            batch_size,
        )
        stage1_hidden = self.stage1_decoder(stage1_queries, transition_memory)
        anchor_hidden = stage1_hidden[:, 0]
        plane_hidden = stage1_hidden[:, 1]
        profile_range_hidden = stage1_hidden[:, 2]

        stage1_context = self.add_context_type(stage1_hidden, 0)
        stage2_memory_parts = [state_memory, transition_memory, goal_memory, stage1_context]
        metadata_context = self.metadata_token(batch_size, current.device, metadata, metadata_mask)
        if metadata_context is not None:
            stage2_memory_parts.append(metadata_context)
        stage2_memory = torch.cat(stage2_memory_parts, dim=1)
        stage2_queries = self.expand_queries(
            torch.cat([self.action_plan_query, self.count_query, self.exec_query], dim=0),
            batch_size,
        )
        stage2_hidden = self.stage2_decoder(stage2_queries, stage2_memory)
        action_plan_hidden = stage2_hidden[:, 0]
        count_hidden = stage2_hidden[:, 1]
        exec_hidden = stage2_hidden[:, 2]

        moe_debug: dict[str, dict[str, torch.Tensor]] = {}
        plane_hidden_moe, debug = self.plane_moe(
            plane_hidden,
            _make_context(anchor_hidden, transition_pool),
        )
        if debug:
            moe_debug["plane"] = debug
        profile_range_hidden_moe, debug = self.profile_range_moe(
            profile_range_hidden,
            _make_context(plane_hidden_moe, anchor_hidden, transition_pool),
        )
        if debug:
            moe_debug["profile_range"] = debug
        operation_hidden_moe, debug = self.operation_moe(
            action_plan_hidden,
            _make_context(profile_range_hidden_moe, count_hidden, exec_hidden),
        )
        if debug:
            moe_debug["operation"] = debug
        extent_theta_hidden_moe, debug = self.extent_theta_moe(
            exec_hidden,
            _make_context(action_plan_hidden),
        )
        if debug:
            moe_debug["extent_theta"] = debug
        count_topology_hidden_moe, debug = self.count_topology_moe(
            count_hidden,
            _make_context(profile_range_hidden_moe, action_plan_hidden),
        )
        if debug:
            moe_debug["count_topology"] = debug

        (
            bbox_prior,
            bbox_residual,
            bbox_final,
            bbox_center_size_prior,
            bbox_center_size_residual,
            bbox_center_size_final,
        ) = self.decode_bbox(profile_range_hidden_moe)

        stage2_context = self.add_context_type(stage2_hidden, 1)
        loop_memory = torch.cat([transition_memory, stage1_context, stage2_context], dim=1)
        loop_hidden = self.loop_decoder(self.expand_queries(self.loop_queries, batch_size), loop_memory)
        loop_pool = loop_hidden.mean(dim=1)

        curve_positions = torch.arange(self.profile_curve_slots, device=current.device)
        curve_queries = self.expand_queries(
            self.curve_queries + self.curve_index_embed(curve_positions),
            batch_size,
        )
        curve_context = torch.cat(
            [
                transition_memory,
                self.add_context_type(stage1_hidden[:, 1:3], 2),
                self.add_context_type(stage2_hidden[:, 1:2], 2),
                self.add_context_type(loop_hidden, 3),
            ],
            dim=1,
        )
        curve_hidden = self.curve_decoder(curve_queries, curve_context)
        curve_type_hidden_moe, debug = self.curve_type_moe(
            curve_hidden,
            _make_context(count_topology_hidden_moe, profile_range_hidden_moe, loop_pool),
        )
        if debug:
            moe_debug["curve_type"] = debug
        curve_geometry_hidden_moe, debug = self.curve_geometry_moe(
            curve_hidden,
            _make_context(
                profile_range_hidden_moe,
                plane_hidden_moe,
                count_topology_hidden_moe,
                curve_type_hidden_moe.mean(dim=1),
            ),
        )
        if debug:
            moe_debug["curve_geometry"] = debug

        class_logits: dict[str, torch.Tensor] = {}
        for name, head in self.class_heads.items():
            if name == "operation":
                class_logits[name] = head(operation_hidden_moe)
            elif name in {"extent_type", "start_extent_type", "extent_one_type", "extent_two_type"}:
                class_logits[name] = head(extent_theta_hidden_moe)
            else:
                class_logits[name] = head(action_plan_hidden)

        moe_load_balance_loss, moe_usage_metrics = _aggregate_moe_debug(moe_debug, current.device)
        outputs: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "class_logits": class_logits,
            "theta": self.theta_head(extent_theta_hidden_moe),
            "profile_bbox_prior_local": bbox_prior,
            "profile_bbox_residual_local": bbox_residual,
            "profile_bbox_final_local": bbox_final,
            "profile_bbox_center_size_prior_local": bbox_center_size_prior,
            "profile_bbox_center_size_residual_local": bbox_center_size_residual,
            "profile_bbox_center_size_final_local": bbox_center_size_final,
            "count_logits": self.count_head(count_topology_hidden_moe),
            "curve_valid_logits": self.curve_valid_head(curve_type_hidden_moe).squeeze(-1),
            "curve_loop_id_logits": self.curve_loop_id_head(curve_type_hidden_moe),
            "moe_router_debug": moe_debug,
            "moe_load_balance_loss": moe_load_balance_loss,
            "moe_usage_metrics": moe_usage_metrics,
        }
        if self.geometry_head is not None:
            outputs["geometry"] = self.geometry_head(
                torch.cat([plane_hidden_moe, profile_range_hidden_moe, count_topology_hidden_moe], dim=-1)
            )
        if self.profile_curve_param_head is not None:
            outputs["profile_curve_params"] = self.profile_curve_param_head(curve_geometry_hidden_moe)
        if self.profile_curve_local_param_raw_head is not None and self.profile_curve_local_param_residual_head is not None:
            raw = self.profile_curve_local_param_raw_head(curve_geometry_hidden_moe)
            residual = self.profile_curve_local_param_residual_head(curve_geometry_hidden_moe)
            prior, curve_residual, final = self.curve_local_from_bbox(raw, residual, bbox_final)
            outputs["profile_curve_params_local_prior"] = prior
            outputs["profile_curve_params_local_residual"] = curve_residual
            outputs["profile_curve_params_local"] = final
        if self.profile_curve_type_head is not None:
            outputs["profile_curve_type_logits"] = self.profile_curve_type_head(curve_type_hidden_moe)
        if self.profile_curve_outer_head is not None:
            outputs["profile_curve_outer_logits"] = self.profile_curve_outer_head(curve_type_hidden_moe)
        return outputs
