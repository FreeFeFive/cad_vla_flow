"""Action-type routed expert mixer for CAD inverse dynamics.

This module is intentionally small and sits between the shared process mapper
hidden states and the typed field heads. It routes by operation semantics
(Cut/Join/NewBody/Intersect), not by output data type.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from cad_foundation.models.numerics import bounded_tensor


def _finite(value: torch.Tensor, clip: float | None = None) -> torch.Tensor:
    # Preserve NaN/Inf so the training loop can fail before optimizer.step().
    return bounded_tensor(value, clip=clip)


class ResidualFieldExpert(nn.Module):
    """Residual MLP used by one action expert for one typed hidden field."""

    def __init__(self, hidden_dim: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return _finite(hidden + self.net(_finite(hidden)))


class ActionExpert(nn.Module):
    """One operation-specific expert with typed field refiners."""

    FIELD_NAMES = (
        "action",
        "extent",
        "count",
        "profile",
        "plane",
        "exec",
        "curve_discrete",
        "curve_topology",
        "curve_continuous",
    )

    def __init__(self, hidden_dim: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.fields = nn.ModuleDict(
            {name: ResidualFieldExpert(hidden_dim, ffn_dim, dropout) for name in self.FIELD_NAMES}
        )

    def forward(self, hidden_by_field: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {name: self.fields[name](value) for name, value in hidden_by_field.items()}


class ActionRoutedExpertMixer(nn.Module):
    """Route process hidden states to action-type experts.

    The router logits are also used as the operation logits when the operation
    vocabulary size matches the configured expert count. This makes the first
    gating decision supervised by the operation CE loss instead of being an
    unsupervised internal router.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        operation_dim: int,
        num_experts: int | None = None,
        expert_ffn_dim: int | None = None,
        top_k: int = 2,
        dropout: float = 0.1,
        router_temperature: float = 1.0,
        router_logit_clip: float = 30.0,
        hidden_clip: float = 100.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.operation_dim = int(operation_dim)
        self.num_experts = int(num_experts or operation_dim)
        self.top_k = int(top_k)
        self.router_temperature = max(float(router_temperature), 1.0e-6)
        self.router_logit_clip = max(float(router_logit_clip), 1.0)
        self.hidden_clip = max(float(hidden_clip), 1.0)
        expert_ffn_dim = int(expert_ffn_dim or hidden_dim * 4)
        if self.num_experts <= 0:
            raise ValueError("ActionRoutedExpertMixer requires at least one expert")
        if self.operation_dim <= 0:
            raise ValueError("ActionRoutedExpertMixer requires a non-empty operation vocabulary")

        # Six context slots: action, extent, count, profile, transition, goal.
        self.intent_adapter = nn.Sequential(
            nn.LayerNorm(hidden_dim * 6),
            nn.Linear(hidden_dim * 6, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.operation_router = nn.Linear(hidden_dim, self.operation_dim)
        self.expert_router = (
            nn.Identity() if self.num_experts == self.operation_dim else nn.Linear(self.operation_dim, self.num_experts)
        )
        self.experts = nn.ModuleList(
            [ActionExpert(hidden_dim, expert_ffn_dim, dropout) for _ in range(self.num_experts)]
        )

    def _router_weights(self, operation_logits: torch.Tensor) -> torch.Tensor:
        router_source = operation_logits if self.num_experts == self.operation_dim else self.expert_router(operation_logits)
        router_logits = _finite(router_source, self.router_logit_clip).float()
        weights = torch.softmax(router_logits / self.router_temperature, dim=-1)
        if 0 < self.top_k < self.num_experts:
            values, indices = torch.topk(weights, k=self.top_k, dim=-1)
            sparse = torch.zeros_like(weights).scatter(-1, indices, values)
            weights = sparse / sparse.sum(dim=-1, keepdim=True).clamp(min=1.0e-8)
        return weights

    @staticmethod
    def _mix_field(values: list[torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
        stacked = torch.stack(values, dim=1)
        if stacked.ndim == 4:
            weights = weights[:, :, None, None]
        else:
            weights = weights[:, :, None]
        return (stacked * weights.to(dtype=stacked.dtype)).sum(dim=1)

    def forward(
        self,
        *,
        action_hidden: torch.Tensor,
        extent_hidden: torch.Tensor,
        count_hidden: torch.Tensor,
        profile_hidden: torch.Tensor,
        plane_hidden: torch.Tensor,
        exec_hidden: torch.Tensor,
        curve_discrete_hidden: torch.Tensor,
        curve_topology_hidden: torch.Tensor,
        curve_continuous_hidden: torch.Tensor,
        transition_pool: torch.Tensor,
        goal_pool: torch.Tensor,
        external_intent_token: torch.Tensor | None = None,
        operation_targets: torch.Tensor | None = None,
        route_source: str | None = None,
        gt_route_prob: float | None = None,
    ) -> dict[str, Any]:
        context = torch.cat(
            [
                _finite(action_hidden, self.hidden_clip),
                _finite(extent_hidden, self.hidden_clip),
                _finite(count_hidden, self.hidden_clip),
                _finite(profile_hidden, self.hidden_clip),
                _finite(transition_pool, self.hidden_clip),
                _finite(goal_pool, self.hidden_clip),
            ],
            dim=-1,
        )
        intent_token = _finite(self.intent_adapter(context), self.hidden_clip)
        if isinstance(external_intent_token, torch.Tensor):
            external = external_intent_token
            if external.ndim == 3 and external.shape[1] == 1:
                external = external[:, 0]
            if external.shape == intent_token.shape:
                external = external.to(device=intent_token.device, dtype=intent_token.dtype)
                intent_token = _finite(0.5 * (intent_token + external), self.hidden_clip)
        operation_logits = _finite(self.operation_router(intent_token), self.router_logit_clip).float()
        pred_router_weights = self._router_weights(operation_logits)
        router_weights = pred_router_weights
        gt_route_rate = operation_logits.new_zeros(())
        source = str(route_source or "pred").lower()
        can_use_gt = (
            isinstance(operation_targets, torch.Tensor)
            and self.num_experts == self.operation_dim
            and operation_targets.shape[0] == operation_logits.shape[0]
        )
        if self.training and can_use_gt and source == "gt":
            router_weights = torch.nn.functional.one_hot(
                operation_targets.long().clamp(min=0, max=self.num_experts - 1),
                num_classes=self.num_experts,
            ).to(dtype=pred_router_weights.dtype, device=pred_router_weights.device)
            gt_route_rate = operation_logits.new_ones(())
        elif self.training and can_use_gt and source == "scheduled":
            prob = 0.5 if gt_route_prob is None else max(0.0, min(1.0, float(gt_route_prob)))
            gt_weights = torch.nn.functional.one_hot(
                operation_targets.long().clamp(min=0, max=self.num_experts - 1),
                num_classes=self.num_experts,
            ).to(dtype=pred_router_weights.dtype, device=pred_router_weights.device)
            use_gt = (torch.rand(operation_logits.shape[0], device=operation_logits.device) < prob)[:, None]
            router_weights = torch.where(use_gt, gt_weights, pred_router_weights)
            gt_route_rate = use_gt.float().mean()

        hidden_by_field = {
            "action": action_hidden,
            "extent": extent_hidden,
            "count": count_hidden,
            "profile": profile_hidden,
            "plane": plane_hidden,
            "exec": exec_hidden,
            "curve_discrete": curve_discrete_hidden,
            "curve_topology": curve_topology_hidden,
            "curve_continuous": curve_continuous_hidden,
        }
        expert_outputs = [expert(hidden_by_field) for expert in self.experts]
        mixed = {
            field: _finite(
                self._mix_field([payload[field] for payload in expert_outputs], router_weights),
                self.hidden_clip,
            )
            for field in hidden_by_field
        }
        usage = router_weights.mean(dim=0)
        load_balance_loss = self.num_experts * usage.float().pow(2).sum()
        usage_entropy = -(
            usage.float() * usage.float().clamp(min=1.0e-8).log()
        ).sum() / torch.log(torch.tensor(float(self.num_experts), device=usage.device))
        debug = {
            "router_logits": operation_logits.detach(),
            "router_weights": router_weights.detach(),
            "expert_usage": usage.detach(),
            "load_balance_loss": load_balance_loss,
            "usage_entropy": usage_entropy,
            "max_usage": usage.max(),
            "intent_token_norm": intent_token.float().norm(dim=-1).mean(),
            "gt_route_rate": gt_route_rate,
        }
        return {
            **mixed,
            "intent_token": intent_token,
            "operation_router_logits": operation_logits,
            "operation_router_weights": router_weights,
            "debug": debug,
        }
