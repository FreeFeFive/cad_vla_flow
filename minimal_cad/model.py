"""Small supervised discrete actor followed by an independently trained flow.

Every visual cross-attention reads every valid frozen C memory token. There
are no sample IDs, GT codes, or stochastic CTMC reveals in the discrete actor.
Teacher parents are an explicit diagnostic/training intervention; free
inference constructs its own topology and scalar masks. Action choices,
loop roles, and curve types are learned without a frozen-logit prior or
count-dependent grammar repair. CAD validity is checked by the executor.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .quantizer import Quantizers, ordered_classification_loss, topology_masks


@dataclass(frozen=True)
class ModelConfig:
    # Learned loop roles change the actor contract. Neither v1 nor v2 actor
    # weights are compatible; frozen memory and serialized FSQ remain unchanged.
    architecture_version: int = 3
    memory_dim: int = 1088
    hidden_dim: int = 192
    num_heads: int = 6
    num_layers: int = 2
    hierarchy_layers: int = 1
    max_profiles: int = 1
    max_loops: int = 1
    max_curves: int = 8
    num_operations: int = 5
    num_extents: int = 4
    num_directions: int = 4
    profile_bins: int = 64
    distance_bins: int = 64
    ode_steps: int = 8
    use_language: bool = False
    language_vocab_size: int = 0
    language_max_tokens: int = 20
    language_layers: int = 1


class VisualBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, heads, batch_first=True)
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, query, memory, mask, query_mask=None):
        query = query + self.cross(self.norm(query), memory, memory,
                                   key_padding_mask=~mask, need_weights=False)[0]
        normed = self.self_norm(query)
        padding = None
        if query_mask is not None:
            # Inactive child slots must not influence their active siblings.
            # A completely empty branch still needs one finite attention key.
            safe_mask = query_mask.clone()
            safe_mask[:, 0] |= ~safe_mask.any(-1)
            padding = ~safe_mask
        query = query + self.self_attention(normed, normed, normed,
                                            key_padding_mask=padding, need_weights=False)[0]
        query = query + self.ff(query)
        return query if query_mask is None else query * query_mask[..., None]


class BoundedConditionalFlow(nn.Module):
    """Time-dependent velocity field with the same projected ODE in both uses."""
    def __init__(self, width, bins, slots, maximum_latent, steps):
        super().__init__()
        self.maximum_latent = float(maximum_latent)
        # A tiny latent epsilon can round back to residual == 1 in fp32.
        # Also stay outside the original encoder's 8-ULP boundary snap zone,
        # so decoding and re-encoding cannot silently change the selected bin.
        # At 64 bins this trims 0.0122% of each cell's width at either edge.
        residual_margin = max(1e-6, 32 * torch.finfo(torch.float32).eps * bins)
        self.integration_bound = math.atanh(math.tanh(self.maximum_latent) * (1 - residual_margin))
        self.steps = int(steps)
        if self.steps < 1:
            raise ValueError("ode_steps must be positive")
        self.code = nn.Embedding(bins, width)
        self.slot = nn.Embedding(slots, width)
        self.condition = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.LayerNorm(width))
        self.velocity_net = nn.Sequential(
            nn.Linear(width + 4, width), nn.SiLU(), nn.Linear(width, width),
            nn.SiLU(), nn.Linear(width, 1),
        )
        nn.init.zeros_(self.velocity_net[-1].weight)
        nn.init.zeros_(self.velocity_net[-1].bias)

    def make_condition(self, context, codes, slot_indices):
        embedding = self.code(codes) + self.slot(slot_indices)
        return self.condition(torch.cat((context, embedding), dim=-1))

    def velocity(self, state, time, condition):
        expanded = torch.broadcast_to(time, state.shape)
        temporal = torch.stack((state / self.maximum_latent, expanded,
                                torch.sin(math.pi * expanded), torch.cos(math.pi * expanded)), -1)
        return self.velocity_net(torch.cat((condition, temporal), -1)).squeeze(-1)

    def integrate(self, condition, active_mask):
        state = torch.zeros(condition.shape[:-1], device=condition.device, dtype=condition.dtype)
        # Strict interior avoids representing a non-final bin's upper boundary
        # in the wrong canonical bin. The physical bin domain is unchanged.
        bound = self.integration_bound
        for step in range(self.steps):
            time = state.new_tensor(step / self.steps)
            state = (state + self.velocity(state, time, condition) / self.steps).clamp(-bound, bound)
            state = state * active_mask
        return state

    def objectives(self, condition, target, active_mask):
        if not active_mask.any():
            zero = condition.sum() * 0
            return zero, zero, torch.zeros_like(target)
        source = (0.1 * torch.randn_like(target)).clamp(
            -self.maximum_latent + 1e-5, self.maximum_latent - 1e-5
        ) * active_mask
        time = torch.rand_like(target)
        interpolated = (1 - time) * source + time * target
        velocity = self.velocity(interpolated, time, condition)
        velocity_loss = F.mse_loss(velocity[active_mask], (target - source)[active_mask])
        endpoint = self.integrate(condition, active_mask)
        endpoint_loss = F.mse_loss(endpoint[active_mask], target[active_mask])
        return velocity_loss, endpoint_loss, endpoint


class MinimalCADModel(nn.Module):
    def __init__(self, config: ModelConfig, profile_contract: dict, distance_contract: dict):
        super().__init__()
        self.config = config
        self.quantizers = Quantizers(profile_contract, distance_contract)
        if self.quantizers.profile.bin_count != config.profile_bins:
            raise ValueError("model and serialized Profile FSQ contracts disagree")
        if self.quantizers.distance.bin_count != config.distance_bins:
            raise ValueError("model and serialized distance FSQ contracts disagree")
        c, h = config, config.hidden_dim
        if c.architecture_version != 3:
            raise ValueError("autonomous actor requires architecture_version=3; v1/v2 weights are incompatible")
        if min(c.max_profiles, c.max_loops, c.max_curves, c.hierarchy_layers) < 1:
            raise ValueError("profile, loop, curve capacities and hierarchy_layers must be positive")
        p, l, k = c.max_profiles, c.max_loops, c.max_curves
        count = 1 + p + p * l + p * l * k
        self.visual_queries = nn.Parameter(torch.randn(1, count, h) * 0.02)
        self.memory_projection = nn.Sequential(nn.LayerNorm(c.memory_dim), nn.Linear(c.memory_dim, h))
        self.entity_projection = nn.Sequential(nn.LayerNorm(c.memory_dim), nn.Linear(c.memory_dim, h))
        self.visual_blocks = nn.ModuleList([VisualBlock(h, c.num_heads) for _ in range(c.num_layers)])
        self.operation_head = nn.Linear(h, c.num_operations)
        self.operation_embedding = nn.Embedding(c.num_operations, h)
        self.pointer_query = nn.Linear(h, h)
        self.pointer_context = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.LayerNorm(h))
        self.action_projection = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.LayerNorm(h))
        self.extent_embedding = nn.Embedding(c.num_extents, h)
        self.direction_embedding = nn.Embedding(c.num_directions, h)
        self.feature_projection = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.LayerNorm(h))
        self.extent_head = nn.Linear(h, c.num_extents)
        self.direction_head = nn.Linear(h, c.num_directions)
        self.distance_head = nn.Linear(h, c.distance_bins)
        self.profile_count_head = nn.Linear(h, p + 1)
        self.loop_count_head = nn.Linear(h, l + 1)
        self.loop_role_head = nn.Linear(h, 2)
        self.curve_count_head = nn.Linear(h, k + 1)
        self.curve_type_head = nn.Linear(h, 4)
        self.normal_sign_head = nn.Linear(h, 2)
        self.profile_count_embedding = nn.Embedding(p + 1, h)
        self.loop_count_embedding = nn.Embedding(l + 1, h)
        self.curve_count_embedding = nn.Embedding(k + 1, h)
        self.loop_role_embedding = nn.Embedding(2, h)
        self.curve_type_embedding = nn.Embedding(4, h)
        self.normal_sign_embedding = nn.Embedding(2, h)
        self.parent_projections = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.LayerNorm(h))
            for name in ("profile", "loop", "curve")
        })
        self.hierarchy_blocks = nn.ModuleDict({
            name: nn.ModuleList([VisualBlock(h, c.num_heads) for _ in range(c.hierarchy_layers)])
            for name in ("profile", "loop", "curve")
        })
        self.geometry_head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(),
                                           nn.Linear(h, 5 * c.profile_bins))
        self.profile_flow = BoundedConditionalFlow(
            h, c.profile_bins, 5, self.quantizers.profile.maximum_latent, c.ode_steps
        )
        self.distance_flow = BoundedConditionalFlow(
            h, c.distance_bins, 1, self.quantizers.distance.maximum_latent, c.ode_steps
        )
        # Kept after the original modules so a language-disabled model keeps
        # the same parameter initialization and exact legacy input contract.
        if c.use_language:
            if c.language_vocab_size < 3 or c.language_max_tokens < 2:
                raise ValueError("language configuration is incomplete")
            layer = nn.TransformerEncoderLayer(
                d_model=h, nhead=c.num_heads, dim_feedforward=2 * h,
                dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
            )
            self.language_embedding = nn.Embedding(c.language_vocab_size, h)
            self.language_position = nn.Parameter(torch.zeros(1, c.language_max_tokens, h))
            self.language_encoder = nn.TransformerEncoder(layer, num_layers=c.language_layers)
            self.language_norm = nn.LayerNorm(h)
        self.set_stage("discrete")

    def set_stage(self, stage):
        if stage not in {"discrete", "flow"}:
            raise ValueError("stage must be discrete or flow")
        self.stage = stage
        for name, parameter in self.named_parameters():
            is_flow = name.startswith(("profile_flow.", "distance_flow."))
            parameter.requires_grad_(is_flow == (stage == "flow"))

    @staticmethod
    def _mask_logits(logits, mask):
        if not mask.bool().any(-1).all():
            raise ValueError("every item must have at least one legal class")
        return logits.masked_fill(~mask.bool(), -1e4)

    def _decode_level(self, name, visual, parent_context, structure, active, memory, memory_mask):
        """A child reads its chosen parent, its discrete structure and all C tokens."""
        shape = visual.shape
        parent_context = parent_context.expand_as(visual)
        structure = structure.expand_as(visual)
        child = self.parent_projections[name](torch.cat((visual, parent_context, structure), -1))
        child = child.reshape(shape[0], -1, shape[-1])
        child_mask = active.reshape(shape[0], -1)
        for block in self.hierarchy_blocks[name]:
            child = block(child, memory, memory_mask, child_mask)
        return child.reshape(shape)

    @staticmethod
    def _operation_conditioned(value, operation):
        """Accept shared [B,E] or operation-specific [B,O,E] support masks."""
        if not torch.is_tensor(value) or value.ndim == 2:
            return value
        if value.ndim != 3:
            raise ValueError("support masks must have shape [B,E] or [B,O,E]")
        return value[torch.arange(operation.shape[0], device=operation.device), operation]

    def _count_logits(self, logits, active=None):
        legal = torch.ones_like(logits, dtype=torch.bool)
        legal[..., 0] = False
        if active is not None:
            legal &= active[..., None]
            legal[..., 0] = ~active
        return self._mask_logits(logits, legal)

    def forward(self, features: dict, teacher: dict | None = None):
        c = self.config
        prior_keys = {"base_operation_logits", "base_pointer_logits"} & features.keys()
        if prior_keys:
            raise ValueError(f"autonomous actor forbids frozen-logit priors: {sorted(prior_keys)}")
        memory_mask = features["memory_mask"].bool()
        if not memory_mask.any(-1).all():
            raise ValueError("empty visual memory")
        # Zero invalid tokens before projection: arbitrary padding must not leak.
        memory = features["memory"].float().masked_fill(~memory_mask[..., None], 0)
        memory = self.memory_projection(memory)
        if c.use_language:
            if "language_token_ids" not in features or "language_token_mask" not in features:
                raise ValueError("language-enabled actor requires language token features")
            token_ids = features["language_token_ids"].long()
            token_mask = features["language_token_mask"].bool()
            if token_ids.ndim != 2 or token_ids.shape[1] != c.language_max_tokens:
                raise ValueError("language_token_ids shape does not match language_max_tokens")
            if token_mask.shape != token_ids.shape or not token_mask.any(-1).all():
                raise ValueError("every language row must contain at least one token")
            language = self.language_embedding(token_ids) + self.language_position[:, :token_ids.shape[1]]
            language = self.language_encoder(language, src_key_padding_mask=~token_mask)
            language = self.language_norm(language).masked_fill(~token_mask[..., None], 0)
            memory = torch.cat((memory, language), dim=1)
            memory_mask = torch.cat((memory_mask, token_mask), dim=1)
        query = self.visual_queries.expand(memory.shape[0], -1, -1)
        for block in self.visual_blocks:
            query = block(query, memory, memory_mask)
        batch = query.shape[0]
        p, l, k, h = c.max_profiles, c.max_loops, c.max_curves, c.hidden_dim
        global_context = query[:, 0]
        entity_mask = features["entity_mask"].bool()
        entities = self.entity_projection(features["entities"].float().masked_fill(~entity_mask[..., None], 0))
        # Every known class competes. Cached semantic masks are deliberately
        # ignored; they must not preselect Join/Cut or a single extent/direction.
        raw_logits = {"operation": self.operation_head(global_context)}
        operation_logits = self._count_logits(raw_logits["operation"])
        logits = {"operation": operation_logits}

        def parent(name, prediction):
            return teacher[name] if teacher is not None and name in teacher else prediction

        operation = parent("operation", operation_logits.argmax(-1))
        op_context = self.operation_embedding(operation)
        pointer_query = self.pointer_query(self.pointer_context(torch.cat((global_context, op_context), -1)))
        pointer_logits = (pointer_query[:, None, :] * entities).sum(-1) / math.sqrt(h)
        pointer_mask = self._operation_conditioned(features.get("pointer_mask", entity_mask), operation) & entity_mask
        logits["pointer"] = self._mask_logits(pointer_logits, pointer_mask)
        pointer = parent("pointer", logits["pointer"].argmax(-1))
        selected_entity = entities[torch.arange(batch, device=entities.device), pointer]
        action = self.action_projection(torch.cat((global_context, op_context, selected_entity), -1))
        raw_logits["extent"] = self.extent_head(action)
        logits["extent"] = self._count_logits(raw_logits["extent"])
        extent = parent("extent", logits["extent"].argmax(-1))
        extent_context = self.extent_embedding(extent)
        raw_logits["direction"] = self.direction_head(action + extent_context)
        logits["direction"] = self._count_logits(raw_logits["direction"])
        direction = parent("direction", logits["direction"].argmax(-1))
        feature = self.feature_projection(torch.cat((action, extent_context, self.direction_embedding(direction)), -1))
        logits["distance_code"] = self.distance_head(feature)
        logits["profile_count"] = self._count_logits(self.profile_count_head(feature))
        predicted = {name: value.argmax(-1) for name, value in logits.items()}
        profile_count = parent("profile_count", predicted["profile_count"])
        profile_active = torch.arange(p, device=memory.device)[None] < profile_count[:, None]
        cursor = 1
        profile_context = self._decode_level(
            "profile", query[:, cursor:cursor + p].reshape(batch, p, h), feature[:, None],
            self.profile_count_embedding(profile_count)[:, None], profile_active, memory, memory_mask,
        )
        cursor += p
        logits["loop_count"] = self._count_logits(self.loop_count_head(profile_context), profile_active)
        predicted["loop_count"] = logits["loop_count"].argmax(-1)
        loop_count = parent("loop_count", predicted["loop_count"])
        loop_active = profile_active[..., None] & (
            torch.arange(l, device=memory.device)[None, None] < loop_count[..., None]
        )
        loop_context = self._decode_level(
            "loop", query[:, cursor:cursor + p*l].reshape(batch, p, l, h), profile_context[:, :, None],
            self.loop_count_embedding(loop_count)[:, :, None], loop_active, memory, memory_mask,
        )
        cursor += p*l
        raw_logits["loop_is_outer"] = self.loop_role_head(loop_context)
        logits["loop_is_outer"] = raw_logits["loop_is_outer"]
        role_legal = torch.ones_like(logits["loop_is_outer"], dtype=torch.bool)
        role_legal[..., 1] = loop_active
        logits["loop_is_outer"] = self._mask_logits(logits["loop_is_outer"], role_legal)
        predicted["loop_is_outer"] = logits["loop_is_outer"].argmax(-1)
        loop_role = parent("loop_is_outer", predicted["loop_is_outer"]).long()
        role_context = loop_context + self.loop_role_embedding(loop_role)
        logits["curve_count"] = self._count_logits(self.curve_count_head(role_context), loop_active)
        predicted["curve_count"] = logits["curve_count"].argmax(-1)
        curve_count = parent("curve_count", predicted["curve_count"])
        curve_active = loop_active[..., None] & (
            torch.arange(k, device=memory.device)[None, None, None] < curve_count[..., None]
        )
        curve_context = self._decode_level(
            "curve", query[:, cursor:].reshape(batch, p, l, k, h), role_context[..., None, :],
            self.curve_count_embedding(curve_count)[..., None, :], curve_active, memory, memory_mask,
        )
        raw_logits["curve_type"] = self.curve_type_head(curve_context)
        logits["curve_type"] = raw_logits["curve_type"]
        # Only padding is constrained. All active slots choose Line, Circle,
        # or Arc; unsupported combinations remain unchanged for CAD rejection.
        type_legal = torch.zeros_like(logits["curve_type"], dtype=torch.bool)
        type_legal[..., 0] = ~curve_active
        type_legal[..., 1:] = curve_active[..., None]
        logits["curve_type"] = self._mask_logits(logits["curve_type"], type_legal)
        predicted["curve_type"] = logits["curve_type"].argmax(-1)
        geometry_type = parent("curve_type", predicted["curve_type"])
        geometry_context = curve_context + self.curve_type_embedding(geometry_type)
        logits["curve_normal_sign"] = self.normal_sign_head(geometry_context)
        predicted["curve_normal_sign"] = 1 - 2 * logits["curve_normal_sign"].argmax(-1)
        # Sign is a child of the supplied curve type. GT-parent diagnostics
        # must not erase a correct Arc sign when the separate type head errs.
        sign_active = curve_active & geometry_type.ge(2)
        predicted["curve_normal_sign"] = torch.where(sign_active,
                                                     predicted["curve_normal_sign"], 1)
        normal_sign = parent("curve_normal_sign", predicted["curve_normal_sign"])
        # Legacy targets can carry -1 on Lines and padding, where orientation
        # has no meaning. Apply the same canonical +1 used by free inference
        # before embedding teacher parents, so equal actions give equal flows.
        normal_sign = torch.where(sign_active, normal_sign, 1)
        geometry_context = geometry_context + self.normal_sign_embedding(normal_sign.lt(0).long())
        logits["profile_codes"] = self.geometry_head(geometry_context).reshape(batch, p, l, k, 5, c.profile_bins)
        # Teacher masks are a declared oracle intervention, never an implicit
        # argument to free inference. Predictions themselves remain model outputs.
        conditioning_topology = {
            name: parent(name, predicted[name])
            for name in ("profile_count", "loop_count", "curve_count", "curve_type")
        }
        active = topology_masks(conditioning_topology)["geometry"]
        predicted["profile_codes"] = logits["profile_codes"].argmax(-1).masked_fill(~active, 0)
        predicted["profile_active_mask"] = active
        predicted["profile_residual_latent"] = torch.zeros_like(predicted["profile_codes"], dtype=torch.float32)
        predicted["distance_residual_latent"] = torch.zeros(batch, device=memory.device)
        context = {"curve": geometry_context, "action": feature, "scale": features["scale"].reshape(batch),
                   "teacher_parent_used": teacher is not None,
                   "conditioning_topology": conditioning_topology,
                   "conditioning_action": {"operation": operation, "pointer": pointer,
                                           "extent": extent, "direction": direction},
                   "conditioning_loop_is_outer": loop_role,
                   "curve_type_grammar_repair_mask": torch.zeros_like(curve_active)}
        output = {"logits": logits, "raw_logits": raw_logits, "pred": predicted, "context": context,
                  "decode_policy": "autonomous_v3_no_semantic_override"}
        output["grammar_constrained"] = False
        output["deterministic_fields"] = []
        output["pred"] = self.decode_prediction(predicted, context["scale"])
        return output

    def decode_prediction(self, prediction, scale):
        pred = dict(prediction)
        pred["profile_values"] = self.quantizers.decode_profile(
            pred["profile_codes"], pred["profile_residual_latent"], pred["profile_active_mask"]
        )
        pred["distance_mm"] = self.quantizers.decode_distance(
            pred["distance_code"], pred["distance_residual_latent"], pred["direction"], scale
        )
        return pred

    def discrete_loss(self, output, targets, class_weights=None):
        logits = output["logits"]
        class_weights = class_weights or {}
        masks = topology_masks(targets)
        all_rows = torch.ones_like(targets["operation"], dtype=torch.bool)
        losses, metrics = {}, {}
        field_masks = {
            "operation": all_rows, "extent": all_rows, "direction": all_rows,
            "profile_count": all_rows, "loop_count": masks["profile"],
            "curve_count": masks["loop"], "loop_is_outer": masks["loop"],
            "curve_type": masks["curve"],
            "curve_normal_sign": masks["curve"] & ((targets["curve_type"] == 2) | (targets["curve_type"] == 3)),
        }
        for name, mask in field_masks.items():
            if name not in targets:
                raise ValueError(f"missing supervised target {name}")
            truth = targets[name].long()
            if name == "curve_normal_sign":
                truth = truth.lt(0).long()
            if mask.any():
                weight = class_weights.get(name)
                if weight is not None:
                    weight = torch.as_tensor(weight, device=logits[name].device, dtype=logits[name].dtype)
                losses[name] = F.cross_entropy(logits[name][mask], truth[mask], weight=weight)
                metrics[f"{name}_accuracy"] = logits[name].argmax(-1).eq(truth)[mask].float().mean().detach()
            else:
                losses[name] = logits[name].sum() * 0
        pointer_positive = targets.get("pointer_positive_mask")
        if pointer_positive is None:
            pointer_positive = F.one_hot(targets["pointer"], logits["pointer"].shape[-1]).bool()
        if not pointer_positive.any(-1).all():
            raise ValueError("every pointer target needs at least one positive face")
        pointer_logprob = logits["pointer"].log_softmax(-1)
        losses["pointer"] = -torch.logsumexp(pointer_logprob.masked_fill(~pointer_positive, -torch.inf), -1).mean()
        metrics["pointer_accuracy"] = pointer_positive.gather(1, logits["pointer"].argmax(-1)[:, None]).float().mean().detach()
        centers = self.quantizers.profile_centers(logits["profile_codes"].device)
        ce, ordinal, physical = ordered_classification_loss(
            logits["profile_codes"], targets["profile_codes"], centers,
            targets["profile_values"], targets["profile_active_mask"],
            self.quantizers.profile.max_normalized_magnitude,
            class_weight=class_weights.get("profile_codes"),
        )
        losses["profile_codes"] = ce + .25 * ordinal + .25 * physical
        metrics.update(profile_fsq_ce=ce.detach(), profile_fsq_ordinal=ordinal.detach(), profile_fsq_physical=physical.detach())
        centers = self.quantizers.distance_centers(logits["distance_code"].device)
        ratios = targets["distance_mm"].abs() / output["context"]["scale"]
        ce, ordinal, physical = ordered_classification_loss(
            logits["distance_code"], targets["distance_code"], centers, ratios,
            all_rows, self.quantizers.distance.max_magnitude_ratio,
            class_weight=class_weights.get("distance_code"),
        )
        losses["distance_code"] = ce + .25 * ordinal + .25 * physical
        metrics.update(distance_fsq_ce=ce.detach(), distance_fsq_ordinal=ordinal.detach(), distance_fsq_physical=physical.detach())
        # Give geometry equal influence despite many easy singleton topology heads.
        loss = sum(losses.values())
        metrics.update({f"loss_{name}": value.detach() for name, value in losses.items()})
        return loss, metrics

    def _flow_conditions(self, output, codes_from=None):
        pred = output["pred"] if codes_from is None else codes_from
        context = output["context"]
        active = pred.get("profile_active_mask")
        if active is None:
            active = topology_masks(pred)["geometry"]
        codes = pred["profile_codes"].masked_fill(~active, 0)
        curve = context["curve"].detach()[..., None, :].expand(*codes.shape, self.config.hidden_dim)
        slots = torch.arange(5, device=codes.device).expand(codes.shape)
        profile = self.profile_flow.make_condition(curve, codes, slots)
        dcodes = pred["distance_code"]
        distance = self.distance_flow.make_condition(context["action"].detach(), dcodes, torch.zeros_like(dcodes))
        return profile, distance, active

    def sample_flow(self, output, codes_from=None):
        profile, distance, active = self._flow_conditions(output, codes_from)
        pred = dict(output["pred"])
        if codes_from is not None:
            # Explicit parameter oracle for diagnostics; never used by free eval.
            for name in ("profile_codes", "distance_code", "direction", "profile_count", "loop_count",
                         "curve_count", "curve_type", "curve_normal_sign", "loop_is_outer", "operation", "pointer", "extent"):
                if name in codes_from:
                    pred[name] = codes_from[name]
        pred["profile_active_mask"] = active
        pred["profile_codes"] = pred["profile_codes"].masked_fill(~active, 0)
        pred["profile_residual_latent"] = self.profile_flow.integrate(profile, active)
        pred["distance_residual_latent"] = self.distance_flow.integrate(distance, torch.ones_like(pred["distance_code"], dtype=torch.bool))
        return self.decode_prediction(pred, output["context"]["scale"])

    def flow_loss(self, output, targets):
        if not output["context"]["teacher_parent_used"]:
            raise ValueError("stage 2 flow fitting requires explicit teacher parents; free inference is evaluated separately")
        profile, distance, active = self._flow_conditions(output, targets)
        pv, pe, pendpoint = self.profile_flow.objectives(profile, targets["profile_residual_latent"], active)
        dactive = torch.ones_like(targets["distance_code"], dtype=torch.bool)
        dv, de, dendpoint = self.distance_flow.objectives(distance, targets["distance_residual_latent"], dactive)
        # Unit residual supervision follows the actual decoded bounded quantity;
        # endpoint and velocity terms retain the original finite-latent flow path.
        punit = self.quantizers.profile.latent_to_residual_torch(pendpoint, active)
        ptarget = self.quantizers.profile.latent_to_residual_torch(targets["profile_residual_latent"], active)
        dunit = self.quantizers.distance.latent_to_residual_torch(dendpoint)
        dtarget = self.quantizers.distance.latent_to_residual_torch(targets["distance_residual_latent"])
        pr = F.mse_loss(punit[active], ptarget[active]) if active.any() else pendpoint.sum() * 0
        dr = F.mse_loss(dunit, dtarget)
        loss = .25 * (pv + dv) + pe + de + pr + dr
        return loss, {"profile_velocity_loss": pv.detach(), "distance_velocity_loss": dv.detach(),
                      "profile_endpoint_loss": pe.detach(), "distance_endpoint_loss": de.detach(),
                      "profile_residual_unit_loss": pr.detach(), "distance_residual_unit_loss": dr.detach()}
