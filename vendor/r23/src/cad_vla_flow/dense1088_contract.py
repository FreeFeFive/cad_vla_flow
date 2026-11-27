"""Dependency-free, fail-closed representation contract for the R21 full model."""
from __future__ import annotations

from collections.abc import Mapping

MODE = "dense_c1088_v1"
SCHEMA = "cad_vla_flow.dense1088_full_architecture.v1"


def validate_dense1088_model_config(config: Mapping):
    mode = config.get("point_memory_mode", "summary")
    if mode == "summary":
        return None
    if mode != MODE:
        raise ValueError(f"unknown point_memory_mode: {mode!r}")
    expected = {"hidden_dim": 1088, "num_heads": 16, "num_state_tokens": 8}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"{MODE} requires model.{key}={value}")
    sonata = config.get("sonata") or {}
    if sonata.get("output_dim") != 1088 or sonata.get("freeze") is not True or sonata.get("train_last_stages", 0) != 0:
        raise ValueError("dense1088 requires frozen 1088-channel Sonata (train_last_stages=0)")
    profile = config.get("profile_flow") or {}
    if (profile.get("enabled") is not True or profile.get("hidden_dim", 1088) != 1088
            or profile.get("heads", 16) != 16):
        raise ValueError("dense1088 requires enabled 1088-channel / 16-head Profile Flow")
    for quantizer in (config.get("ordered_magnitude_fsq") or {}, profile.get("geometry_fsq") or {}):
        if quantizer.get("bin_count") != 64:
            raise ValueError("R21 requires both Profile and Distance FSQ to use 64 bins")
    brep = config.get("pointer_brep_encoder") or {}
    if brep.get("architecture") != "pointercad_uvnet_edge_gnn_v1" or brep.get("enabled") is not True:
        raise ValueError("R21 requires the real Pointer-CAD UV/edge GNN encoder")
    if (config.get("skeleton_flow") or {}).get("architecture") != "transformer_base_direct":
        raise ValueError("R21 inherits C's direct Skeleton Transformer")
    return {
        "schema": SCHEMA, "point_memory_mode": MODE, "geometry_width": 1088,
        "fusion_heads": 16, "point_tokens_per_surface": "all_valid_input_points",
        "summary_difference_tokens": 8, "state_prior_tokens": 8,
        "memory_length": "1 + P_current + P_goal + 8 + E",
        "profile_condition_width": 1088, "profile_fsq_bins": 64,
        "distance_fsq_bins": 64, "skeleton_decoder_width": config["skeleton_flow"].get("model_dim", 512),
        "rl_trained": False,
    }


def assert_dense1088_checkpoint(checkpoint: Mapping, config: Mapping):
    expected = validate_dense1088_model_config(config)
    actual = checkpoint.get("dense1088_architecture")
    online = checkpoint.get("online_rl")
    if online is not None:
        if not isinstance(online, Mapping) or online.get("schema") not in {
                "cad_vla_flow.online_edit_rl.r22.v1", "cad_vla_flow.online_edit_rl.r23.v1"}:
            raise ValueError("unsupported online RL checkpoint")
        updates = online.get("actor_updates")
        if type(updates) is not int or updates < 0 or expected is None or not isinstance(actual, Mapping):
            raise ValueError("invalid online actor update/architecture metadata")
        trained = updates > 0
        if checkpoint.get("rl_trained") is not trained or actual.get("rl_trained") is not trained:
            raise ValueError("online actor update count and rl_trained disagree")
        # The learned status is checkpoint metadata, not a change in widths.
        actual = {**actual, "rl_trained": False}
    if expected != actual:
        raise ValueError("checkpoint / runtime dense1088 representation differs; legacy/R20 checkpoints are not full R21 checkpoints")
    return expected
