"""Explicit model, dataset and checkpoint bridges for the four CAD methods."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .dataset import SCHEMA as DATASET_SCHEMA, collate_rows
from .native_codec import RepresentationError

METHODS = ("deepcad", "transcad", "react", "cddm")
CHECKPOINT_SCHEMA = "external_baselines.checkpoint.v1"


def build_model(method, config=None, train_rows=None):
    config = dict(config or {})
    if method == "deepcad":
        from .deepcad import DeepCADConfig, DeepCADContinuation
        return DeepCADContinuation(DeepCADConfig(**config))
    if method == "transcad":
        from .transcad.model import TransCAD, TransCADConfig
        return TransCAD(TransCADConfig(**config))
    if method == "react":
        from .react.model import ReACTModel, ReACTConfig
        # These are the declared continuation/512-point task adaptations.
        defaults = dict(parameter_slots=16, use_current_state=True, point_count=512)
        return ReACTModel(ReACTConfig(**(defaults | config)))
    if method == "cddm":
        from .cddm.model import CDDMConfig, CascadedDiscreteDiffusion
        if train_rows is not None and "boolean_priors" not in config:
            commands = torch.stack([row["commands"] for row in train_rows])
            parameters = torch.stack([row["parameters"] for row in train_rows])
            config["boolean_priors"] = CascadedDiscreteDiffusion.estimate_boolean_priors(commands, parameters)
        if not config.get("boolean_priors") and train_rows is None:
            raise ValueError("CDDM requires recorded train-only Boolean priors or training rows")
        return CascadedDiscreteDiffusion(CDDMConfig(**config))
    raise ValueError(f"unknown method {method!r}")


def prepare_rows(method, rows, config=None):
    """Materialize small method-native targets once; report capacity failures.

    This training-only compatibility filtering never filters closed-loop tests.
    ReACT histories/rewards must be prepared by its feedback dataset tool.
    """
    config = dict(config or {})
    prepared, excluded = [], []
    for row in rows:
        try:
            if method == "transcad":
                from .transcad.codec import from_deepcad
                # Curves retain continuous GT coordinates for Loop Refiner;
                # extrusion heads retain native 8-bit numericalization.
                continuous = row["parameters_float"].numpy().copy()
                continuous[:, 5:] = row["parameters"].numpy()[:, 5:]
                vector = np.concatenate((row["commands"].numpy()[:, None], continuous), axis=1)
                target = from_deepcad(vector, max_steps=config.get("max_steps", 16),
                    max_primitives=config.get("max_primitives", 16)).targets()
                row = {**row, "transcad_targets": target}
            elif method == "react":
                if "react_returns_to_go" not in row or "react_scaffold_masks" not in row:
                    raise ValueError("ReACT requires the prepared real-history/reward dataset")
            elif method not in METHODS:
                raise ValueError(f"unknown method {method!r}")
        except (RepresentationError, ValueError) as error:
            # Missing prepared ReACT feedback is a configuration error rather
            # than a reason to silently discard all examples.
            if method == "react":
                raise
            excluded.append({"sample_id": row["metadata"].get("sample_id"), "reason": str(error)})
        else:
            prepared.append(row)
    if not prepared:
        raise ValueError(f"no compatible training rows for {method}: {excluded[:3]}")
    return prepared, excluded


def collate_method_rows(method, rows, device=None):
    if method == "react":
        from .react.feedback import collate_react_rows
        return collate_react_rows(rows, device=device)
    batch = collate_rows(rows, device=device)
    if method == "transcad":
        batch["transcad_targets"] = {key: torch.stack([row["transcad_targets"][key] for row in rows]).to(device)
                                     for key in rows[0]["transcad_targets"]}
    return batch


def batch_loss(method, model, batch):
    commands, parameters = batch["commands"], batch["parameters"]
    current, goal = batch["current_points"], batch["goal_points"]
    hints = batch["task_tokens"]
    if method in ("deepcad", "cddm"):
        return model.loss(commands, parameters, current, goal, task_tokens=hints)
    if method == "transcad":
        target = batch["transcad_targets"]
        output = model(current, goal, task_tokens=hints, target_types=target["types"])
        return model.loss(output, target)
    if method == "react":
        output = model(current, goal, commands, parameters,
            batch["react_returns_to_go"], batch["react_scaffold_masks"],
            padding_mask=batch["padding_mask"], task_tokens=hints)
        return model.loss(output, commands, parameters, batch["parameter_mask"],
                          batch.get("loss_padding_mask", batch["padding_mask"]))
    raise ValueError(method)


def load_checkpoint(path, device="cpu"):
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unrecognized external baseline checkpoint")
    method = payload["method"]
    config = dict(payload["config"])
    if method == "deepcad":
        # Missing means the historical four-local-SA/mean-pool architecture.
        # Do not rewrite the returned payload: retain checkpoint provenance.
        config.setdefault("point_encoder_variant", "legacy_transcad")
    model = build_model(method, config)
    model.load_state_dict(payload["state_dict"], strict=True)
    if method == "deepcad":
        model.set_phase(payload.get("phase", "autoencoder"))
    return model.to(device).eval(), payload


def model_config(model):
    return asdict(model.config)


def validate_dataset(payload):
    if payload.get("schema") != DATASET_SCHEMA or payload.get("status") != "COMPLETE":
        raise ValueError("incomplete or unknown compact native dataset")
    if not payload.get("train"):
        raise ValueError("empty training dataset")
    if payload["spec"].get("point_count") != 512:
        raise ValueError("the declared matched baseline protocol requires 512 points")
    if payload["spec"].get("validation_scope") != "overlapping_train_domain_only":
        raise ValueError("review the changed validation protocol before training")
    return payload
