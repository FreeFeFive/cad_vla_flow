"""Unified Geometry-Language-Action stack for editable CAD generation.

Heavy PyTorch modules are loaded lazily so geometry preprocessing can run in a
small CadQuery-only environment.
"""

from typing import Any

from cad_foundation.vla.schema import SequenceToken, TokenKind

__all__ = [
    "CADVLADataset",
    "CADVLAModel",
    "QwenCADVLAModel",
    "QwenSonataPointDeltaPolicy",
    "FusionPointDeltaDataset",
    "FusionPointDeltaVocabulary",
    "CADVLAVocabulary",
    "GeneratedAction",
    "SequenceToken",
    "TokenKind",
    "cad_vla_collate",
    "compute_cad_vla_loss",
    "build_cad_vla_model",
    "generate_action_sequences",
    "compute_point_delta_policy_loss",
    "fusion_point_delta_collate",
]


def __getattr__(name: str) -> Any:
    if name in {"CADVLADataset", "cad_vla_collate"}:
        from cad_foundation.vla.dataset import CADVLADataset, cad_vla_collate

        return {"CADVLADataset": CADVLADataset, "cad_vla_collate": cad_vla_collate}[name]
    if name in {"GeneratedAction", "generate_action_sequences"}:
        from cad_foundation.vla.generation import GeneratedAction, generate_action_sequences

        return {"GeneratedAction": GeneratedAction, "generate_action_sequences": generate_action_sequences}[name]
    if name in {"CADVLAModel", "compute_cad_vla_loss", "build_cad_vla_model"}:
        from cad_foundation.vla.model import CADVLAModel, build_cad_vla_model, compute_cad_vla_loss

        return {
            "CADVLAModel": CADVLAModel,
            "compute_cad_vla_loss": compute_cad_vla_loss,
            "build_cad_vla_model": build_cad_vla_model,
        }[name]
    if name == "QwenCADVLAModel":
        from cad_foundation.vla.qwen_model import QwenCADVLAModel

        return QwenCADVLAModel
    if name in {
        "FusionPointDeltaDataset",
        "FusionPointDeltaVocabulary",
        "fusion_point_delta_collate",
    }:
        from cad_foundation.vla.point_delta_dataset import (
            FusionPointDeltaDataset,
            FusionPointDeltaVocabulary,
            fusion_point_delta_collate,
        )

        return {
            "FusionPointDeltaDataset": FusionPointDeltaDataset,
            "FusionPointDeltaVocabulary": FusionPointDeltaVocabulary,
            "fusion_point_delta_collate": fusion_point_delta_collate,
        }[name]
    if name in {"QwenSonataPointDeltaPolicy", "compute_point_delta_policy_loss"}:
        from cad_foundation.vla.point_delta_model import (
            QwenSonataPointDeltaPolicy,
            compute_point_delta_policy_loss,
        )

        return {
            "QwenSonataPointDeltaPolicy": QwenSonataPointDeltaPolicy,
            "compute_point_delta_policy_loss": compute_point_delta_policy_loss,
        }[name]
    if name == "CADVLAVocabulary":
        from cad_foundation.vla.vocab import CADVLAVocabulary

        return CADVLAVocabulary
    raise AttributeError(name)
