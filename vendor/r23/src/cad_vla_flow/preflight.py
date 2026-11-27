"""Strict server capability checks for the formal Profile Flow pipeline."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from cad_foundation.training.train_cad_vla import load_config, resolve_path
from cad_foundation.vla.compiler import CompiledCADAction
from cad_foundation.vla.executor import ExecutionContext
from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
from cad_foundation.vla.sonata_encoder import SonataPointEncoder
from cad_foundation.kernel.freecad_renderer import (
    SUPPORTED_PROFILE_CURVES,
    render_freecad_eval_script,
)
from cad_vla_flow.curve_contract import (
    CURRENT_SERVER_CURVE_TYPES,
    configured_curve_replacement,
    configured_profile_curve_types,
    normalize_profile_curve_types,
)
from cad_vla_flow.cad_quantization import (
    CAD_LENGTH_QUANTIZATION_CONTRACT,
    CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256,
    assert_cad_length_quantization_contract,
    quantize_mm,
    ticks_to_mm,
)
from cad_vla_flow.action_contract import ACTION_CONTRACT_SCHEMA
from cad_vla_flow.causal_model import (
    CausalCADFlowMatchingModel,
    DistanceResidualVelocityField,
)
from cad_vla_flow.parameter_contract import (
    OrderedMagnitudeFSQ,
    ParameterExecutionContract,
)
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_ID,
    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256,
)
from cad_vla_flow.profile_geometry_fsq import ProfileGeometryFSQ
from cad_vla_flow.profile_geometry_contract import (
    CAUSAL_MODEL_API_CONTRACT_SCHEMA,
    PROFILE_CHECKPOINT_SCHEMA,
    PROFILE_GEOMETRY_FLOW_CONTRACT,
    PROFILE_GEOMETRY_FLOW_CONTRACT_SHA256,
    PROFILE_ROLLOUT_SCHEMA,
    PROFILE_TRAINING_OBJECTIVE_CONTRACT,
    PROFILE_TRAINING_OBJECTIVE_CONTRACT_SHA256,
    SOFTWARE_VERSION,
    validate_runtime_profile_geometry_fsq_config,
    validate_profile_training_objective,
)


DEFAULT_REQUIRED_CURVES = CURRENT_SERVER_CURVE_TYPES


def runtime_api_contract_report() -> dict[str, Any]:
    """Fail before data preparation when the selected CAD-VLA base is stale."""

    required_parameters = {
        "ExecutionContext": (
            ExecutionContext,
            {
                "current_step",
                "goal_step",
                "output_root",
                "current_point_path",
                "goal_point_path",
                "entities",
                "metadata",
            },
        ),
        "CompiledCADAction": (
            CompiledCADAction,
            {"action", "cad_action", "profile_specs", "diagnostics"},
        ),
        "SonataPointEncoder": (
            SonataPointEncoder,
            {"cfg"},
        ),
        "FusionPointDeltaVocabulary": (
            FusionPointDeltaVocabulary,
            {"operations", "extent_types"},
        ),
    }
    signatures: dict[str, list[str]] = {}
    for label, (callable_value, required) in required_parameters.items():
        available = set(inspect.signature(callable_value).parameters)
        missing = required - available
        if missing:
            raise RuntimeError(
                f"selected CAD-VLA base has an incompatible {label} API; "
                f"missing parameters={sorted(missing)}, available={sorted(available)}"
            )
        signatures[label] = sorted(available)
    return {
        "runtime_api_contract": "cad_vla_flow.runtime_api_contract.v1",
        "runtime_api_signatures": signatures,
    }


def causal_model_api_contract_report() -> dict[str, Any]:
    """Verify the only public inference order and anti-bypass signatures."""

    order = (
        "sample_skeletons",
        "predict_skeleton_prior",
        "sample_profiles",
        "encode_profile",
        "sample_parameter_plans",
        "sample_distance_residual",
        "predict_full_effects",
    )
    missing = [
        name for name in order if not callable(getattr(CausalCADFlowMatchingModel, name, None))
    ]
    if missing:
        raise RuntimeError(f"causal model API is incomplete: missing={missing}")

    skeleton_parameters = set(
        inspect.signature(CausalCADFlowMatchingModel.sample_skeletons).parameters
    )
    parameter_parameters = set(
        inspect.signature(CausalCADFlowMatchingModel.sample_parameter_plans).parameters
    )
    residual_parameters = set(
        inspect.signature(DistanceResidualVelocityField.forward).parameters
    )
    if "operation_executable_mask" not in skeleton_parameters:
        raise RuntimeError("Skeleton sampler is not bound to the execution contract")
    required_parameter_masks = {
        "extent_executable_mask",
        "extent_direction_compatibility",
        "extent_distance_valid",
    }
    if not required_parameter_masks.issubset(parameter_parameters):
        raise RuntimeError("Parameter sampler is not bound to all execution masks")
    forbidden_residual_inputs = {"exact_distance", "residual_target"}
    leaked = forbidden_residual_inputs.intersection(residual_parameters)
    if leaked:
        raise RuntimeError(
            "Residual Flow exposes a target/absolute-distance bypass: "
            + repr(sorted(leaked))
        )
    profile_parameters = set(
        inspect.signature(CausalCADFlowMatchingModel.sample_profiles).parameters
    )
    required_profile_stages = {
        "topology_steps",
        "geometry_fsq_steps",
        "geometry_residual_steps",
    }
    if not required_profile_stages.issubset(profile_parameters):
        raise RuntimeError("Profile sampler does not expose all v3.2 causal stages")
    if "geometry_steps" in profile_parameters:
        raise RuntimeError("legacy ambiguous Profile geometry_steps is forbidden")
    return {
        "causal_model_api_contract": CAUSAL_MODEL_API_CONTRACT_SCHEMA,
        "causal_inference_order": list(order),
        "profile_internal_causal_order": [
            "profile_topology",
            "profile_geometry_fsq",
            "profile_geometry_residual",
        ],
        "residual_absolute_distance_input": False,
        "execution_masks_required": True,
    }


def configured_causal_contract_report(
    config: dict[str, Any],
    vocab: FusionPointDeltaVocabulary,
) -> dict[str, Any]:
    """Resolve FSQ/execution contracts before any expensive data preparation."""

    model = config.get("model")
    if not isinstance(model, dict):
        raise RuntimeError("config.model must be a mapping")
    fsq_payload = model.get("ordered_magnitude_fsq")
    execution_payload = model.get("parameter_execution_contract")
    if not isinstance(fsq_payload, dict) or not isinstance(execution_payload, dict):
        raise RuntimeError(
            "config must explicitly contain ordered_magnitude_fsq and "
            "parameter_execution_contract"
        )
    fsq = OrderedMagnitudeFSQ.from_dict(fsq_payload)
    execution = ParameterExecutionContract.from_config(
        execution_payload,
        vocabulary_operations=vocab.operations,
        vocabulary_extent_types=vocab.extent_types,
        distance_codebook_size=fsq.bin_count,
    )
    profile = model.get("profile_flow")
    if not isinstance(profile, dict) or not bool(profile.get("enabled", False)):
        raise RuntimeError("formal causal pipeline requires Profile Flow")
    loss = config.get("loss")
    if not isinstance(loss, dict):
        raise RuntimeError("formal causal pipeline requires a loss mapping")
    profile_objective = validate_profile_training_objective(loss)
    geometry_fsq = profile.get("geometry_fsq")
    if not isinstance(geometry_fsq, dict):
        raise RuntimeError("model.profile_flow.geometry_fsq is required")
    resolved_geometry_fsq = validate_runtime_profile_geometry_fsq_config(
        geometry_fsq
    )
    resolved_geometry_fsq_sha256 = ProfileGeometryFSQ.from_dict(
        resolved_geometry_fsq
    ).contract_sha256
    inference = config.get("inference")
    if not isinstance(inference, dict):
        raise RuntimeError("formal causal pipeline requires an inference mapping")
    if "profile_geometry_steps" in inference:
        raise RuntimeError("legacy inference.profile_geometry_steps is forbidden")
    for name in (
        "profile_topology_steps",
        "profile_geometry_fsq_steps",
        "profile_geometry_residual_steps",
    ):
        if isinstance(inference.get(name), bool) or not isinstance(inference.get(name), int) or inference[name] <= 0:
            raise RuntimeError(f"inference.{name} must be a positive integer")
    return {
        "software_version": SOFTWARE_VERSION,
        "profile_checkpoint_schema": PROFILE_CHECKPOINT_SCHEMA,
        "profile_rollout_schema": PROFILE_ROLLOUT_SCHEMA,
        "action_contract_schema": ACTION_CONTRACT_SCHEMA,
        "ordered_magnitude_fsq": fsq.to_dict(),
        "ordered_magnitude_fsq_sha256": fsq.contract_sha256,
        "parameter_execution_contract": execution.to_dict(),
        "parameter_execution_contract_sha256": execution.contract_sha256,
        "profile_representation_id": PROFILE_SHARED_VERTEX_REPRESENTATION_ID,
        "profile_representation_sha256": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
        ),
        "profile_geometry_flow_contract": PROFILE_GEOMETRY_FLOW_CONTRACT,
        "profile_geometry_flow_contract_sha256": (
            PROFILE_GEOMETRY_FLOW_CONTRACT_SHA256
        ),
        "profile_geometry_fsq_contract": resolved_geometry_fsq,
        "profile_geometry_fsq_contract_sha256": (
            resolved_geometry_fsq_sha256
        ),
        "profile_training_objective": profile_objective,
        "profile_training_objective_contract": (
            PROFILE_TRAINING_OBJECTIVE_CONTRACT
        ),
        "profile_training_objective_contract_sha256": (
            PROFILE_TRAINING_OBJECTIVE_CONTRACT_SHA256
        ),
    }


def cad_length_quantization_report() -> dict[str, Any]:
    """Prove the exact regression values hit the formal integer grid."""

    assert_cad_length_quantization_contract(
        CAD_LENGTH_QUANTIZATION_CONTRACT,
        label="preflight CAD length quantization",
    )
    coordinate_ticks = quantize_mm(110.00000762939453)
    distance_ticks = quantize_mm(-50.000000260944944)
    if coordinate_ticks != 110000 or distance_ticks != -50000:
        raise RuntimeError(
            "CAD length quantization regression failed: "
            f"coordinate_ticks={coordinate_ticks}, distance_ticks={distance_ticks}"
        )
    return {
        "cad_length_quantization": CAD_LENGTH_QUANTIZATION_CONTRACT,
        "cad_length_quantization_sha256": (
            CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
        ),
        "regression_coordinate_ticks": coordinate_ticks,
        "regression_coordinate_mm": ticks_to_mm(coordinate_ticks),
        "regression_distance_ticks": distance_ticks,
        "regression_distance_mm": ticks_to_mm(distance_ticks),
    }


def renderer_contract_report(
    required_curves: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    required = normalize_profile_curve_types(
        DEFAULT_REQUIRED_CURVES if required_curves is None else required_curves
    )
    advertised = set(SUPPORTED_PROFILE_CURVES)
    missing_curves = required - advertised
    if missing_curves:
        raise RuntimeError(
            f"server CAD renderer curve contract is {sorted(advertised)}, "
            f"required {sorted(required)}; missing {sorted(missing_curves)}"
        )
    script = render_freecad_eval_script(
        current_step=Path("contract/current.step"),
        target_step=None,
        output_step=Path("contract/result.step"),
        output_json=Path("contract/result.json"),
        cad_action={
            "operation": "JoinFeatureOperation",
            "extent_one": {"distance": {"value": 1.0}},
        },
        profile_specs=[{
            "loops": [{
                "is_outer": True,
                "profile_curves": [{
                    "type": "Line3D",
                    "start_point": {"x": 0.0, "y": 0.0, "z": 0.0},
                    "end_point": {"x": 1.0, "y": 0.0, "z": 0.0},
                }],
            }],
        }],
    )
    fragments_by_curve = {
        "Line3D": ('curve_type == "Line3D"',),
        "Circle3D": ('curve_type == "Circle3D"',),
        "Arc3D": ('curve_type == "Arc3D"',),
        "NurbsCurve3D": (
            'curve_type == "NurbsCurve3D"',
            "Part.BSplineCurve()",
            "buildFromPolesMultsKnots",
        ),
    }
    required_fragments = tuple(
        fragment
        for curve_type in sorted(required)
        for fragment in fragments_by_curve[curve_type]
    )
    missing = [fragment for fragment in required_fragments if fragment not in script]
    if missing:
        raise RuntimeError(
            f"server CAD renderer does not implement the strict curve path: {missing}"
        )
    return {
        "configured_curve_types": sorted(required),
        "renderer_curve_types": sorted(advertised),
        "disabled_curve_types": sorted(
            {"Line3D", "Circle3D", "Arc3D", "NurbsCurve3D"} - required
        ),
        "renderer_real_nurbs": "NurbsCurve3D" in required,
        "renderer_curve_replacement_allowed": False,
        "renderer_polyline_nurbs_fallback": False,
    }


def kernel_contract_report(
    freecad_cmd: str,
    timeout: int = 120,
    required_curves: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    required = normalize_profile_curve_types(
        DEFAULT_REQUIRED_CURVES if required_curves is None else required_curves
    )
    if not (shutil.which(freecad_cmd) or Path(freecad_cmd).exists()):
        raise FileNotFoundError(f"real FreeCAD command is unavailable: {freecad_cmd}")
    with tempfile.TemporaryDirectory(prefix="cad_vla_profile_preflight_") as directory:
        root = Path(directory)
        output = root / "kernel.json"
        script = root / "kernel.py"
        payload = json.dumps({"output": output.as_posix()})
        construction: list[str] = []
        result_items: list[str] = []
        if "Line3D" in required:
            construction.append(
                "line = Part.makeLine(App.Vector(0, 0, 0), App.Vector(1, 0, 0))"
            )
            result_items.append('"Line3D": not line.isNull()')
        if "Circle3D" in required:
            construction.append(
                "circle = Part.makeCircle(1.0, App.Vector(0, 0, 0), App.Vector(0, 0, 1))"
            )
            result_items.append('"Circle3D": not circle.isNull()')
        if "Arc3D" in required:
            construction.append(
                "arc = Part.Arc(App.Vector(1, 0, 0), App.Vector(0, 1, 0), App.Vector(-1, 0, 0)).toShape()"
            )
            result_items.append('"Arc3D": not arc.isNull()')
        if "NurbsCurve3D" in required:
            construction.extend([
                "spline = Part.BSplineCurve()",
                "spline.buildFromPolesMultsKnots(",
                "    [App.Vector(0, 0, 0), App.Vector(0.5, 1, 0), App.Vector(1, 0, 0)],",
                "    [3, 3], [0.0, 1.0], False, 2, [1.0, 1.0, 1.0],",
                ")",
                "nurbs = spline.toShape()",
            ])
            result_items.append('"NurbsCurve3D": not nurbs.isNull()')
        script.write_text(
            f'''import json
import FreeCAD as App
import Part

PAYLOAD = json.loads({json.dumps(payload)})
{chr(10).join(construction)}
result = {{{', '.join(result_items)}}}
with open(PAYLOAD["output"], "w", encoding="utf-8") as stream:
    json.dump(result, stream, ensure_ascii=False, indent=2)
    stream.write("\\n")
''',
            encoding="utf-8",
        )
        completed = subprocess.run(
            [freecad_cmd, script.as_posix()],
            check=False,
            capture_output=True,
            text=True,
            timeout=int(timeout),
        )
        if completed.returncode != 0 or not output.is_file():
            raise RuntimeError(
                "FreeCAD Line/Arc/Circle/NURBS kernel preflight failed: "
                f"returncode={completed.returncode}, stderr={completed.stderr[-2000:]}"
            )
        result = json.loads(output.read_text(encoding="utf-8"))
        if set(result) != set(required) or not all(bool(value) for value in result.values()):
            raise RuntimeError(f"FreeCAD curve capability mismatch: {result}")
        return {
            "freecad_cmd": freecad_cmd,
            "kernel_curve_types": sorted(result),
            "kernel_curve_construction": result,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freecad-cmd", default="freecadcmd")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--config", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve() if args.config is not None else None
    config = load_config(config_path) if config_path is not None else None
    required_curves = (
        configured_profile_curve_types(config)
        if config is not None
        else DEFAULT_REQUIRED_CURVES
    )
    replacement = configured_curve_replacement(config) if config is not None else None
    configured_contracts: dict[str, Any] = {}
    if config is not None and config_path is not None:
        vocab = FusionPointDeltaVocabulary.load(
            resolve_path(config["paths"]["vocab"], config_path)
        )
        configured_contracts = configured_causal_contract_report(config, vocab)
    report = {
        "status": "PASS",
        **runtime_api_contract_report(),
        **causal_model_api_contract_report(),
        **configured_contracts,
        **cad_length_quantization_report(),
        **renderer_contract_report(required_curves),
        **kernel_contract_report(args.freecad_cmd, args.timeout, required_curves),
        "dataset_nurbs_replacement": (
            replacement.to_dict() if replacement is not None else None
        ),
        "inference_profile_fallback_allowed": False,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
