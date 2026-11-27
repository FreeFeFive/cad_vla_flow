"""Content-addressed binding for CAD Flow training manifests and supervision.

The manifest and the small JSON contracts are hashed from their real bytes.
Large STEP/NPZ assets are deliberately not read: their SHA-256 values are
already recorded by the audited surrogate report and state descriptor, and
those embedded values become part of this contract.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from cad_vla_flow.cad_quantization import (
    CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256,
    CADQuantizationError,
    assert_cad_length_quantization_contract,
)
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT,
    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256,
)
from cad_vla_flow.fusion_profile_frame import (
    FUSION_PROFILE_COORDINATE_CONTRACT,
    FUSION_PROFILE_COORDINATE_CONTRACT_SHA256,
    FusionProfileFrameError,
    assert_fusion_profile_specs_coordinate_binding,
)

DATASET_CONTRACT_SCHEMA = "cad_vla_flow.dataset_contract.v3"
DATASET_CONTRACT_SET_SCHEMA = "cad_vla_flow.dataset_contract_set.v4"
PROFILE_TARGET_SCHEMA = "cad_vla_flow.profile_target.v6"
SURROGATE_SUPERVISION_SCHEMA = "cad_vla_flow.surrogate_supervision.v2.4"
SURROGATE_STATE_SCHEMA = "cad_vla_flow.surrogate_state.v2"

_MAX_SMALL_JSON_BYTES = 64 * 1024 * 1024
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_REPORT_ASSET_HASHES = (
    "profile_target_sha256",
    "input_current_step_sha256",
    "input_current_surface_sha256",
    "input_goal_step_sha256",
    "input_goal_surface_sha256",
    "original_next_step_sha256",
    "original_next_surface_sha256",
    "original_change_supervision_sha256",
    "state_descriptor_sha256",
    "surrogate_step_sha256",
    "surrogate_surface_sha256",
    "surrogate_delta_sha256",
)
_REQUIRED_STATE_ASSET_HASHES = ("step_sha256", "surface_point_sha256")


class DatasetContractError(ValueError):
    """Raised when a manifest or its audited supervision is not self-consistent."""


def _assert_quantization_binding(
    value: object,
    digest: object,
    *,
    label: str,
) -> None:
    try:
        assert_cad_length_quantization_contract(value, label=label)
    except CADQuantizationError as exc:
        raise DatasetContractError(str(exc)) from exc
    if digest != CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256:
        raise DatasetContractError(
            f"{label} digest is {digest!r}, expected "
            f"{CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256!r}"
        )


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_file(value: object, *, base: Path, label: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value):
        raise DatasetContractError(f"{label} is missing")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if not path.is_file():
        raise DatasetContractError(f"{label} does not exist: {path}")
    return path


def _resolve_reference(value: object, *, base: Path, label: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value):
        raise DatasetContractError(f"{label} is missing")
    path = Path(value)
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _read_small_json(path: Path, *, label: str) -> tuple[dict[str, Any], str]:
    size = path.stat().st_size
    if size > _MAX_SMALL_JSON_BYTES:
        raise DatasetContractError(
            f"{label} is {size} bytes; refusing to hash it as a small JSON contract"
        )
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetContractError(f"{label} is not valid UTF-8 JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetContractError(f"{label} must contain a JSON object: {path}")
    return value, digest


def _embedded_hashes(value: object, *, prefix: str) -> dict[str, str]:
    result: dict[str, str] = {}

    def visit(node: object, path: str) -> None:
        if isinstance(node, Mapping):
            for raw_key, child in sorted(node.items(), key=lambda item: str(item[0])):
                key = str(raw_key)
                child_path = f"{path}.{key}" if path else key
                if key == "sha256" or key.endswith("_sha256"):
                    if not isinstance(child, str) or not _SHA256_PATTERN.fullmatch(child):
                        raise DatasetContractError(
                            f"embedded asset hash {child_path} is not lowercase SHA-256"
                        )
                    result[child_path] = child
                else:
                    visit(child, child_path)
        elif isinstance(node, (list, tuple)):
            for index, child in enumerate(node):
                visit(child, f"{path}[{index}]")

    visit(value, prefix)
    return result


def _require_embedded_hashes(
    value: Mapping[str, Any], names: tuple[str, ...], *, label: str
) -> None:
    for name in names:
        digest = value.get(name)
        if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
            raise DatasetContractError(f"{label}.{name} is missing or invalid")


def _profile_binding(
    row: Mapping[str, Any],
    *,
    manifest_dir: Path,
    row_label: str,
    require_profile_assets: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    profile_value = row.get("profile_target_path")
    surrogate_value = row.get("surrogate_supervision")
    if require_profile_assets and not profile_value:
        raise DatasetContractError(f"{row_label} has no profile_target_path")
    if require_profile_assets and not isinstance(surrogate_value, Mapping):
        raise DatasetContractError(f"{row_label} has no embedded surrogate report")
    if not profile_value and surrogate_value is None:
        return None, None
    if not profile_value:
        raise DatasetContractError(f"{row_label} has surrogate supervision but no Profile target")

    profile_path = _resolve_file(
        profile_value,
        base=manifest_dir,
        label=f"{row_label}.profile_target_path",
    )
    profile, profile_sha256 = _read_small_json(
        profile_path, label=f"{row_label} Profile target"
    )
    if profile.get("schema") != PROFILE_TARGET_SCHEMA:
        raise DatasetContractError(
            f"{row_label} Profile target schema is {profile.get('schema')!r}"
        )
    if (
        profile.get("fusion_profile_coordinate_contract")
        != FUSION_PROFILE_COORDINATE_CONTRACT
        or profile.get("fusion_profile_coordinate_contract_sha256")
        != FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
    ):
        raise DatasetContractError(
            f"{row_label} Profile target Fusion coordinate contract differs"
        )
    if (
        row.get("fusion_profile_coordinate_contract")
        != FUSION_PROFILE_COORDINATE_CONTRACT
        or row.get("fusion_profile_coordinate_contract_sha256")
        != FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
    ):
        raise DatasetContractError(
            f"{row_label} manifest Fusion coordinate contract differs"
        )
    try:
        assert_fusion_profile_specs_coordinate_binding(
            profile.get("profile_specs"),
            path=f"{row_label}.profile_specs",
        )
    except FusionProfileFrameError as exc:
        raise DatasetContractError(str(exc)) from exc
    if (
        profile.get("profile_representation_contract")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        or profile.get("profile_representation_sha256")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
    ):
        raise DatasetContractError(
            f"{row_label} Profile target shared-vertex representation differs"
        )
    if (
        row.get("profile_representation_contract")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        or row.get("profile_representation_sha256")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
    ):
        raise DatasetContractError(
            f"{row_label} manifest shared-vertex representation differs"
        )
    _assert_quantization_binding(
        profile.get("cad_length_quantization"),
        profile.get("cad_length_quantization_sha256"),
        label=f"{row_label} Profile target CAD length quantization",
    )
    _assert_quantization_binding(
        row.get("cad_length_quantization"),
        row.get("cad_length_quantization_sha256"),
        label=f"{row_label} manifest CAD length quantization",
    )
    transition_id = str(row.get("transition_id") or row.get("sample_id") or "")
    if str(profile.get("transition_id") or "") != transition_id:
        raise DatasetContractError(
            f"{row_label} Profile target transition_id does not match the manifest"
        )
    profile_binding = {
        "schema": profile.get("schema"),
        "sha256": profile_sha256,
        "size_bytes": profile_path.stat().st_size,
        "profile_representation_sha256": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
        ),
        "fusion_profile_coordinate_contract_sha256": (
            FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
        ),
        "cad_length_quantization_sha256": (
            CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
        ),
    }

    if surrogate_value is None:
        return profile_binding, None
    if not isinstance(surrogate_value, Mapping):
        raise DatasetContractError(f"{row_label}.surrogate_supervision must be an object")
    report_path = _resolve_file(
        surrogate_value.get("report_path"),
        base=manifest_dir,
        label=f"{row_label}.surrogate_supervision.report_path",
    )
    report, report_sha256 = _read_small_json(
        report_path, label=f"{row_label} surrogate report"
    )
    if dict(surrogate_value) != report:
        raise DatasetContractError(
            f"{row_label} embedded surrogate report differs from {report_path}"
        )
    if report.get("schema") != SURROGATE_SUPERVISION_SCHEMA or report.get("status") != "ready":
        raise DatasetContractError(
            f"{row_label} surrogate report is not ready {SURROGATE_SUPERVISION_SCHEMA}"
        )
    _assert_quantization_binding(
        report.get("cad_length_quantization"),
        report.get("cad_length_quantization_sha256"),
        label=f"{row_label} surrogate report CAD length quantization",
    )
    if (
        report.get("profile_representation_contract")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        or report.get("profile_representation_sha256")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
    ):
        raise DatasetContractError(
            f"{row_label} surrogate report shared-vertex representation differs"
        )
    if str(report.get("transition_id") or "") != transition_id:
        raise DatasetContractError(
            f"{row_label} surrogate report transition_id does not match the manifest"
        )
    recorded_report_path = _resolve_reference(
        report.get("report_path"),
        base=manifest_dir,
        label=f"{row_label} report.report_path",
    )
    if recorded_report_path != report_path:
        raise DatasetContractError(f"{row_label} surrogate report_path is self-inconsistent")
    recorded_profile_path = _resolve_reference(
        report.get("profile_target_path"),
        base=manifest_dir,
        label=f"{row_label} report.profile_target_path",
    )
    if recorded_profile_path != profile_path:
        raise DatasetContractError(f"{row_label} surrogate report references another Profile target")
    _require_embedded_hashes(
        report, _REQUIRED_REPORT_ASSET_HASHES, label=f"{row_label}.surrogate_report"
    )
    if report["profile_target_sha256"] != profile_sha256:
        raise DatasetContractError(
            f"{row_label} Profile target bytes do not match surrogate report SHA-256"
        )

    state_path = _resolve_file(
        report.get("state_descriptor_path"),
        base=report_path.parent,
        label=f"{row_label}.state_descriptor_path",
    )
    state, state_sha256 = _read_small_json(
        state_path, label=f"{row_label} surrogate state descriptor"
    )
    if state.get("schema") != SURROGATE_STATE_SCHEMA:
        raise DatasetContractError(
            f"{row_label} surrogate state schema is {state.get('schema')!r}"
        )
    _assert_quantization_binding(
        state.get("cad_length_quantization"),
        state.get("cad_length_quantization_sha256"),
        label=f"{row_label} surrogate state CAD length quantization",
    )
    if (
        state.get("profile_representation_contract")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        or state.get("profile_representation_sha256")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
    ):
        raise DatasetContractError(
            f"{row_label} surrogate state shared-vertex representation differs"
        )
    if str(state.get("transition_id") or "") != transition_id:
        raise DatasetContractError(
            f"{row_label} surrogate state transition_id does not match the manifest"
        )
    _require_embedded_hashes(
        state, _REQUIRED_STATE_ASSET_HASHES, label=f"{row_label}.surrogate_state"
    )
    if report["state_descriptor_sha256"] != state_sha256:
        raise DatasetContractError(
            f"{row_label} state descriptor bytes do not match surrogate report SHA-256"
        )
    if report["surrogate_step_sha256"] != state["step_sha256"] or report[
        "surrogate_surface_sha256"
    ] != state["surface_point_sha256"]:
        raise DatasetContractError(
            f"{row_label} surrogate report/state asset hashes are inconsistent"
        )
    next_state = row.get("next")
    if not isinstance(next_state, Mapping):
        raise DatasetContractError(f"{row_label}.next must be an object")
    row_next_step = _resolve_reference(
        next_state.get("step_path"), base=manifest_dir, label=f"{row_label}.next.step_path"
    )
    state_next_step = _resolve_reference(
        state.get("step_path"), base=state_path.parent, label=f"{row_label}.state.step_path"
    )
    row_next_surface = _resolve_reference(
        next_state.get("surface_point_path"),
        base=manifest_dir,
        label=f"{row_label}.next.surface_point_path",
    )
    state_next_surface = _resolve_reference(
        state.get("surface_point_path"),
        base=state_path.parent,
        label=f"{row_label}.state.surface_point_path",
    )
    if row_next_step != state_next_step or row_next_surface != state_next_surface:
        raise DatasetContractError(
            f"{row_label} manifest next assets differ from the audited surrogate state"
        )
    report_next_step = _resolve_reference(
        report.get("surrogate_step_path"),
        base=report_path.parent,
        label=f"{row_label}.report.surrogate_step_path",
    )
    report_next_surface = _resolve_reference(
        report.get("surrogate_surface_path"),
        base=report_path.parent,
        label=f"{row_label}.report.surrogate_surface_path",
    )
    row_delta = _resolve_reference(
        row.get("change_supervision_path"),
        base=manifest_dir,
        label=f"{row_label}.change_supervision_path",
    )
    report_delta = _resolve_reference(
        report.get("surrogate_delta_path"),
        base=report_path.parent,
        label=f"{row_label}.report.surrogate_delta_path",
    )
    if (
        report_next_step != state_next_step
        or report_next_surface != state_next_surface
        or report_delta != row_delta
    ):
        raise DatasetContractError(
            f"{row_label} surrogate report paths differ from manifest/state paths"
        )

    embedded = {
        **_embedded_hashes(report, prefix="surrogate_report"),
        **_embedded_hashes(state, prefix="surrogate_state"),
    }
    surrogate_binding = {
        "schema": report.get("schema"),
        "status": report.get("status"),
        "run_id": report.get("run_id"),
        "report_sha256": report_sha256,
        "report_size_bytes": report_path.stat().st_size,
        "state_descriptor_sha256": state_sha256,
        "state_descriptor_size_bytes": state_path.stat().st_size,
        "profile_representation_sha256": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
        ),
        "cad_length_quantization_sha256": (
            CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
        ),
        "embedded_supervision_asset_sha256": dict(sorted(embedded.items())),
    }
    return profile_binding, surrogate_binding


def build_dataset_contract(
    manifest: Path,
    *,
    require_profile_assets: bool,
) -> dict[str, Any]:
    """Hash one manifest and every small supervision contract it references."""

    manifest = Path(manifest).resolve()
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    manifest_sha256 = _file_sha256(manifest)
    rows: list[dict[str, Any]] = []
    with manifest.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetContractError(
                    f"manifest line {line_number} is invalid JSON: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise DatasetContractError(
                    f"manifest line {line_number} must contain a JSON object"
                )
            transition_id = str(
                row.get("transition_id") or row.get("sample_id") or f"line:{line_number}"
            )
            row_label = f"manifest line {line_number} ({transition_id})"
            profile, surrogate = _profile_binding(
                row,
                manifest_dir=manifest.parent,
                row_label=row_label,
                require_profile_assets=require_profile_assets,
            )
            rows.append({
                "line_number": line_number,
                "sample_id": str(row.get("sample_id") or ""),
                "transition_id": transition_id,
                "profile_target": profile,
                "surrogate_supervision": surrogate,
            })
    if not rows:
        raise DatasetContractError(f"manifest contains no rows: {manifest}")
    payload: dict[str, Any] = {
        "schema": DATASET_CONTRACT_SCHEMA,
        "manifest_sha256": manifest_sha256,
        "manifest_size_bytes": manifest.stat().st_size,
        "row_count": len(rows),
        "require_profile_assets": bool(require_profile_assets),
        "rows": rows,
    }
    return {**payload, "contract_sha256": _canonical_sha256(payload)}


def _validated_contract(value: object, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise DatasetContractError(f"{label} is missing")
    contract = dict(value)
    if contract.get("schema") != DATASET_CONTRACT_SCHEMA:
        raise DatasetContractError(
            f"{label} schema is {contract.get('schema')!r}, expected {DATASET_CONTRACT_SCHEMA!r}"
        )
    claimed = contract.pop("contract_sha256", None)
    actual = _canonical_sha256(contract)
    if claimed != actual:
        raise DatasetContractError(
            f"{label} internal digest mismatch: claimed={claimed!r}, actual={actual}"
        )
    return {**contract, "contract_sha256": actual}


def assert_dataset_contract(
    expected: object,
    current: object,
    *,
    label: str,
) -> None:
    """Require byte- and audit-exact equality between two dataset contracts."""

    expected_value = _validated_contract(expected, label=f"checkpoint {label}")
    current_value = _validated_contract(current, label=f"current {label}")
    if expected_value != current_value:
        raise DatasetContractError(
            f"{label} dataset contract mismatch: "
            f"checkpoint={expected_value['contract_sha256']}, "
            f"current={current_value['contract_sha256']}; "
            f"checkpoint_manifest={expected_value.get('manifest_sha256')}, "
            f"current_manifest={current_value.get('manifest_sha256')}"
        )


def build_dataset_contract_set(
    train_manifest: Path,
    val_manifest: Path,
    *,
    require_profile_assets: bool,
    test_manifest: Path | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": DATASET_CONTRACT_SET_SCHEMA,
        "train": build_dataset_contract(
            train_manifest, require_profile_assets=require_profile_assets
        ),
        "val": build_dataset_contract(
            val_manifest, require_profile_assets=require_profile_assets
        ),
    }
    if test_manifest is not None:
        payload["test"] = build_dataset_contract(
            test_manifest, require_profile_assets=require_profile_assets
        )
    return {**payload, "contract_set_sha256": _canonical_sha256(payload)}


def assert_dataset_contract_set(expected: object, current: object) -> None:
    if not isinstance(expected, Mapping) or not isinstance(current, Mapping):
        raise DatasetContractError("train/val/test dataset contract set is missing")
    expected_value = dict(expected)
    current_value = dict(current)
    for label, value in (("checkpoint", expected_value), ("current", current_value)):
        if value.get("schema") != DATASET_CONTRACT_SET_SCHEMA:
            raise DatasetContractError(
                f"{label} dataset contract set schema is {value.get('schema')!r}"
            )
        claimed = value.pop("contract_set_sha256", None)
        actual = _canonical_sha256(value)
        if claimed != actual:
            raise DatasetContractError(
                f"{label} dataset contract set internal digest mismatch: "
                f"claimed={claimed!r}, actual={actual}"
            )
        value["contract_set_sha256"] = actual
    if expected_value != current_value:
        raise DatasetContractError(
            "train/val/test dataset contract set mismatch: "
            f"checkpoint={expected_value['contract_set_sha256']}, "
            f"current={current_value['contract_set_sha256']}"
        )


__all__ = [
    "DATASET_CONTRACT_SCHEMA",
    "DATASET_CONTRACT_SET_SCHEMA",
    "DatasetContractError",
    "assert_dataset_contract",
    "assert_dataset_contract_set",
    "build_dataset_contract",
    "build_dataset_contract_set",
]
