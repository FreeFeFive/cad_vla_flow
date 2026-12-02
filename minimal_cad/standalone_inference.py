"""Observation and execution adapters for user-supplied CAD, clouds and text."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import torch

from minimal_cad.data import configure_legacy
from minimal_cad.io import atomic_json, digest
from minimal_cad.language import encode_fixed_scale_text
from minimal_cad.runtime import freecad_environment


def load_cloud(path):
    """Read millimetre coordinates and optional normals, without CAD labels."""
    path = Path(path)
    normals = None
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            key = "points" if "points" in archive else "xyz"
            points = archive[key].copy()
            if "normals" in archive:
                normals = archive["normals"].copy()
    elif path.suffix.lower() in (".ply", ".pcd"):
        import open3d as o3d

        cloud = o3d.io.read_point_cloud(str(path))
        points = np.asarray(cloud.points).copy()
        if cloud.has_normals():
            normals = np.asarray(cloud.normals).copy()
    else:
        data = (
            np.load(path, allow_pickle=False)
            if path.suffix.lower() == ".npy"
            else np.loadtxt(
                path, delimiter="," if path.suffix.lower() == ".csv" else None
            )
        )
        if data.ndim != 2 or data.shape[1] not in (3, 6):
            raise ValueError(f"{path}: 需要N×3坐标或N×6坐标和法向")
        points = data[:, :3]
        if data.shape[1] == 6:
            normals = data[:, 3:]
    points = np.asarray(points, dtype=np.float32)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 3
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"{path}: 点云需包含至少3个有限的三维点")
    if normals is not None:
        normals = np.asarray(normals, dtype=np.float32)
        if normals.shape != points.shape or not np.isfinite(normals).all():
            raise ValueError(f"{path}: 法向需与点坐标同形状且为有限值")
        lengths = np.linalg.norm(normals, axis=1)
        if np.any(lengths <= 1e-8):
            raise ValueError(f"{path}: 法向含零向量；请提供有效法向或省略法向")
        normals = normals / lengths[:, None]
    return {"points": points, "normals": normals}


def sample_cloud(cloud, count, rng):
    points = cloud["points"]
    indices = (slice(None) if count is None else
               rng.choice(len(points), count, replace=len(points) < count))
    if cloud["normals"] is not None:
        return points[indices], cloud["normals"][indices], "provided"
    # Estimate only the selected points' normals using the full cloud.
    from scipy.spatial import cKDTree

    neighbours = cKDTree(points).query(points[indices], k=min(24, len(points)))[1]
    local = points[neighbours].astype(np.float64)
    local -= local.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", local, local)
    values, vectors = np.linalg.eigh(covariance)
    if np.any(values[:, 1] <= 1e-16):
        raise ValueError("点云局部邻域退化，无法估计法向；请提供带法向的点云")
    normals = vectors[:, :, 0]
    outward = points[indices] - points.mean(axis=0)
    normals[(normals * outward).sum(axis=1) < 0] *= -1
    return (
        points[indices],
        normals.astype(np.float32),
        "estimated_PCA_outward_from_cloud_centroid",
    )


def encode_instruction(text, spec):
    contract = spec["language_contract"]
    ids, mask = encode_fixed_scale_text(text, contract["vocab"], contract["max_tokens"])
    words = re.findall(r"[a-z0-9]+", text.lower())
    known = set(contract["vocab"]) - {"<pad>", "<unk>"}
    if not any(word in known for word in words):
        raise ValueError(
            "该权重使用有限英文词表，文本没有可识别的词；例如："
            "create one circular profile on the selected support face and extrude it"
        )
    return {
        "language_token_ids": torch.tensor(ids),
        "language_token_mask": torch.tensor(mask),
    }, {
        "text": text,
        "vocab_size": len(contract["vocab"]),
        "token_ids": ids,
        "unknown_words": [word for word in words if word not in known],
        "truncated": len(words) > int(contract["max_tokens"]) - 1,
        "tokenizer": contract["tokenizer"],
        "general_language_model": False,
    }


def prepare_current_step(current_step, output, freecad_cmd, seed, timeout):
    directory = Path(output) / "current_geometry"
    directory.mkdir(exist_ok=False)
    request = {
        "current_step": str(current_step),
        "output_dir": str(directory),
        "seed": seed,
    }
    atomic_json(directory / "request.json", request)
    worker = Path(__file__).resolve().parents[1] / "tools/standalone_step_worker.py"
    # FreeCAD treats extra positional arguments as documents to open.
    # Pass the structured request via the worker's environment instead.
    result = subprocess.run(
        [str(freecad_cmd), str(worker)],
        env={
            **freecad_environment(),
            "CAD_AUTONOMOUS_INFERENCE_REQUEST": str(directory / "request.json"),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    (directory / "stdout.log").write_text(result.stdout, encoding="utf-8")
    (directory / "stderr.log").write_text(result.stderr, encoding="utf-8")
    response = directory / "response.json"
    payload = json.loads(response.read_text()) if response.is_file() else {}
    if result.returncode or payload.get("status") != "COMPLETE":
        raise RuntimeError(
            f"当前STEP几何提取失败：{payload.get('error', result.stderr[-1500:])}；日志：{directory}"
        )
    if payload["step_sha256"] != digest(current_step):
        raise ValueError("提取期间当前STEP文件发生变化")
    return payload


def build_observation(current, target, geometry, frontend_config, seed, *, full_cloud=False):
    """Cloud features use supplied clouds; entity candidates use only current STEP."""
    configure_legacy()
    from cad_foundation.vla.point_delta import load_surface_points, point_cloud_scale
    from cad_vla_flow.dataset import (
        aggregate_face_entities,
        pointercad_brep_tensors,
        support_plane_from_entity,
    )

    data = frontend_config["data"]
    count, capacity = int(data["num_points"]), int(data["max_entities"])
    if count != 512:
        raise ValueError("当前冻结前端契约要求每路512点")
    center = (
        (target["points"].min(axis=0) + target["points"].max(axis=0)) * 0.5
    ).astype(np.float32)
    scale = float(np.float32(point_cloud_scale(target["points"])))
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("目标点云的包围盒尺度无效")
    item, normal_sources = {}, {}
    rng = np.random.default_rng(seed)
    for prefix, cloud in (("current", current), ("goal", target)):
        points, normals, method = sample_cloud(cloud, None if full_cloud else count, rng)
        item[prefix + "_points"] = torch.from_numpy(
            ((points - center) / scale).astype(np.float32)
        )
        item[prefix + "_normals"] = torch.from_numpy(normals.astype(np.float32))
        if full_cloud:
            item[prefix + "_point_mask"] = torch.ones(len(points), dtype=torch.bool)
        normal_sources[prefix] = method
    item.update(
        point_mask=torch.ones(len(item["current_points"]), dtype=torch.bool),
        normalization_center=torch.from_numpy(center),
        normalization_scale=torch.tensor(scale),
    )
    # Surface IDs are extracted from the same STEP as the face/edge grids.
    surface = load_surface_points(Path(geometry["surface"]))
    features, mask, entities = aggregate_face_entities(
        surface,
        center=center,
        scale=scale,
        max_entities=capacity,
        feature_dim=int(data["entity_feature_dim"]),
    )
    pointer = np.array(
        [
            e["entity_type"] == "construction_plane" or e["surface_type_id"] == 0
            for e in entities
        ]
        + [False] * (capacity - len(entities)),
        dtype=np.bool_,
    )
    item.update(
        entity_features=torch.from_numpy(features),
        entity_mask=torch.from_numpy(mask),
        pointer_mask=torch.from_numpy(pointer),
    )
    grids = pointercad_brep_tensors(
        Path(geometry["brep"]),
        entities,
        center=center,
        scale=scale,
        max_entities=capacity,
        max_edges=int(data["pointercad_max_edges"]),
    )
    for key, value in zip(
        (
            "pointercad_face_grids",
            "pointercad_face_mask",
            "pointercad_edge_grids",
            "pointercad_edge_faces",
            "pointercad_edge_mask",
            "pointercad_edge_reverse_index",
        ),
        grids,
    ):
        item[key] = torch.from_numpy(value)
    item.update(
        operation_executable_mask=torch.tensor([False, False, True, True, False]),
        extent_executable_mask=torch.tensor([False, True, False, False]),
        extent_direction_compatibility=torch.tensor(
            [[False] * 4, [False, True, True, False], [False] * 4, [False] * 4]
        ),
        extent_distance_valid=torch.tensor([False, True, False, False]),
    )
    metadata = {
        "sample_id": "user_input",
        "scale_mm": scale,
        "normalization_center": center.tolist(),
        "entities": entities,
        "candidate_planes": [
            support_plane_from_entity(e).to_dict() if pointer[i] else None
            for i, e in enumerate(entities)
        ],
        "current_step": geometry["current_step"],
        "normals": normal_sources,
        "current_geometry_source": "supplied_STEP",
        "point_cloud_source": "supplied_point_clouds",
    }
    return item, metadata


def execute_without_target(row, prediction, spec, output, freecad_cmd, timeout):
    """Compile and execute once. No target STEP or comparison geometry is supplied."""
    configure_legacy()
    from cad_foundation.vla.executor import ExecutionContext

    from minimal_cad.cad_validation import compile_prediction, verify_binding
    from minimal_cad.sketch_executor import SketchFreeCADExecutor

    compiled, ir, schema = compile_prediction(row, prediction, {"spec": spec})
    atomic_json(
        Path(output) / "action.json",
        {
            "schema": schema.to_dict(),
            "compiled_action": compiled.to_json(),
            "action_ir": ir.to_json(),
        },
    )
    verify_binding(compiled, ir)
    executor = SketchFreeCADExecutor(
        freecad_cmd=str(freecad_cmd),
        timeout=timeout,
        tessellation_tolerance=0.2,
        point_sample_count=4096,
        allowed_curve_types=("Line3D", "Circle3D", "Arc3D"),
    )
    context = ExecutionContext(
        current_step=Path(row["metadata"]["current_step"]),
        goal_step=None,
        output_root=Path(output) / "cad",
        entities=row["metadata"]["entities"],
        metadata={"source": "user_inputs", "target_STEP_used": False},
    )
    result = executor.execute(
        compiled, ir, context, candidate_id="prediction"
    ).to_json()
    result["total_score"] = None
    result["quality_against_target_STEP"] = "not_available_target_STEP_not_required"
    atomic_json(Path(output) / "execution.json", result)
    return result
