"""Export FllumaOne feature-prefix states in a Fusion360-like layout.

This script turns each FllumaOne sample into per-step CAD state assets:

    reconstruction/<state_id>.step
    reconstruction/<state_id>.obj        (best effort)
    reconstruction/<state_id>.png        (point-cloud preview)
    point_clouds/<state_id>.points.json
    manifests/fllumaone_<split>_states.jsonl
    manifests/fllumaone_<split>_transitions.jsonl

It must be run in an environment that can import the Flluma runtime:

    from flluma.api.part import Part

The released FllumaOne-100K package contains final STEP/point-cloud assets and
feature_tree.json files, but it does not contain pre-exported intermediate
state geometry. The intermediate states are generated here by truncating each
feature tree to prefixes and replaying those prefixes through Flluma.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from time import monotonic
from typing import Any

from tqdm import tqdm


def add_flluma_source(path: Path | None) -> None:
    sources: list[Path] = []
    if path is not None:
        sources.append(path)
    for env_name in ("FLLUMA_PYTHON_SOURCE", "FLLUMA_BINDINGS_SOURCE"):
        env_value = os.environ.get(env_name)
        if env_value:
            sources.append(Path(env_value))
    for source in sources:
        if source.exists():
            text = source.as_posix()
            if text not in sys.path:
                sys.path.insert(0, text)


def import_flluma_part() -> type[Any]:
    try:
        import _flluma  # type: ignore[import-not-found]  # noqa: F401
        from flluma.api.part import Part  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - depends on external runtime.
        raise RuntimeError(
            "Could not import flluma.api.part.Part. Run this script with the "
            "Flluma runtime, or set --flluma-source / FLLUMA_PYTHON_SOURCE to "
            "the directory containing the flluma Python package and _flluma "
            "C++ bindings."
        ) from exc
    return Part


def find_default_flluma_cli() -> Path | None:
    env_value = os.environ.get("FLLUMA_CLI")
    if env_value:
        path = Path(env_value)
        if path.exists():
            return path
    runtime_root = os.environ.get("FLLUMA_RUNTIME_ROOT")
    roots = [Path(runtime_root)] if runtime_root else []
    source = os.environ.get("FLLUMA_PYTHON_SOURCE")
    if source:
        source_path = Path(source)
        roots.extend([source_path.parent, source_path.parent.parent])
    names = ("FllumaCLI", "flluma-cli", "flluma", "Flluma")
    for root in roots:
        if not root.exists():
            continue
        for name in names:
            candidate = root / name
            if candidate.exists():
                return candidate
    return None


def run_flluma_cli_export(
    *,
    flluma_cli: Path,
    cli_script: Path,
    prefix_tree_path: Path,
    step_path: Path,
    ply_path: Path,
    obj_path: Path,
    export_obj: bool,
    point_count: int,
    result_path: Path,
) -> dict[str, Any]:
    env = os.environ.copy()
    env.update(
        {
            "FLLUMA_PREFIX_TREE": prefix_tree_path.as_posix(),
            "FLLUMA_STEP_OUT": step_path.as_posix(),
            "FLLUMA_PLY_OUT": ply_path.as_posix(),
            "FLLUMA_OBJ_OUT": obj_path.as_posix(),
            "FLLUMA_EXPORT_OBJ": "1" if export_obj else "0",
            "FLLUMA_POINT_COUNT": str(point_count),
            "FLLUMA_RESULT_JSON": result_path.as_posix(),
        }
    )
    command_variants = [
        [flluma_cli.as_posix(), cli_script.as_posix()],
        [flluma_cli.as_posix(), "run", cli_script.as_posix()],
        [flluma_cli.as_posix(), "python", cli_script.as_posix()],
        [flluma_cli.as_posix(), "exec", cli_script.as_posix()],
        [flluma_cli.as_posix(), "--script", cli_script.as_posix()],
    ]
    attempts: list[dict[str, Any]] = []
    for command in command_variants:
        result_path.unlink(missing_ok=True)
        completed = subprocess.run(
            command,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        result: dict[str, Any] = {}
        if result_path.exists():
            try:
                result = load_json(result_path)
            except Exception:
                result = {}
        attempts.append(
            {
                "command": command,
                "returncode": completed.returncode,
                "stdout_tail": completed.stdout[-1200:],
                "stderr_tail": completed.stderr[-1200:],
                "result": result,
            }
        )
        if completed.returncode == 0 and result.get("ok") and step_path.exists() and ply_path.exists():
            return result

    raise RuntimeError(
        "Flluma CLI export failed for "
        f"{prefix_tree_path.name}. Tried {len(command_variants)} command variants:\n"
        f"{json.dumps(attempts, ensure_ascii=False, indent=2)}"
    )


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def progress_write(message: str) -> None:
    tqdm.write(message)


def rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def split_sample_dirs(dataset_root: Path, split: str) -> list[Path]:
    split_path = dataset_root / "splits" / f"{split}.txt"
    if not split_path.exists():
        raise FileNotFoundError(split_path)
    rows: list[Path] = []
    with split_path.open("r", encoding="utf-8") as f:
        for line in f:
            item = line.strip()
            if item:
                rows.append(dataset_root / item)
    return rows


def select_shard(items: list[Path], shard_index: int, num_shards: int) -> list[Path]:
    if num_shards <= 1:
        return items
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index must be in [0, {num_shards}), got {shard_index}")
    return [item for index, item in enumerate(items) if index % num_shards == shard_index]


def feature_sort_key(feature: dict[str, Any]) -> tuple[int, str]:
    order = feature.get("rebuild_order")
    try:
        order_int = int(order)
    except Exception:
        order_int = 10**9
    return order_int, str(feature.get("id") or feature.get("name") or "")


def feature_op(feature: dict[str, Any]) -> str:
    if feature.get("op"):
        return str(feature["op"])
    if feature.get("type"):
        return "OP_" + str(feature["type"]).upper()
    return "OP_UNKNOWN"


def feature_entity_type(feature: dict[str, Any]) -> str:
    return str(feature.get("type") or feature.get("op") or "FllumaFeature")


def feature_text(sample_id: str, category: str, feature: dict[str, Any], step_index: int, total_steps: int) -> str:
    op = feature_op(feature)
    semantic = feature.get("semantic_type") or feature.get("role") or "feature"
    return (
        f"FllumaOne intermediate CAD state {step_index}/{total_steps} for {sample_id} "
        f"({category}) after {op} {semantic}."
    )


def prefix_tree(tree: dict[str, Any], features: list[dict[str, Any]], prefix_count: int) -> dict[str, Any]:
    out = deepcopy(tree)
    out["features"] = deepcopy(features[:prefix_count])
    out["prefix_feature_count"] = prefix_count
    out["source_sample_id"] = tree.get("sample_id")
    # Remove fields that some runtimes may treat as validation snapshots for the
    # full tree instead of the prefix.
    for key in ("validation", "validation_report", "topology_audit", "output_topology"):
        out.pop(key, None)
    return out


def call_export(part: Any, path: Path, *, point_count: int | None = None) -> bool:
    """Best-effort export across minor Flluma API variants."""
    path.parent.mkdir(parents=True, exist_ok=True)
    method_names = ("export", "save", "write", "to_file")
    kwargs_options: list[dict[str, Any]] = [{}]
    if point_count is not None:
        kwargs_options = [
            {"point_count": point_count, "ascii": True},
            {"point_count": point_count, "binary": False},
            {"point_count": point_count},
            {"num_points": point_count, "ascii": True},
            {"num_points": point_count, "binary": False},
            {"num_points": point_count},
            {"n_points": point_count},
            {},
        ]
    for name in method_names:
        method = getattr(part, name, None)
        if method is None:
            continue
        for kwargs in kwargs_options:
            try:
                result = method(path.as_posix(), **kwargs)
                if result is not False and path.exists() and path.stat().st_size > 0:
                    return True
            except TypeError:
                continue
            except Exception:
                continue

    suffix = path.suffix.lower().lstrip(".")
    specific_names = (
        f"export_{suffix}",
        f"save_{suffix}",
        f"write_{suffix}",
        f"to_{suffix}",
        f"export{suffix.upper()}",
        f"export{suffix.capitalize()}",
    )
    for name in specific_names:
        method = getattr(part, name, None)
        if method is None:
            continue
        try:
            result = method(path.as_posix())
            if result is not False and path.exists() and path.stat().st_size > 0:
                return True
        except Exception:
            continue
    return path.exists() and path.stat().st_size > 0


def points_from_part(part: Any, point_count: int) -> list[list[float]] | None:
    method_names = (
        "sample_points",
        "sample_point_cloud",
        "sample_surface_points",
        "to_point_cloud",
        "point_cloud",
    )
    for name in method_names:
        method = getattr(part, name, None)
        if method is None:
            continue
        for args, kwargs in (
            ((point_count,), {}),
            ((), {"point_count": point_count}),
            ((), {"num_points": point_count}),
            ((), {"n_points": point_count}),
            ((), {}),
        ):
            try:
                payload = method(*args, **kwargs)
            except TypeError:
                continue
            except Exception:
                continue
            points = normalize_points_payload(payload)
            if points:
                return points[:point_count]
    return None


def normalize_points_payload(payload: Any) -> list[list[float]]:
    if payload is None:
        return []
    if isinstance(payload, dict):
        for key in ("points", "vertices", "xyz"):
            if key in payload:
                return normalize_points_payload(payload[key])
        return []
    try:
        import numpy as np

        if isinstance(payload, np.ndarray):
            array = payload
        elif hasattr(payload, "points"):
            return normalize_points_payload(getattr(payload, "points"))
        else:
            array = np.asarray(payload)
        if array.ndim != 2 or array.shape[-1] < 3:
            return []
        return [[float(v) for v in row[:3]] for row in array]
    except Exception:
        return []


def parse_ascii_ply_points(path: Path) -> list[list[float]]:
    with path.open("rb") as f:
        header_lines: list[str] = []
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Invalid PLY header: {path}")
            line = raw.decode("utf-8", errors="replace").strip()
            header_lines.append(line)
            if line == "end_header":
                break
        if not header_lines or header_lines[0] != "ply":
            raise ValueError(f"Not a PLY file: {path}")
        if "format ascii" not in "\n".join(header_lines[:5]):
            raise ValueError(f"Only ASCII PLY point clouds are supported for now: {path}")
        vertex_count = 0
        for line in header_lines:
            parts = line.split()
            if len(parts) == 3 and parts[0] == "element" and parts[1] == "vertex":
                vertex_count = int(parts[2])
                break
        points: list[list[float]] = []
        for _ in range(vertex_count):
            line = f.readline().decode("utf-8", errors="replace").strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            points.append([float(parts[0]), float(parts[1]), float(parts[2])])
        return points


def load_npz_points(path: Path) -> list[list[float]]:
    import numpy as np

    payload = np.load(path)
    points = payload["points"]
    return [[float(v) for v in row[:3]] for row in points]


def write_points_json(path: Path, points: list[list[float]], sample_id: str) -> None:
    if not points:
        raise ValueError(f"No points to write for {sample_id}")
    write_json(path, {"sample_id": sample_id, "points": points})


def render_points_png(points: list[list[float]], path: Path, size: int = 512) -> None:
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(img)
    if not points:
        img.save(path)
        return

    projected: list[tuple[float, float, float]] = []
    sqrt2 = math.sqrt(2.0)
    sqrt6 = math.sqrt(6.0)
    for x, y, z in points:
        # Simple isometric-like projection, enough for dataset preview images.
        u = (x - y) / sqrt2
        v = (x + y - 2.0 * z) / sqrt6
        projected.append((u, v, z))
    min_u = min(item[0] for item in projected)
    max_u = max(item[0] for item in projected)
    min_v = min(item[1] for item in projected)
    max_v = max(item[1] for item in projected)
    min_z = min(item[2] for item in projected)
    max_z = max(item[2] for item in projected)
    span_u = max(max_u - min_u, 1.0e-6)
    span_v = max(max_v - min_v, 1.0e-6)
    span_z = max(max_z - min_z, 1.0e-6)
    scale = 0.86 * min(size / span_u, size / span_v)
    cx = size * 0.5
    cy = size * 0.5
    radius = max(1, size // 220)
    for u, v, z in sorted(projected, key=lambda item: item[2]):
        px = int(cx + (u - (min_u + max_u) * 0.5) * scale)
        py = int(cy - (v - (min_v + max_v) * 0.5) * scale)
        shade = int(70 + 150 * ((z - min_z) / span_z))
        color = (shade, min(255, shade + 20), min(255, shade + 36))
        draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=color)
    img.save(path)


def read_descriptions(sample_dir: Path) -> dict[str, Any]:
    path = sample_dir / "text" / "descriptions.json"
    if not path.exists():
        return {}
    return load_json(path)


def sample_condition_text(descriptions: dict[str, Any], fallback: str) -> str:
    prompts = descriptions.get("instruction_variants") or []
    if prompts and isinstance(prompts[0], dict) and prompts[0].get("input"):
        return str(prompts[0]["input"])
    captions = descriptions.get("caption_variants") or []
    if captions:
        return str(captions[0])
    return fallback


def export_sample(
    *,
    sample_dir: Path,
    out_root: Path,
    workspace_root: Path,
    split: str,
    part_cls: type[Any] | None,
    flluma_cli: Path | None,
    cli_script: Path,
    point_count: int,
    image_size: int,
    skip_existing: bool,
    keep_prefix_trees: bool,
    export_obj: bool,
    progress: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    tree_path = sample_dir / "feature_tree.json"
    if not tree_path.exists():
        raise FileNotFoundError(tree_path)
    tree = load_json(tree_path)
    sample_id = str(tree.get("sample_id") or sample_dir.name)
    category = str(tree.get("category") or "")
    features = sorted(list(tree.get("features") or []), key=feature_sort_key)
    descriptions = read_descriptions(sample_dir)
    total_steps = len(features)
    if total_steps <= 0:
        return [], [], {"sample_id": sample_id, "status": "skipped_empty_features"}

    state_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    reconstruction_dir = out_root / "reconstruction"
    point_dir = out_root / "point_clouds"
    debug_tree_dir = out_root / "prefix_feature_trees" / sample_id

    with tempfile.TemporaryDirectory(prefix=f"flluma_{sample_id}_") as tmp_text:
        tmp_dir = Path(tmp_text)
        feature_iter = tqdm(
            features,
            total=total_steps,
            desc=f"{split}:{sample_id}",
            dynamic_ncols=True,
            leave=False,
            disable=not progress,
        )
        for prefix_count, feature in enumerate(feature_iter, start=1):
            is_goal_state = prefix_count == total_steps
            state_id = sample_id if is_goal_state else f"{sample_id}_{prefix_count:04d}"
            step_path = reconstruction_dir / f"{state_id}.step"
            obj_path = reconstruction_dir / f"{state_id}.obj"
            ply_path = reconstruction_dir / f"{state_id}.ply"
            png_path = reconstruction_dir / f"{state_id}.png"
            points_path = point_dir / f"{state_id}.points.json"
            state_start = monotonic()

            required_outputs = [step_path, png_path, points_path]
            cached = skip_existing and all(path.exists() and path.stat().st_size > 0 for path in required_outputs)
            if progress:
                feature_iter.set_postfix_str(f"{prefix_count}/{total_steps} {state_id} {'cached' if cached else 'export'}")
            if cached:
                pass
            else:
                prefix_payload = prefix_tree(tree, features, prefix_count)
                prefix_tree_path = tmp_dir / f"{state_id}.feature_tree.json"
                write_json(prefix_tree_path, prefix_payload)
                if keep_prefix_trees:
                    write_json(debug_tree_dir / f"{state_id}.feature_tree.json", prefix_payload)

                if part_cls is not None:
                    part = part_cls.from_feature_tree(prefix_tree_path)
                    if not call_export(part, step_path):
                        raise RuntimeError(f"Could not export STEP for {state_id}")
                    if export_obj:
                        call_export(part, obj_path)
                elif flluma_cli is not None:
                    run_flluma_cli_export(
                        flluma_cli=flluma_cli,
                        cli_script=cli_script,
                        prefix_tree_path=prefix_tree_path,
                        step_path=step_path,
                        ply_path=ply_path,
                        obj_path=obj_path,
                        export_obj=export_obj,
                        point_count=point_count,
                        result_path=tmp_dir / f"{state_id}.flluma_export.json",
                    )
                else:
                    raise RuntimeError("Neither direct Flluma Python bindings nor --flluma-cli are available.")
                points: list[list[float]]
                sampled = points_from_part(part, point_count) if part_cls is not None else None
                if sampled:
                    points = sampled
                elif part_cls is not None and call_export(part, ply_path, point_count=point_count):
                    points = parse_ascii_ply_points(ply_path)
                elif ply_path.exists() and ply_path.stat().st_size > 0:
                    points = parse_ascii_ply_points(ply_path)
                elif is_goal_state and (sample_dir / "point_cloud.npz").exists():
                    # Fallback only for the final state; intermediate states
                    # must come from replayed geometry.
                    points = load_npz_points(sample_dir / "point_cloud.npz")
                else:
                    raise RuntimeError(f"Could not export or parse point cloud for {state_id}")
                write_points_json(points_path, points, state_id)
                render_points_png(points, png_path, size=image_size)
            if progress:
                feature_iter.set_postfix_str(
                    f"{prefix_count}/{total_steps} {state_id} {'cached' if cached else 'done'} {monotonic() - state_start:.1f}s"
                )

            row = {
                "sample_id": state_id,
                "design_id": sample_id,
                "split": split,
                "timeline": prefix_count,
                "sequence_index": prefix_count,
                "entity_id": feature.get("id"),
                "entity_type": feature_entity_type(feature),
                "operation": feature_op(feature),
                "extent_type": None,
                "image_path": rel(png_path, workspace_root),
                "obj_path": rel(obj_path, workspace_root) if obj_path.exists() else None,
                "step_path": rel(step_path, workspace_root),
                "smt_path": None,
                "point_path": rel(points_path, workspace_root),
                "text": feature_text(sample_id, category, feature, prefix_count, total_steps),
                "properties": {
                    "flluma_category": category,
                    "flluma_feature_id": feature.get("id"),
                    "flluma_feature_op": feature_op(feature),
                    "flluma_semantic_type": feature.get("semantic_type"),
                    "flluma_role": feature.get("role"),
                    "flluma_total_features": total_steps,
                    "is_goal_state": is_goal_state,
                    "goal_text": sample_condition_text(descriptions, f"Create {sample_id}."),
                },
            }
            state_rows.append(row)

    transition_rows = build_transitions_for_design(state_rows, sample_id, split)
    return state_rows, transition_rows, {
        "sample_id": sample_id,
        "status": "ok",
        "states": len(state_rows),
        "transitions": len(transition_rows),
        "errors": errors,
    }


def state_sort_key(row: dict[str, Any]) -> tuple[int, int, str]:
    timeline = row.get("timeline")
    try:
        timeline_key = int(timeline)
    except Exception:
        timeline_key = 10**9
    sequence = row.get("sequence_index")
    try:
        sequence_key = int(sequence)
    except Exception:
        sequence_key = timeline_key
    return timeline_key, sequence_key, str(row.get("sample_id", ""))


def transition_condition_text(next_state: dict[str, Any]) -> str:
    operation = next_state.get("operation") or "OP_UNKNOWN"
    entity_type = next_state.get("entity_type") or "FllumaFeature"
    semantic = (next_state.get("properties") or {}).get("flluma_semantic_type") or "feature"
    return f"Apply {operation} ({entity_type}) to create the next {semantic} CAD state."


def build_transitions_for_design(state_rows: list[dict[str, Any]], design_id: str, split: str) -> list[dict[str, Any]]:
    states = sorted(state_rows, key=state_sort_key)
    if len(states) < 2:
        return []
    goal_sample_id = design_id
    transitions: list[dict[str, Any]] = []
    for step_index, (current_state, next_state) in enumerate(zip(states[:-1], states[1:])):
        transitions.append(
            {
                "transition_id": f"{design_id}_{step_index:04d}_{next_state['sample_id']}",
                "design_id": design_id,
                "split": split,
                "step_index": step_index,
                "state_t_sample_id": current_state["sample_id"],
                "state_next_sample_id": next_state["sample_id"],
                "goal_sample_id": goal_sample_id,
                "r_t_path": "",
                "r_next_path": "",
                "r_goal_path": "",
                "timeline_t": current_state.get("timeline"),
                "timeline_next": next_state.get("timeline"),
                "entity_type": next_state.get("entity_type"),
                "operation": next_state.get("operation"),
                "extent_type": next_state.get("extent_type"),
                "condition_text": transition_condition_text(next_state),
            }
        )
    return transitions


def fill_transition_latent_paths(rows: list[dict[str, Any]], latent_dir: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["r_t_path"] = (latent_dir / f"{item['state_t_sample_id']}.pt").as_posix()
        item["r_next_path"] = (latent_dir / f"{item['state_next_sample_id']}.pt").as_posix()
        item["r_goal_path"] = (latent_dir / f"{item['goal_sample_id']}.pt").as_posix()
        out.append(item)
    return out


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("/data1/LFM_data/FllumaOne-100K"))
    parser.add_argument("--out-root", type=Path, default=Path("/data1/LFM_data/fllumaone_fusion_format"))
    parser.add_argument("--workspace-root", type=Path, default=Path("/data1/LFM_data"))
    parser.add_argument("--latent-dir", type=Path, default=Path("/data1/LFM_data/fllumaone_state_latents"))
    parser.add_argument("--flluma-source", type=Path, default=None)
    parser.add_argument("--flluma-cli", type=Path, default=None)
    parser.add_argument(
        "--flluma-cli-script",
        type=Path,
        default=Path(__file__).with_name("flluma_cli_export_prefix.py"),
    )
    parser.add_argument("--splits", type=str, default="train,val,test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--manifest-suffix", type=str, default="")
    parser.add_argument("--point-count", type=int, default=2048)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--keep-prefix-trees", action="store_true")
    parser.add_argument("--export-obj", action="store_true")
    parser.add_argument("--reset-manifests", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    add_flluma_source(args.flluma_source)
    part_cls: type[Any] | None = None
    flluma_cli = args.flluma_cli or find_default_flluma_cli()
    try:
        part_cls = import_flluma_part()
        progress_write("flluma_export_mode=direct_python")
    except Exception as exc:
        if flluma_cli is None:
            raise
        progress_write(f"flluma_export_mode=cli fallback because direct import failed: {exc}")
        progress_write(f"flluma_cli={flluma_cli}")
        progress_write(f"flluma_cli_script={args.flluma_cli_script}")

    manifest_dir = args.out_root / "manifests"
    args.out_root.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    split_names = [item.strip() for item in args.splits.split(",") if item.strip()]
    suffix = args.manifest_suffix
    if not suffix and args.num_shards > 1:
        suffix = f"_shard{args.shard_index:04d}_of_{args.num_shards:04d}"
    split_paths = {}
    for split in split_names:
        split_paths[split] = {
            "states": manifest_dir / f"fllumaone_{split}_states{suffix}.jsonl",
            "transitions": manifest_dir / f"fllumaone_{split}_transitions{suffix}.jsonl",
        }
    if args.reset_manifests:
        for paths in split_paths.values():
            for path in paths.values():
                path.unlink(missing_ok=True)

    sample_filter = set(args.sample_id or [])
    run_summary: dict[str, Any] = {
        "dataset_root": args.dataset_root.as_posix(),
        "out_root": args.out_root.as_posix(),
        "workspace_root": args.workspace_root.as_posix(),
        "splits": {},
    }

    for split in split_names:
        sample_dirs = split_sample_dirs(args.dataset_root, split)
        if sample_filter:
            sample_dirs = [path for path in sample_dirs if path.name in sample_filter or path.as_posix() in sample_filter]
        sample_dirs = select_shard(sample_dirs, args.shard_index, args.num_shards)
        if args.limit > 0:
            sample_dirs = sample_dirs[: args.limit]

        split_state_rows: list[dict[str, Any]] = []
        split_transition_rows: list[dict[str, Any]] = []
        sample_summaries: list[dict[str, Any]] = []
        sample_iter = tqdm(
            sample_dirs,
            total=len(sample_dirs),
            desc=f"fllumaone_{split}",
            dynamic_ncols=True,
            leave=True,
            disable=args.no_progress,
        )
        for index, sample_dir in enumerate(sample_iter, start=1):
            if not args.no_progress:
                sample_iter.set_postfix_str(sample_dir.name)
            try:
                state_rows, transition_rows, summary = export_sample(
                    sample_dir=sample_dir,
                    out_root=args.out_root,
                    workspace_root=args.workspace_root,
                    split=split,
                    part_cls=part_cls,
                    flluma_cli=flluma_cli,
                    cli_script=args.flluma_cli_script,
                    point_count=args.point_count,
                    image_size=args.image_size,
                    skip_existing=args.skip_existing,
                    keep_prefix_trees=args.keep_prefix_trees,
                    export_obj=args.export_obj,
                    progress=not args.no_progress,
                )
                split_state_rows.extend(state_rows)
                split_transition_rows.extend(fill_transition_latent_paths(transition_rows, args.latent_dir))
                sample_summaries.append(summary)
                progress_write(
                    json.dumps(
                        {
                            "event": "sample_done",
                            "split": split,
                            "sample": sample_dir.name,
                            "index": index,
                            "total": len(sample_dirs),
                            "states": len(state_rows),
                            "transitions": len(transition_rows),
                        },
                        ensure_ascii=False,
                    )
                )
            except Exception as exc:
                error = {
                    "event": "sample_error",
                    "split": split,
                    "sample_dir": sample_dir.as_posix(),
                    "status": "error",
                    "error": str(exc),
                }
                sample_summaries.append(error)
                progress_write(json.dumps(error, ensure_ascii=False))

        append_jsonl(split_paths[split]["states"], split_state_rows)
        append_jsonl(split_paths[split]["transitions"], split_transition_rows)
        run_summary["splits"][split] = {
            "samples": len(sample_dirs),
            "states": len(split_state_rows),
            "transitions": len(split_transition_rows),
            "manifest_states": split_paths[split]["states"].as_posix(),
            "manifest_transitions": split_paths[split]["transitions"].as_posix(),
            "sample_summaries": sample_summaries,
        }

    summary_path = manifest_dir / f"fllumaone_export_summary_shard{args.shard_index:04d}_of_{args.num_shards:04d}.json"
    write_json(summary_path, run_summary)
    print(json.dumps(run_summary, ensure_ascii=False, indent=2))
    print(f"saved_summary={summary_path}")


if __name__ == "__main__":
    main()
