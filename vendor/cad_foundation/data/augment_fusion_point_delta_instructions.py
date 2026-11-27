"""Add geometry-grounded, design-level instructions to Fusion point-delta rows.

The generated text only summarizes information available from the goal surface
point cloud.  It deliberately excludes the next operation, extent type,
feature order, and target action parameters so that instruction text cannot
become a shortcut to the supervised action label.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from cad_foundation.vla.io import iter_jsonl
from cad_foundation.vla.point_delta import load_surface_points


INSTRUCTION_SCHEMA = "cad_vla.geometry_grounded_instruction.v1"
DEFAULT_SURFACE_NAMES = (
    "Plane",
    "Cylinder",
    "Cone",
    "Sphere",
    "Torus",
    "BSpline",
    "Bezier",
    "SurfaceOfRevolution",
    "Other",
)

_EN_TEMPLATES = (
    (
        "Create an editable parametric CAD part that matches the supplied target "
        "geometry. Keep the final X, Y, and Z extents close to {dimensions}, "
        "respect its {form}, and reproduce {surfaces}."
    ),
    (
        "Reconstruct the part represented by the goal point cloud as a clean, "
        "editable solid. Match its approximate overall size of {dimensions}, "
        "its {form}, and {surfaces}."
    ),
    (
        "Build the target part from the current state. Preserve the target "
        "silhouette and local surface layout; its bounding dimensions are about "
        "{dimensions}, with {form} and {surfaces}."
    ),
    (
        "Produce a valid editable model of the supplied goal shape. The target "
        "spans approximately {dimensions}. Match the observed {form} together "
        "with {surfaces}."
    ),
)

_ZH_TEMPLATES = (
    (
        "构建一个与目标点云一致、可编辑的参数化 CAD 零件。最终沿 X、Y、Z "
        "方向的整体尺寸约为 {dimensions_zh}，保持其{form_zh}，并复现"
        "{surfaces_zh}。"
    ),
    (
        "将给定目标几何重建为干净且可编辑的实体模型。目标包围盒尺寸约为 "
        "{dimensions_zh}，整体呈{form_zh}，表面包含{surfaces_zh}。"
    ),
    (
        "从当前状态继续构造目标零件。请匹配目标轮廓和局部表面布局；其 X、Y、Z "
        "尺寸约为 {dimensions_zh}，具有{form_zh}和{surfaces_zh}。"
    ),
    (
        "生成一个与目标点云相符且可继续编辑的 CAD 模型。目标整体范围约为 "
        "{dimensions_zh}，需要保持{form_zh}并还原{surfaces_zh}。"
    ),
)


def _stable_index(value: str, modulus: int) -> int:
    if modulus <= 0:
        return 0
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % modulus


def _format_mm(value: float) -> str:
    magnitude = abs(float(value))
    if magnitude >= 100.0:
        text = f"{value:.1f}"
    elif magnitude >= 10.0:
        text = f"{value:.2f}"
    else:
        text = f"{value:.3f}"
    return text.rstrip("0").rstrip(".")


def _surface_names(surface: dict[str, np.ndarray]) -> list[str]:
    raw = np.asarray(surface.get("surface_type_names", DEFAULT_SURFACE_NAMES)).reshape(-1)
    names = []
    for value in raw.tolist():
        if isinstance(value, bytes):
            names.append(value.decode("utf-8", errors="replace"))
        else:
            names.append(str(value))
    return names or list(DEFAULT_SURFACE_NAMES)


def _surface_fractions(surface: dict[str, np.ndarray]) -> dict[str, float]:
    names = _surface_names(surface)
    type_ids = np.asarray(surface["surface_type_ids"], dtype=np.int64).reshape(-1)
    total = max(int(type_ids.shape[0]), 1)
    output: dict[str, float] = {}
    for index, count in enumerate(np.bincount(type_ids.clip(min=0))):
        name = names[index] if index < len(names) else f"Type{index}"
        output[name] = float(count) / total
    return {
        name: fraction
        for name, fraction in sorted(
            output.items(),
            key=lambda item: (-item[1], item[0]),
        )
        if fraction > 0.0
    }


def _form_description(dimensions: np.ndarray) -> tuple[str, str, str]:
    ordered = np.sort(np.maximum(np.asarray(dimensions, dtype=np.float64), 1.0e-9))
    smallest, middle, largest = (float(value) for value in ordered)
    if smallest / largest <= 0.12:
        return "thin, plate-like proportion", "较薄的板状比例", "plate_like"
    if largest / max(middle, 1.0e-9) >= 2.5:
        return "elongated proportion", "细长比例", "elongated"
    if largest / max(smallest, 1.0e-9) <= 1.35:
        return (
            "nearly equal extents along all three axes",
            "三个方向较为均衡的比例",
            "balanced_3d",
        )
    return "compact three-dimensional proportion", "紧凑的三维比例", "compact_3d"


def _surface_description(
    fractions: dict[str, float],
) -> tuple[str, str, str]:
    plane = float(fractions.get("Plane", 0.0))
    cylinder = float(fractions.get("Cylinder", 0.0))
    curved = 1.0 - plane
    notable = [
        name
        for name, fraction in fractions.items()
        if name not in {"Plane", "Other"} and fraction >= 0.03
    ][:3]
    en_names = {
        "Cylinder": "cylindrical regions",
        "Cone": "conical regions",
        "Sphere": "spherical regions",
        "Torus": "toroidal regions",
        "BSpline": "free-form surface regions",
        "Bezier": "Bezier surface regions",
        "SurfaceOfRevolution": "revolved surface regions",
    }
    zh_names = {
        "Cylinder": "圆柱面区域",
        "Cone": "圆锥面区域",
        "Sphere": "球面区域",
        "Torus": "环面区域",
        "BSpline": "自由曲面区域",
        "Bezier": "贝塞尔曲面区域",
        "SurfaceOfRevolution": "旋转曲面区域",
    }
    if plane >= 0.85 and cylinder < 0.03:
        return "predominantly planar surfaces", "以平面为主的表面结构", "mostly_planar"
    if plane >= 0.55 and cylinder >= 0.03:
        return (
            "mostly planar surfaces with cylindrical regions",
            "以平面为主并包含圆柱面区域的表面结构",
            "planar_with_cylinders",
        )
    if cylinder >= 0.55:
        return "predominantly cylindrical surfaces", "以圆柱面为主的表面结构", "mostly_cylindrical"
    if notable:
        en_parts = [en_names.get(name, f"{name.lower()} regions") for name in notable]
        zh_parts = [zh_names.get(name, f"{name}区域") for name in notable]
        return (
            "a mixture of planar surfaces and " + ", ".join(en_parts),
            "平面与" + "、".join(zh_parts) + "混合的表面结构",
            "mixed_" + "_".join(name.lower() for name in notable),
        )
    if curved >= 0.20:
        return (
            "a mixture of planar and curved surfaces",
            "平面与曲面混合的表面结构",
            "mixed_planar_curved",
        )
    return "the observed target surface layout", "目标中可观察到的表面布局", "observed_layout"


def describe_goal_surface(path: Path) -> dict[str, Any]:
    """Extract only deployment-visible geometric facts from a goal cloud."""

    surface = load_surface_points(path)
    points = np.asarray(surface["points"], dtype=np.float64)
    if points.shape[0] == 0:
        raise ValueError(f"Goal surface contains no points: {path}")
    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    dimensions = bbox_max - bbox_min
    if not np.isfinite(dimensions).all() or float(dimensions.max()) <= 1.0e-8:
        raise ValueError(f"Goal surface has an invalid bounding box: {path}")
    form_en, form_zh, form_key = _form_description(dimensions)
    fractions = _surface_fractions(surface)
    surfaces_en, surfaces_zh, surfaces_key = _surface_description(fractions)
    dimension_values = [_format_mm(float(value)) for value in dimensions]
    return {
        "goal_surface_path": path.resolve().as_posix(),
        "point_count": int(points.shape[0]),
        "bbox_min_mm": [float(value) for value in bbox_min],
        "bbox_max_mm": [float(value) for value in bbox_max],
        "dimensions_mm": [float(value) for value in dimensions],
        "dimensions": "X × Y × Z = " + " × ".join(dimension_values) + " mm",
        "dimensions_zh": "X × Y × Z = " + " × ".join(dimension_values) + " mm",
        "form": form_en,
        "form_zh": form_zh,
        "form_key": form_key,
        "surfaces": surfaces_en,
        "surfaces_zh": surfaces_zh,
        "surfaces_key": surfaces_key,
        "surface_type_fractions": fractions,
    }


def _rotated_templates(
    templates: tuple[str, ...],
    *,
    design_id: str,
    count: int,
) -> list[str]:
    if not templates or count <= 0:
        return []
    offset = _stable_index(design_id, len(templates))
    ordered = list(templates[offset:]) + list(templates[:offset])
    return ordered[: min(int(count), len(ordered))]


def generate_instruction_variants(
    description: dict[str, Any],
    *,
    design_id: str,
    languages: Iterable[str],
    variants_per_language: int,
) -> tuple[list[str], list[str]]:
    variants: list[str] = []
    variant_languages: list[str] = []
    for language in languages:
        normalized = str(language).strip().lower()
        if normalized == "en":
            templates = _rotated_templates(
                _EN_TEMPLATES,
                design_id=f"{design_id}:en",
                count=variants_per_language,
            )
        elif normalized == "zh":
            templates = _rotated_templates(
                _ZH_TEMPLATES,
                design_id=f"{design_id}:zh",
                count=variants_per_language,
            )
        else:
            raise ValueError(f"Unsupported instruction language: {language!r}")
        variants.extend(template.format(**description) for template in templates)
        variant_languages.extend([normalized] * len(templates))
    if not variants:
        raise ValueError("At least one instruction language and template are required")
    return variants, variant_languages


def _forbidden_answer_terms(row: dict[str, Any]) -> list[str]:
    action = row.get("macro_action") or {}
    terms = {
        str(action.get("operation") or "").casefold(),
        str(action.get("extent_type") or "").casefold(),
        "cutfeatureoperation",
        "joinfeatureoperation",
        "newbodyfeatureoperation",
        "intersectfeatureoperation",
        "distanceextenttype",
        "throughallextenttype",
        "sketch-extrude",
    }
    return sorted(term for term in terms if term)


def _assert_no_answer_leak(row: dict[str, Any], variants: list[str]) -> None:
    combined = "\n".join(variants).casefold()
    leaked = [term for term in _forbidden_answer_terms(row) if term in combined]
    if leaked:
        raise ValueError(
            f"{row.get('sample_id')}: generated instruction contains answer terms {leaked}"
        )


def augment_manifest(
    manifest: Path,
    out: Path,
    *,
    languages: Iterable[str] = ("en", "zh"),
    variants_per_language: int = 3,
    limit: int = 0,
    strict: bool = True,
) -> dict[str, Any]:
    """Write an instruction-enriched manifest without modifying the source."""

    manifest = manifest.resolve()
    out = out.resolve()
    language_values = tuple(str(value).strip().lower() for value in languages if str(value).strip())
    descriptor_cache: dict[str, dict[str, Any]] = {}
    design_goal_paths: dict[str, str] = {}
    design_variants: dict[str, tuple[list[str], list[str], dict[str, Any]]] = {}
    counters: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []

    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row_index, source_row in enumerate(iter_jsonl(manifest)):
            if limit > 0 and counters["rows"] >= int(limit):
                break
            row = dict(source_row)
            design_id = str(row.get("design_id") or row.get("sample_id") or row_index)
            goal_path = Path(str((row.get("goal") or {}).get("surface_point_path") or ""))
            if not goal_path.is_file():
                counters["missing_goal_surface"] += 1
                if strict:
                    raise FileNotFoundError(
                        f"{row.get('sample_id')}: goal surface is missing: {goal_path}"
                    )
                description = None
            else:
                resolved_goal = goal_path.resolve().as_posix()
                previous_goal = design_goal_paths.setdefault(design_id, resolved_goal)
                if previous_goal != resolved_goal:
                    counters["inconsistent_design_goal"] += 1
                    if strict:
                        raise ValueError(
                            f"{design_id}: rows point to different final goal surfaces"
                        )
                if resolved_goal not in descriptor_cache:
                    descriptor_cache[resolved_goal] = describe_goal_surface(goal_path)
                description = descriptor_cache[resolved_goal]

            if description is None:
                variants = [
                    "Create an editable parametric CAD part that matches the supplied target geometry."
                ]
                variant_languages = ["en"]
                metadata = {
                    "schema": INSTRUCTION_SCHEMA,
                    "source": "generic_fallback",
                    "leakage_policy": "design_level_no_next_action_labels",
                }
            elif design_id in design_variants:
                variants, variant_languages, metadata = design_variants[design_id]
            else:
                variants, variant_languages = generate_instruction_variants(
                    description,
                    design_id=design_id,
                    languages=language_values,
                    variants_per_language=int(variants_per_language),
                )
                metadata = {
                    "schema": INSTRUCTION_SCHEMA,
                    "source": "goal_surface_geometry",
                    "leakage_policy": "design_level_no_next_action_labels",
                    "languages": sorted(set(variant_languages)),
                    "variant_count": len(variants),
                    **description,
                }
                design_variants[design_id] = (variants, variant_languages, metadata)

            _assert_no_answer_leak(row, variants)
            row["instruction"] = variants[0]
            row["instruction_variants"] = list(variants)
            row["instruction_variant_languages"] = list(variant_languages)
            row["instruction_metadata"] = dict(metadata)
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            counters["rows"] += 1
            counters[f"source:{metadata['source']}"] += 1
            if len(examples) < 5:
                examples.append({
                    "sample_id": row.get("sample_id"),
                    "design_id": design_id,
                    "instruction": variants[0],
                    "variants": variants,
                })
    temporary.replace(out)

    return {
        "schema": INSTRUCTION_SCHEMA,
        "source_manifest": manifest.as_posix(),
        "output_manifest": out.as_posix(),
        "rows": int(counters["rows"]),
        "unique_designs": len(design_variants),
        "unique_goal_surfaces": len(descriptor_cache),
        "languages": list(language_values),
        "variants_per_language": int(variants_per_language),
        "missing_goal_surfaces": int(counters["missing_goal_surface"]),
        "inconsistent_design_goals": int(counters["inconsistent_design_goal"]),
        "instruction_sources": {
            key.removeprefix("source:"): int(value)
            for key, value in counters.items()
            if key.startswith("source:")
        },
        "next_action_leak_count": 0,
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--languages", default="en,zh")
    parser.add_argument("--variants-per-language", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    summary = augment_manifest(
        args.manifest,
        args.out,
        languages=[
            value.strip()
            for value in str(args.languages).split(",")
            if value.strip()
        ],
        variants_per_language=int(args.variants_per_language),
        limit=int(args.limit),
        strict=not bool(args.allow_missing),
    )
    summary_path = args.summary or args.out.with_suffix(".instruction_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
