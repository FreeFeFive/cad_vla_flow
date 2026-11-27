"""Build multimodal CAD state manifests from Fusion 360 Reconstruction data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def make_caption(event: dict[str, Any], entity: dict[str, Any] | None, is_final: bool) -> str:
    if is_final:
        return "Final CAD component state from a Fusion 360 construction history."
    if event.get("type") == "ExtrudeFeature":
        operation = event.get("operation") or (entity or {}).get("operation") or "unknown operation"
        extent = (entity or {}).get("extent_type") or "unknown extent"
        return f"Intermediate CAD state after an extrude feature with {operation} and {extent}."
    if event.get("type"):
        return f"Intermediate CAD state after a {event['type']} operation."
    return "Intermediate CAD state from a Fusion 360 construction history."


def event_paths(reconstruction_dir: Path, design_id: str, event: dict[str, Any]) -> dict[str, Path | None]:
    paths: dict[str, Path | None] = {}
    for key in ("png", "obj", "step", "smt"):
        value = event.get(key)
        paths[key] = reconstruction_dir / value if value else None
    return paths


def build_rows(fusion_root: Path, workspace_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    split = load_json(fusion_root / "train_test.json")
    split_by_design = {name: "train" for name in split.get("train", [])}
    split_by_design.update({name: "test" for name in split.get("test", [])})

    reconstruction_dir = fusion_root / "reconstruction"
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for json_path in sorted(reconstruction_dir.glob("*.json")):
        design_id = json_path.stem
        split_name = split_by_design.get(design_id)
        if split_name is None:
            continue
        data = load_json(json_path)
        entities = data.get("entities", {})

        rows: list[dict[str, Any]] = []
        for event in data.get("sequence", []) or []:
            if not all(k in event for k in ("png", "obj", "step")):
                continue
            paths = event_paths(reconstruction_dir, design_id, event)
            if not paths["png"] or not paths["obj"] or not paths["step"]:
                continue
            if not (paths["png"].exists() and paths["obj"].exists() and paths["step"].exists()):
                continue
            entity = entities.get(event.get("entity"), {})
            timeline = event.get("timeline")
            sample_id = f"{design_id}_{int(timeline):04d}" if timeline is not None else Path(paths["step"]).stem
            row = {
                "sample_id": sample_id,
                "design_id": design_id,
                "split": split_name,
                "timeline": timeline,
                "sequence_index": event.get("index"),
                "entity_id": event.get("entity"),
                "entity_type": event.get("type"),
                "operation": entity.get("operation") or event.get("operation"),
                "extent_type": entity.get("extent_type"),
                "image_path": rel(paths["png"], workspace_root),
                "obj_path": rel(paths["obj"], workspace_root),
                "step_path": rel(paths["step"], workspace_root),
                "smt_path": rel(paths["smt"], workspace_root) if paths.get("smt") and paths["smt"].exists() else None,
                "point_path": None,
                "text": make_caption(event, entity, is_final=False),
                "properties": {},
            }
            rows.append(row)

        final_png = reconstruction_dir / f"{design_id}.png"
        final_obj = reconstruction_dir / f"{design_id}.obj"
        final_step = reconstruction_dir / f"{design_id}.step"
        final_smt = reconstruction_dir / f"{design_id}.smt"
        if final_png.exists() and final_obj.exists() and final_step.exists():
            props = data.get("properties", {})
            rows.append(
                {
                    "sample_id": design_id,
                    "design_id": design_id,
                    "split": split_name,
                    "timeline": None,
                    "sequence_index": None,
                    "entity_id": None,
                    "entity_type": "FinalState",
                    "operation": "FinalState",
                    "extent_type": None,
                    "image_path": rel(final_png, workspace_root),
                    "obj_path": rel(final_obj, workspace_root),
                    "step_path": rel(final_step, workspace_root),
                    "smt_path": rel(final_smt, workspace_root) if final_smt.exists() else None,
                    "point_path": None,
                    "text": make_caption({}, None, is_final=True),
                    "properties": {
                        "face_count": props.get("face_count"),
                        "edge_count": props.get("edge_count"),
                        "volume": props.get("volume"),
                        "area": props.get("area"),
                    },
                }
            )

        if split_name == "train":
            train_rows.extend(rows)
        else:
            test_rows.extend(rows)

    return train_rows, test_rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion-root", type=Path, default=Path("dataset/fusion_dataset/r1.0.1"))
    parser.add_argument("--workspace-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("cad_foundation/data/manifests"))
    args = parser.parse_args()

    train_rows, test_rows = build_rows(args.fusion_root, args.workspace_root)
    write_jsonl(args.out_dir / "fusion360_train_states.jsonl", train_rows)
    write_jsonl(args.out_dir / "fusion360_test_states.jsonl", test_rows)
    print(f"train_rows={len(train_rows)}")
    print(f"test_rows={len(test_rows)}")


if __name__ == "__main__":
    main()

