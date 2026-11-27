#!/usr/bin/env python3
"""Render current/target/prediction STEP triples for a CAD evaluation summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_records(summary: Path):
    payload = json.loads(summary.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    return [record for record in records if record.get("split") == "val"]


def _render(args):
    import FreeCAD as App
    import FreeCADGui as Gui
    import Part

    records = _load_records(args.summary)
    if not records:
        raise RuntimeError("summary has no val records")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = []

    for record in records:
        row = int(record["row"])
        case_dir = args.output_dir / f"row_{row:04d}"
        case_dir.mkdir(parents=False, exist_ok=False)
        paths = {
            "current": Path(record["current_step"]),
            "target": Path(record["target_step"]),
            "prediction": Path(record["predicted_step"]),
        }
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)

        doc = App.newDocument(f"cad_val_{row:04d}")
        objects = {}
        colors = {
            "current": (0.65, 0.68, 0.72),
            "target": (0.25, 0.55, 0.90),
            "prediction": (0.95, 0.52, 0.18),
        }
        try:
            for label, path in paths.items():
                shape = Part.Shape()
                shape.read(str(path))
                if shape.isNull():
                    raise ValueError(f"FreeCAD read an empty shape: {path}")
                obj = doc.addObject("Part::Feature", label)
                obj.Shape = shape
                obj.ViewObject.ShapeColor = colors[label]
                obj.ViewObject.LineColor = (0.10, 0.10, 0.12)
                obj.ViewObject.DisplayMode = "Flat Lines"
                objects[label] = obj
            doc.recompute()

            # Fit once with all shapes visible so all three exports share scale.
            for obj in objects.values():
                obj.ViewObject.Visibility = True
            view = Gui.activeDocument().activeView()
            view.viewAxonometric()
            view.fitAll(0.85)
            view.saveImage(str(case_dir / "overlay.png"), args.width, args.height, "Current", "White")
            for label, obj in objects.items():
                for other in objects.values():
                    other.ViewObject.Visibility = other is obj
                view.saveImage(str(case_dir / f"{label}.png"), args.width, args.height, "Current", "White")
        finally:
            App.closeDocument(doc.Name)

        metadata = {
            "row": row,
            "sample_id": record.get("sample_id"),
            "current_step": str(paths["current"]),
            "target_step": str(paths["target"]),
            "prediction_step": str(paths["prediction"]),
            "quality_rejections": record.get("quality_rejections", []),
            "images": {label: str((case_dir / f"{label}.png").resolve()) for label in paths},
            "overlay": str((case_dir / "overlay.png").resolve()),
        }
        (case_dir / "case.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
        manifest.append(metadata)

    (args.output_dir / "render_manifest.json").write_text(
        json.dumps({"schema": "cad_autonomous.val_step_comparisons.v1",
                    "summary": str(args.summary.resolve()), "cases": manifest},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "cases": len(manifest),
                      "output_dir": str(args.output_dir.resolve())}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=560)
    args = parser.parse_args()
    _render(args)


if __name__ == "__main__":
    main()
