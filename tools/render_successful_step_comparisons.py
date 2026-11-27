#!/usr/bin/env python3
"""Render strict-success STEP triples through FreeCAD's actual viewer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=560)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    successes = [case for case in summary["cases"] if case["cad"]["strict_success"]]
    if not successes:
        raise RuntimeError("summary has no strict-success cases")

    import FreeCAD as App
    import FreeCADGui as Gui

    rendered = []
    for case in successes:
        case_id = case["case_id"]
        case_dir = args.output_dir / case["kind"] / case_id
        case_dir.mkdir(parents=True, exist_ok=False)
        paths = {
            "current": Path(case["current_step"]),
            "target": Path(case["target_step"]),
            "prediction": Path(case["cad"]["predicted_step"]),
        }
        for label, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            doc = App.newDocument(f"{case_id}_{label}")
            shape = Part.Shape()
            shape.read(str(path))
            if shape.isNull():
                raise ValueError(f"FreeCAD read an empty shape: {path}")
            obj = doc.addObject("Part::Feature", "STEPShape")
            obj.Shape = shape
            obj.ViewObject.ShapeColor = (0.72, 0.78, 0.88)
            obj.ViewObject.LineColor = (0.12, 0.12, 0.16)
            Gui.activeDocument().activeView().viewAxonometric()
            Gui.activeDocument().activeView().fitAll(0.85)
            image = case_dir / f"{label}.png"
            Gui.activeDocument().activeView().saveImage(str(image), args.width, args.height, "Current", "White")
            App.closeDocument(doc.Name)
        (case_dir / "case.json").write_text(json.dumps({
            "kind": case["kind"], "case_id": case_id,
            "source_sample_id": case["source_sample_id"],
            "strict_success": True,
            "current_step": str(paths["current"]), "target_step": str(paths["target"]),
            "prediction_step": str(paths["prediction"]),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rendered.append({"kind": case["kind"], "case_id": case_id,
                         "directory": str(case_dir)})
    (args.output_dir / "render_manifest.json").write_text(json.dumps({
        "schema": "cad_sketch.successful_step_comparisons.v1",
        "summary": str(args.summary.resolve()), "strict_success_count": len(rendered),
        "cases": rendered,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "cases": rendered}, ensure_ascii=False))


if __name__ == "__main__":
    # FreeCAD exposes Part through its embedded Python modules.
    import Part
    main()
