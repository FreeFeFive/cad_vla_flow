"""Small script executed by the Flluma executable to export one prefix state.

This file is intentionally standalone. The normal conda Python may not be able
to import Flluma's private C++ bindings, so export_fllumaone_prefix_states.py
can run this script through the Flluma CLI/runtime instead.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def call_export(part: Any, path: Path, *, point_count: int | None = None) -> bool:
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


def main() -> None:
    from flluma.api.part import Part  # type: ignore[import-not-found]

    prefix_tree_path = Path(os.environ["FLLUMA_PREFIX_TREE"])
    step_path = Path(os.environ["FLLUMA_STEP_OUT"])
    ply_path = Path(os.environ["FLLUMA_PLY_OUT"])
    result_path = Path(os.environ["FLLUMA_RESULT_JSON"])
    obj_value = os.environ.get("FLLUMA_OBJ_OUT")
    obj_path = Path(obj_value) if obj_value else None
    export_obj = os.environ.get("FLLUMA_EXPORT_OBJ", "0") == "1"
    point_count = int(os.environ.get("FLLUMA_POINT_COUNT", "2048"))

    result: dict[str, Any] = {
        "prefix_tree": prefix_tree_path.as_posix(),
        "step_path": step_path.as_posix(),
        "ply_path": ply_path.as_posix(),
        "ok": False,
    }
    try:
        part = Part.from_feature_tree(prefix_tree_path.as_posix())
        result["step_ok"] = call_export(part, step_path)
        result["ply_ok"] = call_export(part, ply_path, point_count=point_count)
        if export_obj and obj_path is not None:
            result["obj_ok"] = call_export(part, obj_path)
        result["ok"] = bool(result["step_ok"] and result["ply_ok"])
    except Exception as exc:
        result["error"] = repr(exc)
    finally:
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    if not result.get("ok"):
        raise SystemExit(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
