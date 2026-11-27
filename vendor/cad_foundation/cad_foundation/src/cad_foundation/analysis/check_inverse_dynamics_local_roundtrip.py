"""Check global/local sketch-plane coordinate consistency in inverse-dynamics manifests."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


POINT_PREFIXES = ("start", "end", "center")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def vector(geometry: dict[str, Any], prefix: str) -> tuple[float, float, float] | None:
    try:
        return (
            float(geometry[f"{prefix}_x"]),
            float(geometry[f"{prefix}_y"]),
            float(geometry[f"{prefix}_z"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def add_scaled(
    origin: tuple[float, float, float],
    u_dir: tuple[float, float, float],
    v_dir: tuple[float, float, float],
    u: float,
    v: float,
) -> tuple[float, float, float]:
    return (
        origin[0] + u * u_dir[0] + v * v_dir[0],
        origin[1] + u * u_dir[1] + v * v_dir[1],
        origin[2] + u * u_dir[2] + v * v_dir[2],
    )


def dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((a[idx] - b[idx]) ** 2 for idx in range(3)))


def check_rows(rows: list[dict[str, Any]], limit: int) -> dict[str, Any]:
    errors: list[float] = []
    checked_rows = 0
    skipped_rows = 0
    for row in rows[: limit or None]:
        geometry = row.get("geometry") or {}
        origin = vector(geometry, "sketch_origin")
        u_dir = vector(geometry, "sketch_u")
        v_dir = vector(geometry, "sketch_v")
        if origin is None or u_dir is None or v_dir is None:
            skipped_rows += 1
            continue
        checked_rows += 1
        global_params = row.get("profile_curve_params") or []
        local_params = row.get("profile_curve_params_local") or []
        global_masks = row.get("profile_curve_param_mask") or []
        local_masks = row.get("profile_curve_param_local_mask") or []
        for slot, (global_item, local_item) in enumerate(zip(global_params, local_params)):
            if not isinstance(global_item, dict) or not isinstance(local_item, dict):
                continue
            global_mask = global_masks[slot] if slot < len(global_masks) and isinstance(global_masks[slot], dict) else {}
            local_mask = local_masks[slot] if slot < len(local_masks) and isinstance(local_masks[slot], dict) else {}
            for prefix in POINT_PREFIXES:
                if not (
                    global_mask.get(f"{prefix}_x")
                    and global_mask.get(f"{prefix}_y")
                    and global_mask.get(f"{prefix}_z")
                    and local_mask.get(f"{prefix}_u")
                    and local_mask.get(f"{prefix}_v")
                ):
                    continue
                try:
                    expected = (
                        float(global_item[f"{prefix}_x"]),
                        float(global_item[f"{prefix}_y"]),
                        float(global_item[f"{prefix}_z"]),
                    )
                    reconstructed = add_scaled(
                        origin,
                        u_dir,
                        v_dir,
                        float(local_item[f"{prefix}_u"]),
                        float(local_item[f"{prefix}_v"]),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                errors.append(dist(expected, reconstructed))
    errors_sorted = sorted(errors)
    p95_index = min(len(errors_sorted) - 1, int(0.95 * max(len(errors_sorted) - 1, 0))) if errors_sorted else 0
    return {
        "checked_rows": checked_rows,
        "skipped_rows": skipped_rows,
        "checked_points": len(errors),
        "mean_error": sum(errors) / max(len(errors), 1),
        "max_error": max(errors) if errors else None,
        "p95_error": errors_sorted[p95_index] if errors_sorted else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    summary = check_rows(load_jsonl(args.manifest), args.limit)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
