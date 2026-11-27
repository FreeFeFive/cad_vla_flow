"""Build one-click ablation configs for diagnosing action collapse.

The generated experiments answer four questions:

1. Can the model learn action labels when action is the only objective?
2. Does action collapse disappear when operation classes are balanced?
3. Does topology/geometry training erase action unless a small action loss is kept?
4. Are task gradients conflicting or dominated by one task family?
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from cad_foundation.training.train_inverse_dynamics_head import (
    load_config,
    load_jsonl,
    normalize_label,
    resolve_path,
)


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def balanced_rows_by_operation(
    rows: list[dict[str, Any]],
    *,
    target_per_class: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[normalize_label(row.get("operation"))].append(row)

    if not groups:
        raise ValueError("Cannot build balanced manifest from an empty row list.")

    counts = {label: len(items) for label, items in groups.items()}
    if target_per_class <= 0:
        target_per_class = max(counts.values())

    balanced: list[dict[str, Any]] = []
    for label in sorted(groups):
        items = groups[label]
        if len(items) >= target_per_class:
            balanced.extend(rng.sample(items, target_per_class))
        else:
            balanced.extend(rng.choices(items, k=target_per_class))
    rng.shuffle(balanced)

    summary = {
        "target_per_class": target_per_class,
        "original_counts": counts,
        "balanced_counts": dict(Counter(normalize_label(row.get("operation")) for row in balanced)),
        "original_rows": len(rows),
        "balanced_rows": len(balanced),
    }
    return balanced, summary


def ablation_config(
    *,
    base_config: Path,
    run_name: str,
    train_manifest: Path | None,
    max_train_steps: int,
    batch_size: int,
    tensorboard_dir: Path,
    pure_action: float,
    pure_topology: float,
    pure_codebook: float = 0.0,
    pure_geometry_code: float = 0.0,
    pure_grammar: float = 0.0,
) -> dict[str, Any]:
    losses = {
        "pure_groups": {
            "enabled": True,
            "tokenizer_reconstruction_weight": 0.0,
            "include_curve_loop_id": False,
            "include_count_valid_consistency": False,
            "sampled_curve_weight": 0.0,
            "bbox_relative_weight": 0.0,
        },
        "pure_action": pure_action,
        "pure_topology": pure_topology,
        "pure_structure": 0.0,
        "pure_codebook": pure_codebook,
        "pure_geometry_code": pure_geometry_code,
        "pure_grammar": pure_grammar,
        "topology_target_mode": "endpoint_nearest",
        "classification_focal_gamma": 1.0,
        "action_expert_route_source": "gt",
        "action_expert_gt_route_prob": 1.0,
        "feature_grammar_type_source": "gt",
        "feature_grammar_valid_source": "gt",
        "feature_grammar_gt_type_prob": 1.0,
        "feature_grammar_gt_valid_prob": 1.0,
    }
    cfg: dict[str, Any] = {
        "extends": str(base_config),
        "project": {"stage": run_name},
        "losses": losses,
        "curriculum": {"enabled": False},
        "training": {
            "checkpoint_name": run_name,
            "batch_size": int(batch_size),
            "max_train_steps": int(max_train_steps),
            "strict_stage_freezing": {"enabled": False},
            "tensorboard": {"enabled": True, "log_dir": str(tensorboard_dir)},
        },
    }
    if train_manifest is not None:
        cfg["paths"] = {"inverse_train": str(train_manifest)}
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--max-train-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--balanced-target-per-class", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260709)
    args = parser.parse_args()

    root = args.root.resolve()
    base_config = args.base_config
    if not base_config.is_absolute():
        base_config = (root / base_config).resolve()
    out_root = args.out_root.resolve()
    config_dir = out_root / "configs"
    manifest_dir = out_root / "manifests"
    tensorboard_root = out_root / "tensorboard"
    config_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    merged = load_config(base_config)
    paths_cfg = merged.get("paths", {})
    train_manifest = resolve_path(paths_cfg["inverse_train"], base_config, must_exist=True)
    train_rows = load_jsonl(train_manifest)

    data_distribution = {
        "operation": dict(Counter(normalize_label(row.get("operation")) for row in train_rows)),
        "extent_type": dict(Counter(normalize_label(row.get("extent_type")) for row in train_rows)),
        "action_type": dict(Counter(normalize_label(row.get("action_type")) for row in train_rows)),
        "num_rows": len(train_rows),
        "source_manifest": str(train_manifest),
    }
    write_json(out_root / "data_distribution.json", data_distribution)

    balanced, balanced_summary = balanced_rows_by_operation(
        train_rows,
        target_per_class=args.balanced_target_per_class,
        seed=args.seed,
    )
    balanced_manifest = manifest_dir / "balanced_by_operation_train.jsonl"
    write_jsonl(balanced_manifest, balanced)
    write_json(out_root / "balanced_manifest_summary.json", balanced_summary)

    experiments: dict[str, dict[str, Any]] = {
        "action_only": ablation_config(
            base_config=base_config,
            run_name="inverse_dynamics_action_collapse_action_only",
            train_manifest=None,
            max_train_steps=args.max_train_steps,
            batch_size=args.batch_size,
            tensorboard_dir=tensorboard_root / "action_only",
            pure_action=1.0,
            pure_topology=0.0,
        ),
        "action_only_balanced": ablation_config(
            base_config=base_config,
            run_name="inverse_dynamics_action_collapse_action_only_balanced",
            train_manifest=balanced_manifest,
            max_train_steps=args.max_train_steps,
            batch_size=args.batch_size,
            tensorboard_dir=tensorboard_root / "action_only_balanced",
            pure_action=1.0,
            pure_topology=0.0,
        ),
        "topology_cont_no_action_keep": ablation_config(
            base_config=base_config,
            run_name="inverse_dynamics_action_collapse_topology_cont_no_action_keep",
            train_manifest=None,
            max_train_steps=args.max_train_steps,
            batch_size=args.batch_size,
            tensorboard_dir=tensorboard_root / "topology_cont_no_action_keep",
            pure_action=0.0,
            pure_topology=1.0,
            pure_codebook=0.05,
            pure_geometry_code=1.0,
        ),
        "topology_cont_keep_action": ablation_config(
            base_config=base_config,
            run_name="inverse_dynamics_action_collapse_topology_cont_keep_action",
            train_manifest=None,
            max_train_steps=args.max_train_steps,
            batch_size=args.batch_size,
            tensorboard_dir=tensorboard_root / "topology_cont_keep_action",
            pure_action=0.1,
            pure_topology=1.0,
            pure_codebook=0.05,
            pure_geometry_code=1.0,
        ),
        "gradient_conflict": ablation_config(
            base_config=base_config,
            run_name="inverse_dynamics_action_collapse_gradient_conflict",
            train_manifest=None,
            max_train_steps=min(args.max_train_steps, 100),
            batch_size=min(args.batch_size, 1),
            tensorboard_dir=tensorboard_root / "gradient_conflict",
            pure_action=0.1,
            pure_topology=1.0,
            pure_codebook=0.05,
            pure_geometry_code=1.0,
        ),
    }

    manifest: dict[str, Any] = {
        "base_config": str(base_config),
        "out_root": str(out_root),
        "data_distribution": str(out_root / "data_distribution.json"),
        "balanced_manifest": str(balanced_manifest),
        "balanced_manifest_summary": str(out_root / "balanced_manifest_summary.json"),
        "experiments": {},
    }
    for name, cfg in experiments.items():
        path = config_dir / f"{name}.yaml"
        write_yaml(path, cfg)
        manifest["experiments"][name] = str(path)

    write_json(out_root / "experiments.json", manifest)
    readme = f"""Action collapse ablation suite
==============================

Generated from:
  {base_config}

Experiments:
1. action_only
   Only pure_action loss is enabled. If this collapses, suspect labels, class weights, LR, action head, or masks.

2. action_only_balanced
   Same as action_only, but operation classes are oversampled to a balanced manifest.
   If this fixes action collapse, class imbalance is the main cause.

3. topology_cont_no_action_keep
   Topology + continuous-code losses are enabled, action loss is zero.

4. topology_cont_keep_action
   Same as experiment 3, but keeps 0.1 * action loss.
   If this keeps action stable, the root cause is catastrophic forgetting / task interference.

5. gradient_conflict
   Config used by diagnose_inverse_dynamics_gradient_conflict.py.
   It measures grad norms and cosine(action, topology/continuous).

Run with:
  bash scripts/run_inverse_dynamics_action_collapse_ablation.sh
"""
    (out_root / "README.txt").write_text(readme, encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
