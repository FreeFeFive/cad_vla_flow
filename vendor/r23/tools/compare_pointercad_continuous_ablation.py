#!/usr/bin/env python3
"""Audit and compare the controlled R13 continuous-action oracle ablations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


MODES: dict[str, tuple[str, ...]] = {
    "discrete_action": (
        "operation",
        "pointer",
        "extent",
        "direction",
        "distance_fsq",
    ),
    "discrete_plus_profile": (
        "operation",
        "pointer",
        "profile",
        "extent",
        "direction",
        "distance_fsq",
    ),
    "discrete_plus_distance_residual": (
        "operation",
        "pointer",
        "extent",
        "direction",
        "distance_fsq",
        "distance_residual",
    ),
    "full_action": (
        "operation",
        "pointer",
        "profile",
        "extent",
        "direction",
        "distance_fsq",
        "distance_residual",
    ),
}

METRICS = (
    "pre_top1_executed",
    "pre_top1_solid_valid",
    "pre_top1_quality_pass",
    "pre_top1_strict_quality_pass",
    "pre_top1_action_exact",
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_path_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"latest path file is missing: {path}")
    value = path.read_text(encoding="utf-8").strip()
    if not value:
        raise RuntimeError(f"latest path file is empty: {path}")
    return Path(value)


def metric(overall: dict[str, Any], key: str) -> dict[str, Any]:
    value = overall.get(key)
    if not isinstance(value, dict):
        raise KeyError(f"summary metric is missing: {key}")
    return {
        "count": int(value["count"]),
        "total": int(value["total"]),
        "rate": float(value["rate"]),
    }


def audit_interventions(
    run_root: Path,
    expected_modules: tuple[str, ...],
) -> dict[str, Any]:
    reports = sorted((run_root / "rollouts").rglob("profile_flow_rollout.json"))
    if len(reports) != 32:
        raise RuntimeError(
            f"expected 32 rollout reports, found {len(reports)}: {run_root}"
        )

    expected = set(expected_modules)
    mismatches: list[dict[str, Any]] = []
    for report_path in reports:
        report = load_json(report_path)
        intervention = report.get("module_oracle_intervention")
        if not isinstance(intervention, dict):
            mismatches.append(
                {"report": str(report_path), "reason": "intervention_missing"}
            )
            continue
        requested = set(intervention.get("requested_modules") or [])
        effective = set(intervention.get("effective_modules") or [])
        if requested != expected or effective != expected:
            mismatches.append(
                {
                    "report": str(report_path),
                    "requested": sorted(requested),
                    "effective": sorted(effective),
                    "expected": sorted(expected),
                }
            )

    return {
        "report_count": len(reports),
        "expected_modules": sorted(expected),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def collect_mode(lfm_root: Path, mode: str) -> dict[str, Any]:
    latest_path = (
        lfm_root / f"latest_pointercad_all_q64_r13_ablation_{mode}.path"
    )
    run_root = read_path_file(latest_path)
    final_path = run_root / "FINAL_STATUS.json"
    summary_path = run_root / "closed_loop_summary.json"
    if not final_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(
            f"completed summary is missing for {mode}: {run_root}"
        )

    final = load_json(final_path)
    if final.get("technical_completion") is not True:
        raise RuntimeError(f"experiment is not technically complete: {run_root}")
    summary = load_json(summary_path)
    overall = summary.get("overall")
    if not isinstance(overall, dict):
        raise RuntimeError(f"overall summary is missing: {summary_path}")

    intervention_audit = audit_interventions(run_root, MODES[mode])
    failures = overall.get("pre_top1_quality_failure_counts") or {}
    return {
        "mode": mode,
        "run_root": str(run_root),
        "technical_status": final.get("status"),
        "quality_pass_rows": int(final.get("quality_pass_rows", 0)),
        "quality_fail_rows": int(final.get("quality_fail_rows", 0)),
        "metrics": {key: metric(overall, key) for key in METRICS},
        "kernel_symdiff_failure_count": int(
            failures.get(
                "kernel_symmetric_difference_rel_change_above_threshold", 0
            )
        ),
        "intervention_audit": intervention_audit,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lfm-root", type=Path, default=Path("/home/amax/LFM"))
    parser.add_argument("--train-run", type=Path)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_run = args.train_run
    if train_run is None:
        train_run = read_path_file(
            args.lfm_root / "latest_pointercad_all_q64_r13_full_run.path"
        )
    output_json = args.output_json or (
        train_run / "pointercad_continuous_ablation_comparison.json"
    )

    rows = [collect_mode(args.lfm_root, mode) for mode in MODES]
    audit_failures = sum(
        row["intervention_audit"]["mismatch_count"] for row in rows
    )
    if audit_failures:
        raise RuntimeError(
            f"oracle intervention audit failed for {audit_failures} reports"
        )

    quality = {
        row["mode"]: row["metrics"]["pre_top1_strict_quality_pass"]["rate"]
        for row in rows
    }
    factorial_effects = {
        "profile_oracle_gain_over_discrete": (
            quality["discrete_plus_profile"] - quality["discrete_action"]
        ),
        "distance_residual_oracle_gain_over_discrete": (
            quality["discrete_plus_distance_residual"]
            - quality["discrete_action"]
        ),
        "joint_oracle_gain_over_discrete": (
            quality["full_action"] - quality["discrete_action"]
        ),
        "profile_distance_interaction": (
            quality["full_action"]
            - quality["discrete_plus_profile"]
            - quality["discrete_plus_distance_residual"]
            + quality["discrete_action"]
        ),
    }
    result = {
        "schema": "cad_vla_flow.r13_continuous_ablation_comparison.v1",
        "train_run": str(train_run),
        "all_intervention_audits_passed": True,
        "experiments": rows,
        "strict_quality_factorial_effects": factorial_effects,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("===== CONTROLLED CONTINUOUS-ACTION ABLATION =====")
    print(
        f"{'mode':34s} {'quality':>10s} {'solid':>10s} "
        f"{'executed':>10s} {'exact':>10s} {'symdiff':>8s}"
    )
    for row in rows:
        metrics = row["metrics"]

        def count_total(key: str) -> str:
            value = metrics[key]
            return f"{value['count']}/{value['total']}"

        print(
            f"{row['mode']:34s} "
            f"{count_total('pre_top1_strict_quality_pass'):>10s} "
            f"{count_total('pre_top1_solid_valid'):>10s} "
            f"{count_total('pre_top1_executed'):>10s} "
            f"{count_total('pre_top1_action_exact'):>10s} "
            f"{row['kernel_symdiff_failure_count']:>8d}"
        )

    print("===== STRICT-QUALITY EFFECTS =====")
    for key, value in factorial_effects.items():
        print(f"{key:48s}: {value:+.4f}")
    print("ORACLE_INTERVENTION_AUDIT=PASS")
    print(f"OUTPUT_JSON={output_json}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CONTINUOUS_ABLATION_COMPARISON=FAIL: {exc}", file=sys.stderr)
        raise
