#!/usr/bin/env python3
"""Read-only R18 monitor; Ctrl+C only closes this monitor."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    print("CAD-VLA-FLOW R18 几何修复 + 串行回退（固定 smoke 权重）")
    print("=" * 76)
    final = read(root / "FINAL_STATUS.json", {})
    progress = read(root / "progress.json", {})
    summary = read(root / "geometry_repair_search_summary.json", {})
    phase = (root / ".phase").read_text().strip() if (root / ".phase").exists() else "unknown"
    print("阶段:", phase)
    print("技术状态:", final.get("status", "RUNNING/STARTING"), "（技术 PASS 不等于几何全部正确）")
    if progress:
        print("当前:", progress.get("mode"), progress.get("split"), progress.get("row_index"), "pass", progress.get("pass_index"))
        print("阶段页码:", progress.get("choices"))
        if not final:
            print("本 pass 已用时:", int(time.time() - progress.get("started_unix", time.time())), "秒")
        print("当前日志:", str(Path(progress["pass_dir"]) / "rollout.log"))
        repair = read(Path(progress["pass_dir"]) / "geometry_repair_progress.json", {})
        if repair:
            print("修复进度:", json.dumps(repair, ensure_ascii=False))
    for mode, values in (summary.get("modes") or {}).items():
        print("\n" + mode + f": 完成 {values['rows_completed']}/{values['rows_expected']}")
        for key in ("baseline8_oracle_strict_pass", "repair_only_oracle_strict_pass", "search_with_repair_oracle_strict_pass"):
            metric = values["metrics"][key]
            print(" ", key, f"{metric['count']}/{metric['total']}")
        chosen = values["selected_metrics"]["search_with_repair_selected"]
        print("  实际评分选中 strict:", f"{chosen['count']}/{chosen['total']}", "评分可用:", chosen["available"])
        print("  执行记录 原始/修复:", values["baseline_execution_records"], "/", values["repair_execution_records"])
    if final.get("error"):
        print("\n错误:", final["error"])
    print("\n结果目录:", root)
    print("汇总文件:", root / "geometry_repair_search_summary.md")
    print("Ctrl+C 只关闭监控，不影响后台实验。")


if __name__ == "__main__":
    main()
