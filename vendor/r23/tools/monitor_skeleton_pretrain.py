"""Render compact progress for standalone Skeleton pretraining."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def latest_event(path: Path, event: str) -> dict:
    result: dict = {}
    if not path.is_file():
        return result
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if value.get("event") == event:
            result = value
    return result


def process_running(pid: int | None, expected_start: int | None) -> bool:
    if not pid or not expected_start:
        return False
    path = Path(f"/proc/{pid}/stat")
    if not path.is_file():
        return False
    try:
        return int(path.read_text().split()[21]) == expected_start
    except (OSError, ValueError, IndexError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--pid-starttime", type=int)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    train = latest_event(root / "skeleton_metrics.jsonl", "train")
    val = latest_event(root / "skeleton_metrics.jsonl", "validation")
    summary_path = root / "skeleton_training_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    running = process_running(args.pid, args.pid_starttime)
    configured = int(summary.get("configured_steps") or 0)
    if not configured:
        config_path = root / "config_resolved.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text())
            configured = int(
                ((config.get("training") or {}).get("skeleton_pretrain") or {}).get("steps", 0)
            )
    step = int(train.get("step", summary.get("steps", 0)))
    progress = 100.0 * step / configured if configured else 0.0
    os.system("clear")
    print("CAD-VLA-FLOW Q256 Pointer-CAD Faithful Skeleton Pretrain R12")
    print("=" * 72)
    print(f"进程状态             : {'运行中' if running else '已结束'}")
    print(f"训练进度             : {step}/{configured} ({progress:.2f}%)")
    print(f"当前总 Loss          : {train.get('train/loss_total', 'N/A')}")
    print(f"Operation Top1       : {train.get('train/acc_operation_top1', 'N/A')}")
    print(f"Pointer Top1         : {train.get('train/acc_pointer_top1', 'N/A')}")
    print(f"Pointer正样本均值    : {train.get('train/pointer_positive_count', 'N/A')}")
    print(f"Skeleton Pair Top1   : {train.get('train/acc_pair_top1', 'N/A')}")
    print(f"Skeleton Pair R@8    : {train.get('train/recall_pair_at8', 'N/A')}")
    print(f"One-shot比例         : {train.get('train/one_shot_fraction', 'N/A')}")
    print(f"最近验证 Step        : {val.get('step', 'N/A')}")
    print(f"验证 Operation Top1  : {val.get('val/acc_operation_top1', 'N/A')}")
    print(f"验证 Pointer Top1    : {val.get('val/acc_pointer_top1', 'N/A')}")
    print(f"验证Pointer正样本均值: {val.get('val/pointer_positive_count', 'N/A')}")
    print(f"验证 Pair Top1       : {val.get('val/acc_pair_top1', 'N/A')}")
    print(f"验证 Pair R@8        : {val.get('val/recall_pair_at8', 'N/A')}")
    print(f"最佳 Step            : {summary.get('best_step', '等待')}")
    print(f"最终状态             : {summary.get('status', '训练中/未完成')}")
    print(f"Run 目录             : {root}")
    if args.log:
        print(f"原始日志             : {args.log}")


if __name__ == "__main__":
    main()
