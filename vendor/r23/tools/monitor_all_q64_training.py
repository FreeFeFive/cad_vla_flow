"""Read-only terminal dashboard for a Profile curriculum run."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--pid-starttime")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--poll-seconds", type=int, default=30)
    return parser.parse_args()


def duration(value: Any) -> str:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return "计算中"
    if not math.isfinite(seconds) or seconds < 0.0:
        return "计算中"
    remaining = int(round(seconds))
    days, remaining = divmod(remaining, 86400)
    hours, remaining = divmod(remaining, 3600)
    minutes, seconds_i = divmod(remaining, 60)
    return (f"{days}天 " if days else "") + f"{hours:02d}:{minutes:02d}:{seconds_i:02d}"


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    output = []
    with path.open(encoding="utf-8", errors="strict") as stream:
        for line in stream:
            if line.strip():
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    output.append(value)
    return output


def alive(pid: int | None, expected_starttime: str | None) -> bool | None:
    if pid is None:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if expected_starttime is None:
        return True
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    except (FileNotFoundError, PermissionError, OSError):
        return False
    return (
        len(fields) > 21
        and fields[21] == expected_starttime.strip()
        and b"train_profile_curriculum.py" in cmdline
    )


def bar(progress: float | None, width: int = 40) -> str:
    if progress is None:
        return "[" + "-" * width + "] N/A"
    value = min(max(progress, 0.0), 1.0)
    filled = int(round(value * width))
    return "[" + "#" * filled + "-" * (width - filled) + f"] {value:7.2%}"


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    metrics = run_dir / "metrics.jsonl"
    poll = max(1, int(args.poll_seconds))
    try:
        while True:
            events = read_events(metrics)
            trains = [row for row in events if row.get("event") == "train"]
            vals = [row for row in events if row.get("event") == "validation"]
            starts = [row for row in events if row.get("event") in {"start", "resume"}]
            last = trains[-1] if trains else None
            start = starts[-1] if starts else {}
            total = int(start.get("total_steps", 0)) or (
                int(last.get("step", 0)) if last else 0
            )
            step = int(last.get("step", 0)) if last else int(start.get("step", 0))
            phase = str(last.get("phase") if last else start.get("phase", "等待启动"))
            process = alive(args.pid, args.pid_starttime)
            os.system("clear" if os.name != "nt" else "cls")
            print("CAD-VLA-FLOW All-FSQ Q64 + Pointer-CAD Faithful R13 训练")
            print("=" * 84)
            print("当前阶段             :", phase)
            print("总体训练进度         :", bar(step / total if total else None))
            print(f"Step                 : {step}/{total or 'N/A'}")
            if last:
                print("阶段进度             :", bar(float(last.get("phase_progress", 0.0))))
                print(
                    "阶段 Step            :",
                    f"{last.get('phase_step', 0)}/{last.get('phase_steps', 'N/A')}",
                )
                print("速度                 :", f"{float(last.get('steps_per_hour', 0.0)):.2f} steps/hour")
                print("预计剩余时间         :", duration(last.get("eta_seconds")))
                print("新模块 LR            :", f"{float(last.get('train/lr_fresh_modules', math.nan)):.3g}")
                print("预训练 Skeleton LR   :", f"{float(last.get('train/lr_pretrained_geometry_skeleton', math.nan)):.3g}")
                print("当前总 Loss          :", f"{float(last.get('train/loss_total', math.nan)):.6g}")
                print("当前 Operation Acc   :", f"{float(last.get('train/acc_skeleton_operation', math.nan)):.4f}")
                print("当前 Pointer Acc     :", f"{float(last.get('train/acc_skeleton_pointer', math.nan)):.4f}")
                print("Pointer正样本均值    :", f"{float(last.get('train/pointer_positive_count', math.nan)):.3f}")
                print("当前 Profile Loss    :", f"{float(last.get('train/loss_profile', math.nan)):.6g}")
                print("当前 Profile FSQ Acc :", f"{float(last.get('train/acc_profile_geometry_fsq_code', math.nan)):.4f}")
                print("当前 FSQ Top3       :", f"{float(last.get('train/acc_profile_geometry_fsq_top3', math.nan)):.4f}")
                print("当前 Profile ±4 bins:", f"{float(last.get('train/acc_profile_geometry_fsq_within_4', math.nan)):.4f}")
                print("当前 FSQ 平均bin误差:", f"{float(last.get('train/profile_geometry_fsq_mean_abs_bin_error', math.nan)):.4f}")
                print("当前归一化bin误差   :", f"{float(last.get('train/profile_geometry_fsq_mean_abs_bin_error_fraction', math.nan)):.4f}")
                print("当前 Distance FSQ Acc:", f"{float(last.get('train/parameter_distance_fsq_accuracy', math.nan)):.4f}")
                print("当前 Distance Top3  :", f"{float(last.get('train/parameter_distance_fsq_top3_accuracy', math.nan)):.4f}")
                print("当前 Distance ±4 bin:", f"{float(last.get('train/parameter_distance_fsq_within_4', math.nan)):.4f}")
                print("Distance 归一化误差 :", f"{float(last.get('train/parameter_distance_fsq_mean_abs_bin_error_fraction', math.nan)):.4f}")
                print("Exposure 进度        :", f"{float(last.get('train/exposure_schedule_fraction', 0.0)):.2%}")
                print("Skeleton parent变化  :", f"{float(last.get('train/exposure_skeleton_parent_changed', 0.0)):.2%}")
                print("Profile student使用  :", f"{float(last.get('train/exposure_profile_student_selected', 0.0)):.2%}")
                print("Verifier负样本比例   :", f"{float(last.get('train/exposure_verifier_negative_fraction', 0.0)):.2%}")
                print("Verifier排序 Loss    :", f"{float(last.get('train/loss_exposure_verifier_ranking', 0.0)):.6g}")
            if vals:
                value = vals[-1]
                print("最近验证 Step        :", value.get("step"))
                print("最近验证选模分数     :", f"{float(value.get('val/checkpoint_selection_score', math.nan)):.6g}")
                print("验证 Operation Acc   :", f"{float(value.get('val/acc_skeleton_operation', math.nan)):.4f}")
                print("验证 Pointer Acc     :", f"{float(value.get('val/acc_skeleton_pointer', math.nan)):.4f}")
                print("验证Pointer正样本均值:", f"{float(value.get('val/pointer_positive_count', math.nan)):.3f}")
                print("最近验证 Profile Loss:", f"{float(value.get('val/loss_profile', math.nan)):.6g}")
                print("最近验证 FSQ Acc     :", f"{float(value.get('val/acc_profile_geometry_fsq_code', math.nan)):.4f}")
                print("最近验证 FSQ Top3    :", f"{float(value.get('val/acc_profile_geometry_fsq_top3', math.nan)):.4f}")
                print("最近验证 Profile ±4 :", f"{float(value.get('val/acc_profile_geometry_fsq_within_4', math.nan)):.4f}")
                print("最近验证归一化误差   :", f"{float(value.get('val/profile_geometry_fsq_mean_abs_bin_error_fraction', math.nan)):.4f}")
                print("最近验证 Distance Acc:", f"{float(value.get('val/parameter_distance_fsq_accuracy', math.nan)):.4f}")
                print("最近验证 Distance ±4 :", f"{float(value.get('val/parameter_distance_fsq_within_4', math.nan)):.4f}")
            print("训练进程             :", "运行中" if process is True else "已结束" if process is False else "未提供 PID")
            print("best bootstrap       :", "已生成" if (run_dir / "best_bootstrap.pt").is_file() else "等待")
            print("best Profile FSQ     :", "已生成" if (run_dir / "best_profile_fsq.pt").is_file() else "等待")
            print("best profile         :", "已生成" if (run_dir / "best_profile.pt").is_file() else "等待")
            print("best joint           :", "已生成" if (run_dir / "best.pt").is_file() else "等待")
            print("最终状态             :", "PASS" if (run_dir / "training_summary.json").is_file() else "训练中/未完成")
            print("Run 目录             :", run_dir)
            print("指标文件             :", metrics)
            if args.log:
                print("原始日志             :", args.log.resolve())
            print(f"\n每 {poll} 秒刷新；Ctrl+C 只关闭监控，不影响后台训练。")
            if process is False or (run_dir / "training_summary.json").is_file():
                return
            time.sleep(poll)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
