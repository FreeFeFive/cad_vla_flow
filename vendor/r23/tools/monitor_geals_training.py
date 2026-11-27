from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--pid-starttime")
    parser.add_argument("--log", type=Path)
    return parser.parse_args()


def process_running(pid: int | None, expected: str | None) -> bool:
    if pid is None:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if not stat.is_file():
        return False
    values = stat.read_text(encoding="utf-8").split()
    return expected is None or (len(values) > 21 and values[21] == expected)


def last_events(path: Path) -> tuple[dict, dict]:
    training: dict = {}
    validation: dict = {}
    if not path.is_file():
        return training, validation
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") == "validation" or any(
            str(key).startswith("val/") for key in event
        ):
            validation = event
        else:
            training = event
    return training, validation


def value(event: dict, key: str) -> str:
    result = event.get(key)
    return "等待" if result is None else f"{float(result):.4f}"


def main() -> None:
    args = parse_args()
    config_path = next(args.run_dir.glob("config*.json"), None)
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path else {}
    total = int(((config.get("training") or {}).get("max_train_steps") or 0))
    train, validation = last_events(args.run_dir / "metrics.jsonl")
    step = int(train.get("step") or validation.get("step") or 0)
    status_file = args.run_dir / ".train_exit_code"
    exit_code = status_file.read_text().strip() if status_file.is_file() else None
    running = process_running(args.pid, args.pid_starttime)

    print("CAD-VLA-FLOW GEALS R7 训练")
    print("=" * 78)
    print(f"进程状态             : {'运行中' if running else '已结束'}")
    print(f"训练进度             : {step}/{total} ({100.0 * step / max(total, 1):.2f}%)")
    print(f"当前阶段             : {train.get('phase', '等待')}")
    print(f"总 Loss              : {value(train, 'train/loss_total')}")
    print(f"Skeleton Pair R@8    : {value(train, 'train/recall_skeleton_pair_at8')}")
    print(f"Pointer R@8          : {value(train, 'train/recall_skeleton_pointer_at8')}")
    print(f"Profile FSQ Top8     : {value(train, 'train/acc_profile_geometry_fsq_top8')}")
    print(f"Distance FSQ Top8    : {value(train, 'train/parameter_distance_fsq_top8_accuracy')}")
    print(f"验证 Pair R@8        : {value(validation, 'val/recall_skeleton_pair_at8')}")
    print(f"验证 Pointer R@8     : {value(validation, 'val/recall_skeleton_pointer_at8')}")
    print(f"验证 Profile Top8    : {value(validation, 'val/acc_profile_geometry_fsq_top8')}")
    print(f"验证 Distance Top8   : {value(validation, 'val/parameter_distance_fsq_top8_accuracy')}")
    print(f"最终状态             : {('RUNNING' if running else exit_code or 'WAITING')}")
    print(f"Run 目录             : {args.run_dir}")
    if args.log:
        print(f"原始日志             : {args.log}")


if __name__ == "__main__":
    main()
