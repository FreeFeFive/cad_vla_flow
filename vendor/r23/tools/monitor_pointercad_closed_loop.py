from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir
    phase = (root / ".phase").read_text().strip() if (root / ".phase").is_file() else "waiting"
    status = root / "rollout_status.tsv"
    rows = max(0, len(status.read_text().splitlines()) - 1) if status.is_file() else 0
    final = root / "FINAL_STATUS.json"
    payload = json.loads(final.read_text()) if final.is_file() else None
    print("CAD-VLA-FLOW Pointer-CAD Faithful R12 真实 FreeCAD 闭环")
    print("=" * 78)
    print(f"当前阶段             : {phase}")
    print(f"闭环进度             : {rows}/32")
    print(f"最终状态             : {payload.get('status') if payload else '运行中/未完成'}")
    print(f"结果目录             : {root}")
    if status.is_file():
        print("\n最近状态：")
        print("\n".join(status.read_text().splitlines()[-6:]))


if __name__ == "__main__":
    main()
