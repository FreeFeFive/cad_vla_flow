#!/usr/bin/env python3
"""Read-only R21 progress. Ctrl+C never signals the trainer."""
import argparse
import json
import os
from pathlib import Path
import time


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def display(run):
    status = read(run/"FINAL_STATUS.json")
    config = read(run/"config.json")
    events = []
    try:
        for line in (run/"metrics.jsonl").read_text().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    train = next((v for v in reversed(events) if v.get("event") == "train"),{})
    val = next((v for v in reversed(events) if v.get("event") == "validation"),{})
    print("\nCAD-VLA-FLOW R21 | dense point memory 1088 | Profile/Distance Q64")
    print("RUN_DIR:",run)
    print("status:",status.get("status","UNKNOWN"),"phase:",status.get("phase","-"),"heartbeat:",status.get("heartbeat","-"))
    if status.get("status") == "RUNNING" and status.get("pid"):
        try:
            pid = int(status["pid"])
            os.kill(pid,0)
            stat = Path(f"/proc/{pid}/stat")
            matched = (not stat.exists() or stat.read_text().rsplit(")",1)[1].split()[19] == status.get("pid_starttime"))
            print("worker identity:","ALIVE" if matched else "STALE_PID (status is stale)")
        except (OSError,ValueError,IndexError):
            print("worker identity: NOT ALIVE; RUNNING status may be stale after an external kill/OOM")
    print("step:",train.get("step",0),"/",config.get("training",{}).get("max_train_steps","?"))
    print("train loss:",train.get("train/loss_total","-"),"validation step:",val.get("step","-"))
    for key in ("acc_skeleton_operation","acc_skeleton_pointer","acc_profile_geometry_fsq_code","profile_geometry_fsq_mean_abs_bin_error","parameter_distance_fsq_accuracy"):
        print(key,":",val.get("val/"+key,"-"))
    if status.get("error"):
        print("ERROR:",status["error"])
    print("Technical completion is NOT CAD geometric quality success. Log:",run/"train.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--watch",type=float,default=0)
    args = p.parse_args()
    try:
        while True:
            display(args.run_dir)
            if args.watch <= 0:
                break
            time.sleep(max(1,args.watch))
    except KeyboardInterrupt:
        print("Monitor closed; background training is unchanged.")
