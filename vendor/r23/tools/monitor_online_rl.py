#!/usr/bin/env python3
"""Read-only online RL status and real-CAD reward/Best-of-K metrics."""
import argparse
from collections import deque
import json
from pathlib import Path
import time


def read(path):
    try: return json.loads(path.read_text())
    except (OSError, ValueError): return {}


def display(run):
    status, cfg = read(run/"FINAL_STATUS.json"), read(run/"config.json")
    progress, update, validations = {}, {}, []
    try:
        with (run/"online_metrics.jsonl").open() as stream:
            for line in stream:
                try: event = json.loads(line)
                except ValueError: continue
                progress = event
                if event.get("event") == "update": update = event
                if event.get("event") == "validation": validations.append(event)
    except FileNotFoundError: pass
    print("\nCAD-VLA-FLOW R23 Hotfix2 | ranked Q-guided online regression | one CAD edit")
    print("RUN:", run)
    print("status:", status.get("status", "UNKNOWN"), "phase:", status.get("phase", "-"), "heartbeat:", status.get("heartbeat", "-"))
    print("iteration:", progress.get("iteration",0), "/", cfg.get("online_rl",{}).get("iterations","?"), "event:", progress.get("event","-"))
    if progress.get("event") == "collecting":
        label = "last recorded candidate (stopped):" if status.get("status") in ("FAILED", "COMPLETE") else "collecting:"
        print(label, progress["split"], "row", progress["row"], "candidate", progress["candidate"], "/", progress["candidates"])
    if update:
        for key in ("actor_updates","value_updates","mean_reward","reward_span","q_loss","q_rank_loss","q_replay_size","q_after_span","actor_loss","value_loss","actor_grad_norm","actor_update_skipped","actor_skip_reason"):
            print(key+":", update.get(key,"-"))
        if update.get("missing_kernel_metrics_count", 0):
            print("WARNING: candidates missing real kernel metrics:", update["missing_kernel_metrics_count"], "(assigned -0.6; never treated as success)")
        if not update.get("reward_signal_informative",True):
            print("NO DISTINGUISHING REWARD: actor update skipped; inspect candidate errors/reward breakdown.")
    for label, event in (("baseline", validations[0] if validations else {}), ("latest", validations[-1] if validations else {})):
        if event:
            print(label, "validation iteration", event["iteration"], "mean reward", event["mean_reward"])
            print("  sample1 success: {:.2%}; best-of-{} success: {:.2%}; candidate success: {:.2%}; compile: {:.2%}".format(
                event["sample1_success_rate"], event["candidates_per_task"], event["best_of_k_success_rate"],
                event["candidate_success_rate"], event["compile_rate"]))
            if "q_top1_success_rate" in event:
                print("  Q-top1 success: {:.2%}; Q-top2 success: {:.2%}; Q-top{} success: {:.2%}".format(
                    event["q_top1_success_rate"], event["q_top2_success_rate"], event["candidates_per_task"], event["q_topk_success_rate"]))
    if status.get("error"): print("ERROR:",status["error"])
    if status.get("status") == "FAILED":
        failure = read(run/"TRAIN_ERROR.json")
        if failure.get("error"): print("TRAIN ERROR:", failure["error"])
        try:
            with (run/"train.log").open(errors="replace") as stream:
                print("Last train.log lines:\n"+"".join(deque(stream, maxlen=12)))
        except FileNotFoundError: pass
    print("These success rates use actual CAD execution. Q-top1/Q-top2 mean selecting by the learned action-conditioned critic; they are not module TopK code accuracy.")
    print("LOG:",run/"train.log")
    return status.get("status", "UNKNOWN")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--watch",type=float,default=0)
    args=parser.parse_args()
    try:
        while True:
            state = display(args.run_dir.resolve())
            if state in ("FAILED", "COMPLETE"):
                print("Monitor stopped: run is "+state+".")
                return 1 if state == "FAILED" else 0
            if args.watch<=0: break
            time.sleep(max(1,args.watch))
    except KeyboardInterrupt: print("Monitor closed; training state was not changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
