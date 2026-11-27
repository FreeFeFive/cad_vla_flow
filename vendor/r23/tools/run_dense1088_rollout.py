#!/usr/bin/env python3
"""One real held-out R21 CAD rollout; never oracle-forces a module."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from cad_vla_flow.dense1088_contract import validate_dense1088_model_config


def command_for(run, split, row, output, device, freecad, seed, checkpoint=None):
    config = json.loads((run/"config.json").read_text())
    if validate_dense1088_model_config(config["model"]) is None:
        raise ValueError("this wrapper requires an R21 dense1088 config")
    checkpoint = checkpoint or run/"best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if row < 0:
        raise ValueError("row-index must be nonnegative")
    if config["data"].get("smoke_subset_receipt"):
        receipt=json.loads(Path(config["data"]["smoke_subset_receipt"]).read_text())
        if split not in receipt["selected"]:
            raise ValueError("bounded smoke has no test dataset; use its small val subset")
        if row >= receipt["selected"][split]["rows"]:
            raise ValueError("row-index exceeds the bounded smoke subset")
    return [sys.executable,"-u","-m","cad_vla_flow.rollout_profile","--config",str(run/"config.json"),
        "--checkpoint",str(checkpoint),"--manifest",config["data"][split+"_manifest"],
        "--dataset-split",split,"--row-index",str(row),"--output-dir",str(output),
        "--device",device,"--execute-top-k","8","--freecad-cmd",freecad,"--seed",str(seed),
        "--pointer-mode","predicted"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-run",type=Path,required=True)
    p.add_argument("--split",choices=("val","test"),default="val")
    p.add_argument("--row-index",type=int,default=0)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    p.add_argument("--freecad-cmd",default=os.environ.get("FREECAD_CMD","/usr/lib/freecad/bin/freecadcmd-python3"))
    p.add_argument("--seed",type=int,default=2026091001)
    p.add_argument("--print-command",action="store_true")
    args = p.parse_args()
    run = args.train_run.resolve()
    output = (args.output_dir or run/(f"rollout_{args.split}_{args.row_index}_"+dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    command = command_for(run,args.split,args.row_index,output,args.device,args.freecad_cmd,args.seed,args.checkpoint)
    print("COMMAND="+shlex.join(command),flush=True)
    print("OUTPUT="+str(output),flush=True)
    if args.print_command:
        return 0
    result = subprocess.run(command,cwd=ROOT)
    if result.returncode:
        return result.returncode
    report = json.loads((output/"profile_flow_rollout.json").read_text())
    print("R21_ROLLOUT_TECHNICAL=PASS; GEOMETRY_STATUS="+str(report.get("status","UNKNOWN")))
    print("REPORT="+str(output/"profile_flow_rollout.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
