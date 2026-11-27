#!/usr/bin/env python3
"""R21 isolated full-model trainer launcher. Never modifies datasets or old runs."""
from __future__ import annotations
import argparse
import copy
import datetime as dt
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cad_vla_flow.dense1088_contract import MODE, validate_dense1088_model_config


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name+f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temporary, path)


def expand(value):
    if isinstance(value, dict):
        return {k:expand(v) for k,v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, str):
        result = os.path.expandvars(value)
        if "${" in result:
            raise ValueError(f"unresolved environment variable: {result}")
        return result
    return value


def source_hashes():
    return {str(p.relative_to(ROOT)): digest(p) for folder in ("src", "tools")
            for p in sorted((ROOT/folder).rglob("*.py"))}


def make_config(base, run_dir, *, preset, steps=None, r20_c=None):
    cfg = copy.deepcopy(base)
    model = cfg["model"]
    model.update(point_memory_mode=MODE, hidden_dim=1088, num_heads=16, num_state_tokens=8)
    model["profile_flow"].update(hidden_dim=1088, heads=16)
    model["sonata"].update(freeze=True, train_last_stages=0)
    validate_dense1088_model_config(model)
    cfg.pop("face_selection_ablation", None)
    cfg["paths"]["run_dir"] = str(run_dir)
    cfg.setdefault("project", {}).update(name="cad_vla_dense1088_full_r21", strict_production=True,
        require_canonical_dataset_admission=True, require_gt_profile_roundtrip=True,
        architecture_variant=validate_dense1088_model_config(model),
        training_policy="r21_full_graph_supervised_no_rl")
    smoke = preset == "smoke"
    total = steps if steps is not None else (80 if smoke else 3000)
    if total < 1:
        raise ValueError("training steps must be positive")
    cfg["data"].update(num_points=512, num_workers=0, seed=20260910,
        max_train_rows=32 if smoke else 0, max_val_rows=4 if smoke else 0,
        require_profile_target=True, require_pointercad_brep=True)
    # Rebuild the training policy so stale R13 curriculum/warm-start/oracle
    # flags cannot silently freeze new heads or load incompatible weights.
    selection = copy.deepcopy(cfg.get("training", {}).get("best_validation_metric"))
    cfg["training"] = dict(seed=20260910, validation_seed=2026091001, precision="bf16",
        batch_size=1, max_train_steps=total, max_grad_norm=1.0, log_every_steps=1,
        eval_every_steps=min(20 if smoke else 100,total), save_every_steps=min(20 if smoke else 100,total),
        val_max_batches=4 if smoke else 0,
        r20_c_checkpoint=str(r20_c) if r20_c else None)  # smoke: 4 small batches; full: all
    if isinstance(selection, dict) and selection:
        cfg["training"]["best_validation_metric"] = selection
    cfg["optimizer"] = dict(lr=1e-4, weight_decay=.05, warmup_steps=min(10 if smoke else 100,total))
    if smoke:
        cfg["loss"].update(profile_state_steps=2, profile_rollout_steps=2)
    inference = cfg.setdefault("inference", {})
    for key in ("geals", "structured_search", "nested_module_search", "nested_module_topk", "serial_top8", "repair_search", "geometry_repair"):
        inference.pop(key, None)
    inference.update(candidate_count=8, execute_top_k=8, pointer_mode="predicted", ablation_mode="none")
    cfg["dense1088_run"] = dict(schema="cad_vla_flow.dense1088_run.v1", preset=preset,
        geometry_width=1088, max_point_tokens_per_surface=512,
        initialization="r20_c_geometry_skeleton_only" if r20_c else "frozen_sonata_fresh_full_model",
        smoke_is_effectiveness_evidence=False, rl_trained=False,
        search_policy="existing_eight_complete_candidates_not_per_parent_top8_tree")
    return cfg


def bindings(cfg):
    files = {"vocab": cfg["paths"]["vocab"]}
    files.update({k:cfg["data"][k] for k in ("train_manifest","val_manifest","test_manifest",
                  "canonical_dataset_admission","pointercad_brep_index","pointer_brep_topology_index",
                  "smoke_subset_receipt") if cfg["data"].get(k)})
    sonata = cfg["model"]["sonata"]
    p = Path(sonata["model_path"])
    if p.is_dir():
        p /= sonata.get("checkpoint_name","sonata.pth")
    files["sonata"] = str(p)
    if cfg["training"].get("r20_c_checkpoint"):
        files["r20_c_checkpoint"] = cfg["training"]["r20_c_checkpoint"]
    return {key: {"path":str(Path(path).resolve()), "sha256":digest(path)} for key,path in files.items()}


def runtime_check(device):
    modules = ("cad_foundation.vla.point_delta", "cad_foundation.vla.point_delta_dataset",
               "cad_foundation.vla.sonata_encoder", "cad_foundation.training.train_cad_vla",
               "cad_vla_flow.train", "cad_vla_flow.rollout_profile")
    receipt = {}
    for name in modules:
        module = importlib.import_module(name)
        print("IMPORT_OK", name, module.__file__, flush=True)
        receipt[name] = {"path":str(Path(module.__file__).resolve()), "sha256":digest(module.__file__)}
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no CPU fallback")
    if device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("R21 launcher defaults to bf16 and requires a bf16-capable GPU")
    return receipt


def process_start(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
    except (OSError, IndexError):
        try:
            return subprocess.check_output(["ps","-p",str(pid),"-o","lstart="],text=True).strip()
        except (OSError,subprocess.CalledProcessError):
            return "unavailable"


def worker(run, resume=False):
    with (run/".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        child = None
        status = dict(schema="cad_vla_flow.dense1088_status.v1", status="RUNNING",
            technical_completion=False, quality_completion=None, phase="dependency_preflight",
            pid=os.getpid(), pid_starttime=process_start(os.getpid()), heartbeat=now())
        atomic(run/"FINAL_STATUS.json", status)
        try:
            launch = read(run/"launch.json")
            cfg = read(run/"config.json")
            if launch["config_sha256"] != digest(run/"config.json") or launch["sources"] != source_hashes():
                raise ValueError("configuration/source changed; create a new run")
            if launch["python"] != sys.executable or launch["cuda_visible_devices"] != os.environ.get("CUDA_VISIBLE_DEVICES",""):
                raise ValueError("Python/GPU environment changed; create a new run")
            dependencies = runtime_check(launch["device"])
            if (run/"dependencies.json").exists() and read(run/"dependencies.json") != dependencies:
                raise ValueError("external dependency source changed; create a new run")
            atomic(run/"dependencies.json", dependencies)
            status.update(phase="verify_input_bindings", heartbeat=now())
            atomic(run/"FINAL_STATUS.json", status)
            if bindings(cfg) != launch["inputs"]:
                raise ValueError("dataset, vocab, BRep index or pretrained weights changed")
            command = [sys.executable,"-u","-m","cad_vla_flow.train","--config",str(run/"config.json"),"--device",launch["device"]]
            if resume:
                if not (run/"latest.pt").is_file():
                    raise FileNotFoundError("No latest.pt to resume; launch a new run")
                command.extend(["--resume",str(run/"latest.pt")])
            print("TRAIN_COMMAND="+shlex.join(command),flush=True)
            with (run/"train.log").open("a") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=ROOT)
                status.update(phase="training_or_data_preflight", train_pid=child.pid)
                while child.poll() is None:
                    status["heartbeat"] = now()
                    atomic(run/"FINAL_STATUS.json",status)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                code = child.returncode
            if code != 0:
                raise RuntimeError(f"training exited {code}; inspect {run/'train.log'}")
            for name in ("best.pt","final.pt","latest.pt"):
                if not (run/name).is_file():
                    raise RuntimeError(f"training returned 0 without {name}")
            status.update(status="COMPLETE", phase="complete", technical_completion=True, exit_code=0,
                          note="training completed; real CAD quality has NOT been evaluated")
            return 0
        except BaseException as error:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
            status.update(status="FAILED", phase="failed", exit_code=1,
                          error=f"{type(error).__name__}: {error}")
            traceback.print_exc()
            return 1
        finally:
            status["heartbeat"] = now()
            atomic(run/"FINAL_STATUS.json", status)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-config",type=Path,default=os.environ.get("BASE_CONFIG"))
    p.add_argument("--run-dir",type=Path,default=os.environ.get("RUN_DIR"))
    p.add_argument("--run-parent",type=Path,default=os.environ.get("RUN_PARENT","/data1/LFM_data/cad_vla_flow_runs"))
    p.add_argument("--preset",choices=("smoke","full"),default="smoke")
    p.add_argument("--steps",type=int,default=int(os.environ["TRAIN_STEPS"]) if "TRAIN_STEPS" in os.environ else None)
    p.add_argument("--r20-c-checkpoint",type=Path,default=os.environ.get("R20_C_CHECKPOINT"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--prepare-only",action="store_true")
    p.add_argument("--foreground",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--start-prepared",action="store_true",help="Start a previously --prepare-only run; requires --run-dir")
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return worker(args.run_dir.resolve(),args.resume)
    if args.resume and args.start_prepared:
        p.error("--resume and --start-prepared are mutually exclusive")
    if args.resume or args.start_prepared:
        if not args.run_dir:
            p.error("--resume/--start-prepared requires --run-dir")
        run = args.run_dir.resolve()
        previous_status = read(run/"FINAL_STATUS.json")["status"]
        if previous_status == "COMPLETE":
            raise ValueError("run already completed; do not train it again")
        if args.start_prepared and previous_status != "PREPARED":
            raise ValueError("--start-prepared requires status=PREPARED")
        if args.resume and not (run/"latest.pt").is_file():
            raise FileNotFoundError("No latest.pt to resume; use a new run")
        with (run/".worker.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock,fcntl.LOCK_UN)
    else:
        base = args.base_config
        if base is None:
            previous = Path("/home/amax/LFM/latest_pointercad_all_q64_r13_full_run.path").read_text().strip()
            base = Path(previous)/"config_pointercad_all_q64.json"
        raw = read(base) if base.suffix == ".json" else __import__("yaml").safe_load(base.read_text())
        run = (args.run_dir or args.run_parent/("cad_flow_dense1088_r21_"+args.preset+"_"+dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
        if run.exists():
            raise FileExistsError(f"run already exists: {run}; choose a fresh directory")
        cfg = make_config(raw, run, preset=args.preset, steps=args.steps, r20_c=args.r20_c_checkpoint)
        cfg = expand(cfg)
        # Paths in a source config are interpreted relative to that file,
        # never relative to the newly created run directory.
        for section, keys in (("paths",("vocab",)), ("data",("train_manifest","val_manifest","test_manifest","canonical_dataset_admission","pointercad_brep_index","pointer_brep_topology_index"))):
            for key in keys:
                if not cfg[section].get(key):
                    continue
                path = Path(cfg[section][key]).expanduser()
                cfg[section][key] = str((base.resolve().parent/path).resolve())
        sonata_path = Path(cfg["model"]["sonata"]["model_path"]).expanduser()
        cfg["model"]["sonata"]["model_path"] = str((base.resolve().parent/sonata_path).resolve())
        if args.r20_c_checkpoint:
            cfg["training"]["r20_c_checkpoint"] = str(args.r20_c_checkpoint.resolve())
        run.mkdir(parents=True,exist_ok=False)
        if args.preset == "smoke":
            from cad_vla_flow.smoke_subset import prepare_config
            cfg = prepare_config(cfg,run)
        inputs = bindings(cfg)
        atomic(run/"config.json",cfg)
        atomic(run/"architecture.json",validate_dense1088_model_config(cfg["model"]))
        atomic(run/"launch.json",dict(schema="cad_vla_flow.dense1088_launch.v1", base_config=str(base.resolve()),
            base_sha256=digest(base), config_sha256=digest(run/"config.json"), inputs=inputs,
            sources=source_hashes(), python=sys.executable, device=args.device,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES",""), created=now()))
        atomic(run/"FINAL_STATUS.json",dict(status="PREPARED",technical_completion=False,quality_completion=None))
    print("RUN_DIR="+str(run),flush=True)
    print("CONFIG="+str(run/"config.json"),flush=True)
    print("LOG="+str(run/"train.log"),flush=True)
    print("MONITOR="+shlex.join([sys.executable,str(ROOT/"tools/monitor_dense1088_full.py"),"--run-dir",str(run),"--watch","10"]),flush=True)
    if args.prepare_only:
        print("PREPARED_ONLY: no training launched",flush=True)
        return 0
    if args.foreground:
        return worker(run,args.resume)
    command = ["nohup",sys.executable,"-u",str(Path(__file__).resolve()),"--worker","--run-dir",str(run)]
    if args.resume:
        command.append("--resume")
    with (run/"launcher.log").open("a") as log:
        child = subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                 cwd=ROOT,start_new_session=True)
    print(f"LAUNCHED PID={child.pid}; inspect FINAL_STATUS.json for actual training completion",flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"R21 ERROR: {type(error).__name__}: {error}",file=sys.stderr)
        raise SystemExit(2)
