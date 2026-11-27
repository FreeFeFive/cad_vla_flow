"""Sequential A--E face-selection suite; orchestration uses only the standard library.

All five architectures finish validation-based training before any test evaluation.
D and E use the B/C validation winner's representation and fresh common initialization.
An interrupted variant resumes its own last.pt; completed variants are reused only
after checking their configuration, result, and checkpoint receipts.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
VARIANTS = tuple("ABCDE")
METRICS = ("pointer_top1", "pointer_top8", "pair_top1", "pair_top8", "operation_top1", "loss")
SCHEMA = "cad_vla_flow.face_selection_ablation_suite.v1"
PRESETS = {
    "smoke": dict(steps=400, max_train_rows=128, max_val_rows=32, max_test_rows=32),
    "full": dict(steps=3000, max_train_rows=0, max_val_rows=0, max_test_rows=0),
}


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(canonical(value))
    os.replace(temporary, path)


def immutable_json(path: Path, value: Any) -> None:
    content = canonical(value)
    try:
        with path.open("xb") as stream:
            stream.write(content)
    except FileExistsError:
        if path.read_bytes() != content:
            raise ValueError(f"Immutable configuration differs: {path}; use a new RUN_DIR")


def process_starttime(pid: int) -> str:
    try:
        # The comm field can contain spaces; field 22 is index 19 after ')'.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        try:
            return subprocess.check_output(
                ["ps", "-p", str(pid), "-o", "lstart="], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unavailable"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, default=os.environ.get("BASE_CONFIG"))
    parser.add_argument("--run-dir", type=Path, default=os.environ.get("RUN_DIR"))
    parser.add_argument("--run-parent", type=Path, default=os.environ.get("RUN_PARENT", "/data1/LFM_data/cad_vla_flow_runs"))
    parser.add_argument("--preset", choices=PRESETS, default=os.environ.get("PRESET", "smoke"))
    parser.add_argument("--resume", action="store_true", default=os.environ.get("RESUME") == "1")
    parser.add_argument("--foreground", action="store_true", default=os.environ.get("FOREGROUND") == "1")
    parser.add_argument("--prepare-only", action="store_true", help="Validate inputs and write frozen configs; do not train")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    return parser.parse_args()


def expand_config(value: Any, base: Path, key: str = "") -> Any:
    if isinstance(value, dict):
        return {name: expand_config(item, base, name) for name, item in value.items()}
    if isinstance(value, list):
        return [expand_config(item, base, key) for item in value]
    if not isinstance(value, str):
        return value
    expanded = os.path.expandvars(os.path.expanduser(value))
    if re.search(r"\$\{[^}]+\}|\$[A-Za-z_][A-Za-z0-9_]*", expanded):
        raise ValueError(f"Unresolved environment variable in config field {key}: {expanded}")
    is_path = key in {"vocab", "canonical_dataset_admission"} or key.endswith(
        ("_manifest", "_checkpoint", "_index", "_path", "_root", "_dir")
    )
    if expanded and is_path and "://" not in expanded:
        path = Path(expanded)
        return str((base / path).resolve() if not path.is_absolute() else path)
    return expanded


def settings(preset: str) -> dict[str, Any]:
    values: dict[str, Any] = dict(PRESETS[preset])
    values.update(batch_size=4, eval_every_steps=50, precision="bf16", num_workers=0,
                  seed=20260909, learning_rate=1e-4, weight_decay=0.05)
    for key in values:
        environment = "TRAIN_STEPS" if key == "steps" else key.upper()
        if environment in os.environ:
            values[key] = type(values[key])(os.environ[environment])
    for key in ("steps", "batch_size", "eval_every_steps"):
        if values[key] < 1:
            raise ValueError(f"{key} must be positive")
    for key in ("max_train_rows", "max_val_rows", "max_test_rows", "num_workers", "seed"):
        if values[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    if values["precision"] not in {"bf16", "fp32"}:
        raise ValueError("PRECISION must be bf16 or fp32; fp16 is not supported by this controlled step-budget experiment")
    if not math.isfinite(values["learning_rate"]) or values["learning_rate"] <= 0:
        raise ValueError("LEARNING_RATE must be finite and positive")
    if not math.isfinite(values["weight_decay"]) or values["weight_decay"] < 0:
        raise ValueError("WEIGHT_DECAY must be finite and nonnegative")
    return values


def source_fingerprints() -> dict[str, str]:
    files = list((PACKAGE_ROOT / "src/cad_vla_flow").glob("*.py"))
    files += [Path(__file__), PACKAGE_ROOT / "run_face_selection_ablations.sh"]
    return {str(path.relative_to(PACKAGE_ROOT)): sha256(path) for path in sorted(files)}


def prepare(args: argparse.Namespace) -> Path:
    if args.resume and args.run_dir is None:
        raise ValueError("--resume requires an explicit RUN_DIR/--run-dir")
    base_path = args.base_config
    if base_path is None:
        pointer = Path("/home/amax/LFM/latest_pointercad_all_q64_r13_full_run.path")
        base_path = Path(pointer.read_text().strip()) / "config_pointercad_all_q64.json"
    base_path = base_path.expanduser().resolve()
    config = expand_config(read_json(base_path), base_path.parent)
    run_dir = (args.run_dir or args.run_parent / (
        "cad_flow_face_selection_r20_" + args.preset + "_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )).expanduser().resolve()
    if args.resume:
        if not (run_dir / "suite.json").is_file():
            raise ValueError(f"No existing suite to resume: {run_dir}")
    elif run_dir.exists():
        raise ValueError(f"RUN_DIR already exists: {run_dir}; use --resume or a new directory")
    opts = settings(args.preset)
    config.setdefault("paths", {})["run_dir"] = str(run_dir)
    data = config.setdefault("data", {})
    data.update(num_points=512, num_workers=opts["num_workers"], seed=opts["seed"],
                **{key: opts[key] for key in ("max_train_rows", "max_val_rows", "max_test_rows")})
    config.setdefault("training", {}).update(
        batch_size=opts["batch_size"], max_train_steps=opts["steps"],
        eval_every_steps=opts["eval_every_steps"], precision=opts["precision"],
        seed=opts["seed"], val_max_batches=0,
    )
    config.setdefault("optimizer", {}).update(lr=opts["learning_rate"], weight_decay=opts["weight_decay"])
    config["face_selection_ablation"] = dict(opts, schema=SCHEMA, preset=args.preset,
        test_policy="after_all_five_training_runs", initialization="common_seed_fresh_heads_frozen_sonata",
        admission_receipt=str(run_dir / "admission_preflight.json"))
    provenance: dict[str, Any] = {}
    for key in ("train_manifest", "val_manifest", "test_manifest", "canonical_dataset_admission",
                "pointercad_brep_index", "pointer_brep_topology_index"):
        if data.get(key):
            path = Path(data[key])
            provenance[key] = {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
    for key in ("train_manifest", "val_manifest", "test_manifest"):
        if key not in provenance:
            raise ValueError(f"Missing data.{key} in base configuration")
    if config["paths"].get("vocab"):
        path = Path(config["paths"]["vocab"])
        provenance["vocab"] = {"path": str(path), "sha256": sha256(path)}
    cuda = os.environ.get("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_DEVICE", "3"))
    suite = dict(schema=SCHEMA, preset=args.preset, run_dir=str(run_dir),
        base_config={"path": str(base_path), "sha256": sha256(base_path)},
        config_sha256=hashlib.sha256(canonical(config)).hexdigest(),
        settings=opts, inputs=provenance, sources=source_fingerprints(),
        execution={"python": sys.executable, "device": args.device, "cuda_visible_devices": cuda,
                   "cad_vla_base_root": os.environ.get("CAD_VLA_BASE_ROOT"),
                   "sonata_source": os.environ.get("SONATA_SOURCE"),
                   "sonata_model_path": config.get("model", {}).get("sonata", {}).get("model_path"),
                   "pythonpath": os.environ.get("PYTHONPATH", "")},
        comparison={"variants": list(VARIANTS), "dense_selection_split": "validation",
                    "dense_selection_key": ["pointer_top1", "pointer_top8", "pair_top1"],
                    "tie_break": "B", "transfer_dense_weights": False,
                    "test_after_all_training": True, "same_seed_and_budget": True},
        interpretation=("smoke: engineering validation only; not evidence of an effectiveness gain"
                        if args.preset == "smoke" else "single-seed controlled experiment; report uncertainty before generalizing"))
    if not args.resume:
        run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        immutable_json(run_dir / "config.json", config)
        immutable_json(run_dir / "suite.json", suite)
        if not (run_dir / "state.json").exists():
            atomic_json(run_dir / "state.json", dict(status="prepared", updated_at=now(), variants={}))
    return run_dir


def validate_result(run_dir: Path, variant: str, dense_parent: str, *, split: str) -> dict[str, Any]:
    directory = run_dir / variant
    result = read_json(directory / "result.json")
    if result.get("technical_completion") is not True or result.get("variant") != variant:
        raise ValueError(f"{variant}: result does not certify completed training")
    if result.get("config_sha256") != sha256(directory / "config.json"):
        raise ValueError(f"{variant}: result config SHA256 differs from the frozen variant config")
    if variant in "DE" and result.get("dense_parent") != dense_parent:
        raise ValueError(f"{variant}: unexpected dense representation parent")
    for metric in METRICS:
        value = result.get(split, {}).get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{variant}: missing/non-finite {split}.{metric}")
        if metric != "loss" and not 0 <= value <= 1:
            raise ValueError(f"{variant}: {split}.{metric} must be a fraction in [0, 1]")
    expected_steps = read_json(run_dir / "suite.json")["settings"]["steps"]
    if result.get("steps") != expected_steps:
        raise ValueError(f"{variant}: incomplete step budget {result.get('steps')} != {expected_steps}")
    if not 1 <= int(result.get("best_step", 0)) <= expected_steps:
        raise ValueError(f"{variant}: invalid best_step")
    for key in (("train_rows", "val_rows", "test_rows") if split == "test" else ("train_rows", "val_rows")):
        if int(result.get(key, 0)) < 1:
            raise ValueError(f"{variant}: {key} must be positive")
    if not (directory / "best.pt").is_file() or (directory / "best.pt").stat().st_size == 0:
        raise ValueError(f"{variant}: best.pt missing/empty")
    return result


def receipt(run_dir: Path, variant: str, split: str, result: dict[str, Any]) -> dict[str, Any]:
    directory = run_dir / variant
    # Training receipt intentionally excludes test, which is populated later.
    portion = {key: result.get(key) for key in ("technical_completion", "variant", "dense_parent",
               "config_sha256", "validation", "best_step", "steps", "train_rows", "val_rows")}
    if split == "test":
        portion = result
    return dict(config_sha256=sha256(directory / "config.json"),
                checkpoint_sha256=sha256(directory / "best.pt"),
                result_sha256=hashlib.sha256(canonical(portion)).hexdigest())


def completed(run_dir: Path, variant: str, dense_parent: str, split: str) -> bool:
    path = run_dir / variant / f"{split}_receipt.json"
    if not path.is_file():
        return False
    result = validate_result(run_dir, variant, dense_parent, split=split)
    if read_json(path) != receipt(run_dir, variant, split, result):
        raise ValueError(f"{variant}: {split} completion receipt mismatch; inspect artifacts or use a new RUN_DIR")
    return True


def validate_comparability(run_dir: Path, variants: tuple[str, ...]) -> None:
    reference = read_json(run_dir / variants[0] / "result.json")
    for variant in variants[1:]:
        result = read_json(run_dir / variant / "result.json")
        for field in ("train_rows", "val_rows", "dataset_contract"):
            if result.get(field) != reference.get(field):
                raise ValueError(f"{variant}: {field} differs from A; this is not a controlled comparison")


def child_environment(suite: dict[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    execution = suite["execution"]
    additions = [str(PACKAGE_ROOT / "src"), str(PACKAGE_ROOT / "tools")]
    if execution["cad_vla_base_root"]:
        additions.append(str(Path(execution["cad_vla_base_root"]) / "src"))
    if execution["sonata_source"]:
        additions.append(execution["sonata_source"])
    if execution["pythonpath"]:
        additions.append(execution["pythonpath"])
    env.update(PYTHONPATH=os.pathsep.join(additions), PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
               TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES=execution["cuda_visible_devices"])
    return env


def call_training(run_dir: Path, variant: str, dense_parent: str, split: str,
                  suite: dict[str, Any], state: dict[str, Any]) -> None:
    directory = run_dir / variant
    command = [sys.executable, "-m", "cad_vla_flow.train_face_selection_ablation",
               "--config", str(directory / "config.json"), "--variant", variant,
               "--dense-parent", dense_parent, "--run-dir", str(directory),
               "--device", suite["execution"]["device"]]
    if split == "test":
        command += ["--evaluate-only", "--checkpoint", str(directory / "best.pt"), "--split", "test"]
    elif (directory / "last.pt").is_file():
        command += ["--resume", str(directory / "last.pt")]
    elif any((directory / name).exists() for name in (
        "best.pt", "result.json", "metrics.jsonl", "train_metrics.jsonl", "history.jsonl"
    )):
        raise ValueError(f"{variant}: unfinished training artifacts exist without last.pt; preserve them and use a new RUN_DIR")
    state.update(status="running", phase="train_and_validation" if split == "validation" else "test",
                 variant=variant, updated_at=now(), command=command)
    state["variants"].setdefault(variant, {}).update({split: "running", "started_at": now()})
    atomic_json(run_dir / "state.json", state)
    print(f"[{now()}] START {variant} {split}: {shlex.join(command)}", flush=True)
    log_path = directory / ("test.log" if split == "test" else "train.log")
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{now()}] START {shlex.join(command)}\n")
        log.flush()
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, cwd=PACKAGE_ROOT,
                                 env=child_environment(suite), start_new_session=True)
        state["child_pid"] = child.pid
        state["child_pid_starttime"] = process_starttime(child.pid)
        try:
            while child.poll() is None:
                state["updated_at"] = now()
                atomic_json(run_dir / "state.json", state)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            except ProcessLookupError:
                pass
            raise
    state.pop("child_pid", None)
    state.pop("child_pid_starttime", None)
    if child.returncode != 0:
        raise RuntimeError(f"Variant {variant} {split} exited {child.returncode}; inspect {log_path}")
    result = validate_result(run_dir, variant, dense_parent, split=split)
    atomic_json(directory / f"{split}_receipt.json", receipt(run_dir, variant, split, result))
    state["variants"][variant].update({split: "complete", "finished_at": now()})
    state["updated_at"] = now()
    atomic_json(run_dir / "state.json", state)
    print(f"[{now()}] COMPLETE {variant} {split}", flush=True)


def summarize(run_dir: Path, suite: dict[str, Any], state: dict[str, Any]) -> None:
    results = {}
    for variant in VARIANTS:
        path = run_dir / variant / "result.json"
        if path.is_file():
            results[variant] = read_json(path)
    summary = dict(schema=SCHEMA, status=state["status"], updated_at=now(),
                   interpretation=suite["interpretation"], dense_parent=state.get("dense_parent"),
                   selection_split="validation", variants=results, error=state.get("error"))
    atomic_json(run_dir / "summary.json", summary)
    lines = ["# Face-selection ablations A–E", "", f"Status: {state['status']}", "",
             suite["interpretation"], "", "D/E representation parent: " + str(state.get("dense_parent", "pending")), "",
             "| Variant | Split | Pointer@1 | Pointer@8 | Pair@1 | Pair@8 | Op@1 | Loss |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for variant, result in results.items():
        for split in ("validation", "test"):
            metrics = result.get(split) or {}
            if all(isinstance(metrics.get(key), (float, int)) for key in METRICS):
                lines.append(f"| {variant} | {split} | " + " | ".join(f"{metrics[key]:.6f}" for key in METRICS) + " |")
    if state.get("error"):
        lines += ["", "Failure: " + state["error"]]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_suite(run_dir: Path) -> int:
    with (run_dir / ".suite.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Suite already running: {run_dir}", file=sys.stderr)
            return 2
        suite = read_json(run_dir / "suite.json")
        config = read_json(run_dir / "config.json")
        state = read_json(run_dir / "state.json")
        state.update(status="running", pid=os.getpid(), pid_starttime=process_starttime(os.getpid()), updated_at=now())
        state.pop("error", None)
        atomic_json(run_dir / "state.json", state)
        (run_dir / "suite.pid").write_text(str(os.getpid()) + "\n")
        (run_dir / "suite.pid_starttime").write_text(state["pid_starttime"] + "\n")
        atomic_json(run_dir / "FINAL_STATUS.json", {"status": "RUNNING", "technical_completion": False, "updated_at": now()})
        def interrupted(signum: int, _frame: Any) -> None:
            raise KeyboardInterrupt(f"Received signal {signum}")
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        try:
            if sha256(run_dir / "config.json") != suite["config_sha256"]:
                raise ValueError("Suite config SHA256 mismatch")
            if source_fingerprints() != suite["sources"]:
                raise ValueError("Source files changed after preparation; use a new RUN_DIR")
            for item in suite["inputs"].values():
                if sha256(Path(item["path"])) != item["sha256"]:
                    raise ValueError(f"Input changed after preparation: {item['path']}")
            # A stale runner may have died with a surviving GPU child. Do not overlap it.
            old_pid = state.get("child_pid")
            if (old_pid and state.get("child_pid_starttime") != "unavailable"
                    and process_starttime(int(old_pid)) == state.get("child_pid_starttime")):
                raise RuntimeError(f"Previous child process {old_pid} is still alive; wait for it before resuming")
            dense_parent = "B"
            for variant in VARIANTS:
                if variant == "D":
                    validate_comparability(run_dir, ("A", "B", "C"))
                    candidates = {v: validate_result(run_dir, v, "B", split="validation")["validation"] for v in "BC"}
                    key = suite["comparison"]["dense_selection_key"]
                    dense_parent = max("BC", key=lambda name: tuple(candidates[name][metric] for metric in key))
                    selection = dict(dense_parent=dense_parent, split="validation", lexicographic_key=key,
                                     tie_break="B", metrics=candidates, transfer_weights=False)
                    immutable_json(run_dir / "dense_parent_selection.json", selection)
                    state["dense_parent"] = dense_parent
                directory = run_dir / variant
                directory.mkdir(exist_ok=True)
                variant_config = copy.deepcopy(config)
                variant_config["paths"]["run_dir"] = str(directory)
                variant_config["face_selection_ablation"].update(variant=variant, dense_parent=dense_parent)
                immutable_json(directory / "config.json", variant_config)
                if completed(run_dir, variant, dense_parent, "validation"):
                    print(f"[{now()}] REUSE {variant} validated training receipt", flush=True)
                    continue
                call_training(run_dir, variant, dense_parent, "validation", suite, state)
                summarize(run_dir, suite, state)
            # First test invocation occurs only after A, B, C, D, E have trained.
            validate_comparability(run_dir, VARIANTS)
            for variant in VARIANTS:
                if completed(run_dir, variant, dense_parent, "test"):
                    print(f"[{now()}] REUSE {variant} validated test receipt", flush=True)
                    continue
                call_training(run_dir, variant, dense_parent if variant in "DE" else "B", "test", suite, state)
                summarize(run_dir, suite, state)
            state.update(status="complete", updated_at=now(), phase="complete", variant=None)
            status = dict(status="COMPLETE", technical_completion=True, updated_at=now(),
                          effectiveness_claim=False, interpretation=suite["interpretation"])
            code = 0
        except BaseException as error:
            state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                         error=f"{type(error).__name__}: {error}", updated_at=now())
            status = dict(status=state["status"].upper(), technical_completion=False,
                          error=state["error"], updated_at=now(), effectiveness_claim=False)
            print(state["error"], file=sys.stderr, flush=True)
            code = 130 if isinstance(error, KeyboardInterrupt) else 1
        atomic_json(run_dir / "state.json", state)
        atomic_json(run_dir / "FINAL_STATUS.json", status)
        summarize(run_dir, suite, state)
        return code


def main() -> int:
    args = parse_args()
    if args.worker:
        if args.run_dir is None:
            raise ValueError("Worker requires --run-dir")
        return run_suite(args.run_dir.resolve())
    run_dir = prepare(args)
    monitor = [sys.executable, str(PACKAGE_ROOT / "tools/monitor_face_selection_ablations.py"), "--run-dir", str(run_dir)]
    print(f"RUN_DIR={run_dir}\nCONFIG={run_dir / 'config.json'}\nLOG={run_dir / 'suite.log'}", flush=True)
    print("MONITOR=" + shlex.join(monitor), flush=True)
    print("WATCH=" + shlex.join(monitor + ["--watch", "10"]), flush=True)
    if args.prepare_only:
        print("PREPARED (training has not started)", flush=True)
        return 0
    if args.foreground:
        return run_suite(run_dir)
    command = ["nohup", sys.executable, str(Path(__file__).resolve()), "--worker", "--run-dir", str(run_dir)]
    with (run_dir / "suite.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True, cwd=PACKAGE_ROOT)
    print(f"LAUNCHED PID={process.pid} PID_STARTTIME={process_starttime(process.pid)}", flush=True)
    print("COMMAND=" + shlex.join(command), flush=True)
    print("Launched in background; consult FINAL_STATUS.json for actual completion.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Face-selection suite: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(2)
