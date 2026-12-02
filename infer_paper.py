#!/usr/bin/env python3
"""论文模型完整推理：当前STEP＋当前点云＋目标点云＋文本 → 动作＋新STEP。"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch

from minimal_cad.data import DEFAULT_CHECKPOINT as FRONTEND_CHECKPOINT
from minimal_cad.data import DEFAULT_CONFIG, frozen_features, sample_encoded_indices
from minimal_cad.io import atomic_json, digest
from minimal_cad.runtime import RUNS, WEIGHTS, configure_imports, freecad_command

configure_imports()
from minimal_cad.model import MinimalCADModel, ModelConfig
from minimal_cad.standalone_inference import (
    build_observation,
    encode_instruction,
    execute_without_target,
    load_cloud,
    prepare_current_step,
)

DEFAULT_CHECKPOINT = WEIGHTS / "actor" / "paper-main.pt"
PAPER_CHECKPOINT_SHA256 = (
    "13d2cf73ed77648664c883ae4eb5dd51ba6a131a4e153b6fe70826f085c3c31f"
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--current-step", type=Path, required=True, help="当前实体STEP；毫米单位"
    )
    parser.add_argument(
        "--current-points",
        type=Path,
        required=True,
        help="当前点云，和STEP位于同一坐标系",
    )
    parser.add_argument(
        "--target-points", type=Path, required=True, help="目标点云，无需目标STEP"
    )
    parser.add_argument("--text", required=True, help="与训练词表相符的英文建模指令")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--device", default="cuda:0", help="冻结Sonata前端需要CUDA，例如cuda:0"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="新目录；省略则自动创建独立目录"
    )
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument(
        "--freecad-cmd",
        type=Path,
        default=freecad_command(),
    )
    parser.add_argument(
        "--timeout", type=int, default=180, help="每个CAD子进程超时秒数"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="只验证输入并提取几何，不加载GPU模型",
    )
    args = parser.parse_args(argv)
    for field in (
        "current_step",
        "current_points",
        "target_points",
        "checkpoint",
        "freecad_cmd",
    ):
        path = getattr(args, field).expanduser().resolve()
        if not path.is_file():
            parser.error(f"{field}文件不存在：{path}")
        setattr(args, field, path)
    if not os.access(args.freecad_cmd, os.X_OK):
        parser.error("freecad-cmd不可执行")
    if not args.text.strip() or args.timeout < 1 or args.seed < 0:
        parser.error("文本不能为空，timeout需为正数，seed需为非负整数")
    if args.output_dir is not None and args.output_dir.exists():
        parser.error("output-dir已存在，拒绝覆盖；请指定新目录")
    return args


def load_actor(path, device):
    sha256 = digest(path)
    if (
        path.resolve() == DEFAULT_CHECKPOINT.resolve()
        and sha256 != PAPER_CHECKPOINT_SHA256
    ):
        raise ValueError("论文主模型文件的SHA256与已核实版本不一致")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        payload.get("schema") != "cad_autonomous.checkpoint.v3"
        or payload.get("decode_policy") != "autonomous_v3_no_semantic_override"
    ):
        raise ValueError("需要自主v3模型权重")
    cfg = ModelConfig(**payload["model_config"])
    spec = payload["spec"]
    if (
        asdict(cfg) != payload["model_config"]
        or spec["model_config"] != payload["model_config"]
    ):
        raise ValueError("权重中的模型配置与数据契约不一致")
    model = MinimalCADModel(cfg, spec["profile_contract"], spec["distance_contract"])
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval().requires_grad_(False), spec, sha256


@torch.inference_mode()
def predict(model, features, device):
    if not features or not all(
        isinstance(value, torch.Tensor) for value in features.values()
    ):
        raise ValueError("features必须是未添加batch维度的张量字典")
    batch = {
        key: value.detach().clone().unsqueeze(0).to(device)
        for key, value in features.items()
    }
    # No teacher parents, GT codes, target actions, repairs or candidate search.
    prediction = model.sample_flow(model(batch))
    return {key: value[0].detach().cpu().tolist() for key, value in prediction.items()}


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    if not args.prepare_only and (
        device.type != "cuda" or not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "完整推理的冻结Sonata前端需要可用CUDA；可先用--prepare-only检查输入"
        )
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    current, target = load_cloud(args.current_points), load_cloud(args.target_points)
    # Loading the small actor on CPU also validates its schema before CAD work.
    model, spec, sha256 = load_actor(args.checkpoint, torch.device("cpu"))
    sampling = spec.get("post_sonata_sampling")
    language, text_receipt = encode_instruction(args.text, spec)
    frontend_config = json.loads(DEFAULT_CONFIG.read_text())
    if args.output_dir is None:
        parent = RUNS
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="cad_full_inference_", dir=parent))
    else:
        output = args.output_dir.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=False)
    inputs = {
        "current_step": args.current_step,
        "current_points": args.current_points,
        "target_points": args.target_points,
    }
    summary = {
        "schema": "cad_autonomous.user_input_inference.v1",
        "status": "RUNNING",
        "inputs": {key: str(value) for key, value in inputs.items()},
        "input_sha256": {key: digest(value) for key, value in inputs.items()},
        "text": text_receipt,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256,
        "paper_main_checkpoint": sha256 == PAPER_CHECKPOINT_SHA256,
        "device": str(device),
        "seed": args.seed,
        "prepare_only": args.prepare_only,
        "target_STEP_used": False,
        "teacher_used": False,
        "trained": False,
        "candidate_count": 1,
        "script_sha256": digest(__file__),
    }
    atomic_json(output / "summary.json", summary)
    print(f"输出目录：{output}", flush=True)
    started = time.monotonic()
    try:
        print("1/4 校验当前STEP并提取面、边和支持平面", flush=True)
        geometry = prepare_current_step(
            args.current_step, output, args.freecad_cmd, args.seed, args.timeout
        )
        item, metadata = build_observation(
            current, target, geometry, frontend_config, args.seed,
            full_cloud=sampling is not None,
        )
        atomic_json(output / "observation.json", metadata)
        summary["observation"] = {
            "scale_mm": metadata["scale_mm"],
            "normals": metadata["normals"],
            "entity_count": len(metadata["entities"]),
        }
        if args.prepare_only:
            summary["status"] = "PREPARED"
            return 0
        print("2/4 从输入点云和当前BRep重新计算冻结前端特征", flush=True)
        from tools.run_multistep_closed_loop import load_frontend

        frontend, receipt = load_frontend(device)
        # Preserve the precision policy used to create the original frontend cache.
        torch.set_float32_matmul_precision("highest")
        indices = None
        if sampling is not None:
            indices = sample_encoded_indices(
                item, sampling["count"], sampling["seed"], method=sampling["method"]
            )
            summary["observation"]["post_sonata_sampling"] = {
                **sampling,
                "input_points": [len(current["points"]), len(target["points"])],
                "valid_tokens": [int(index.ge(0).sum()) for index in indices],
            }
        features = frozen_features(frontend, item, device, encoded_point_indices=indices)
        for name in (
            "base_operation_logits",
            "base_pointer_logits",
            "operation_mask",
            "extent_mask",
            "direction_mask",
        ):
            features.pop(name, None)
        features.update(language)
        del frontend
        summary["frontend"] = {
            "checkpoint": str(FRONTEND_CHECKPOINT),
            "checkpoint_sha256": receipt["checkpoint_sha256"],
            "sonata_sha256": receipt["sonata_checkpoint_sha256"],
            "recomputed": True,
        }
        print("3/4 预测动作、草图、FSQ码及Flow连续参数", flush=True)
        model.to(device)
        torch.set_float32_matmul_precision("high")
        prediction = predict(model, features, device)
        atomic_json(output / "prediction.json", prediction)
        summary["prediction"] = str(output / "prediction.json")
        summary["action"] = {
            "operation": spec["operations"][prediction["operation"]],
            "support_pointer": prediction["pointer"],
            "distance_mm": prediction["distance_mm"],
            "profile_count": prediction["profile_count"],
        }
        print("4/4 将预测动作执行到输入STEP并导出结果", flush=True)
        execution = execute_without_target(
            {"metadata": metadata, "features": features},
            prediction,
            spec,
            output,
            args.freecad_cmd,
            args.timeout,
        )
        summary["execution"] = execution
        if (
            not execution["executed"]
            or not execution["solid_valid"]
            or not execution.get("output_step")
        ):
            summary["status"] = "CAD_FAILED"
            print(f"预测已保存，CAD执行未通过：{execution.get('error')}", flush=True)
            return 2
        source = Path(execution["output_step"])
        if not source.is_file() or source.stat().st_size == 0:
            raise RuntimeError("执行器没有导出非空STEP文件")
        shutil.copyfile(source, output / "result.step")
        summary.update(
            status="COMPLETE",
            result_step=str(output / "result.step"),
            result_step_sha256=digest(output / "result.step"),
        )
        print(
            f"动作：{output / 'action.json'}\nSTEP：{output / 'result.step'}",
            flush=True,
        )
        return 0
    except Exception as error:
        summary.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["elapsed_seconds"] = time.monotonic() - started
        atomic_json(output / "summary.json", summary)


if __name__ == "__main__":
    raise SystemExit(main())
