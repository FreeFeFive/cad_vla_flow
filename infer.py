#!/usr/bin/env python3
"""从这里 F5/单步调试：观察 → 离散动作/层级草图 → FSQ → Flow → 可选 CAD。

默认：CPU、val 的 0/6/25 三条、已训练权重、冻结特征缓存、逐模块 GT 诊断。
本文件不训练、不选最优候选、不修改已有 run。入口说明见 INFERENCE_DEBUG_ZH.md。
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / "cad_vla_flow_runs/cad_autonomous_real1000_20260917_v1"
# 直接运行本文件即可，不必手动拼接旧版依赖的 PYTHONPATH。
# 放在既有 PYTHONPATH 前面，避免误导入服务器上更早的 cad_vla_flow 包。
sys.path[:0] = [str(ROOT), str(ROOT.parent / "CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src"),
                str(ROOT.parent), "/data1/models-sht/models/repos/sonata"]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch
from minimal_cad.data import load_cache, load_frozen_c, frozen_features, DEFAULT_CONFIG, DEFAULT_CHECKPOINT
from minimal_cad.debug_report import compare, counterfactuals, case_details, json_value, shapes, trace_shapes
from minimal_cad.io import atomic_json, digest
from minimal_cad.model import MinimalCADModel, ModelConfig
from tools.prepare_autonomous_cache import REMOVED_FEATURES


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RUN / "train_v1/final.pt")
    parser.add_argument("--cache", type=Path, default=RUN / "cache1000/cache.pt")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--rows", type=int, nargs="+", default=[0, 6, 25], help="零起始行号；val≤4，train≤32")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--frontend", choices=("cache", "recompute"), default="cache",
                        help="cache 从冻结特征开始；recompute 从所选案例已采样点云/BRep 重跑冻结前端")
    parser.add_argument("--prepared-dir", type=Path, default=RUN / "prepared1000")
    parser.add_argument("--output-dir", type=Path, help="必须是不存在的新目录；默认自动创建独立目录")
    parser.add_argument("--no-diagnostics", action="store_true", help="仅真实推理和事后对比，不运行 GT 条件干预")
    parser.add_argument("--execute-cad", action="store_true", help="仅执行真实预测；GT 干预结果绝不执行")
    parser.add_argument("--breakpoint", action="store_true", help="在每条真实前向前进入 pdb；IDE 可直接下断点")
    args = parser.parse_args(argv)
    budget = 4 if args.split == "val" else 32
    if not 1 <= len(args.rows) <= budget or len(set(args.rows)) != len(args.rows) or min(args.rows) < 0:
        parser.error(f"需要 1..{budget} 个互不重复的非负行号")
    if args.frontend == "recompute" and args.device != "cuda:0":
        parser.error("重算 Sonata 前端需要 --device cuda:0；CPU 请使用默认 --frontend cache")
    if args.output_dir is not None and args.output_dir.exists():
        parser.error("output-dir 已存在，拒绝覆盖；请使用新名称或省略此参数")
    return args


def load_actor(checkpoint, spec, device):
    """断点 A：查看 checkpoint 的 model_config 和真正加载的网络参数。"""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if (payload.get("schema") != "cad_autonomous.checkpoint.v3"
            or payload.get("decode_policy") != "autonomous_v3_no_semantic_override"):
        raise ValueError("需要自主 v3 checkpoint")
    if payload["spec"] != spec:
        raise ValueError("checkpoint 与缓存的完整数据/FSQ 契约不一致")
    model = MinimalCADModel(ModelConfig(**payload["model_config"]),
                            spec["profile_contract"], spec["distance_contract"])
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, payload


def load_frontend(device):
    from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
    config = json.loads(DEFAULT_CONFIG.read_text())
    receipt = json.loads(Path(config["data"]["smoke_subset_receipt"]).read_text())
    vocab = FusionPointDeltaVocabulary.load(Path(config["paths"]["vocab"]))
    return load_frozen_c(DEFAULT_CHECKPOINT, config, receipt, vocab, torch.device(device))


def observe(args, row, index, frontend):
    """断点 B：只把 observations/features 交给网络，targets 留在外面。

    recompute 从 prepared 单案例中的 [512,3] 点云与面/边张量开始。
    原始毫米点云的归一化和采样见 probe_inputs.rebuild_probe_observation。
    """
    raw_shapes, frontend_trace, parity = None, [], None
    if frontend is None:
        unbatched = row["features"]
    else:
        prepared = torch.load(args.prepared_dir / args.split / f"{index:04d}.pt",
                              map_location="cpu", weights_only=False)
        if prepared["metadata"]["sample_id"] != row["metadata"]["sample_id"]:
            raise ValueError("prepared 与缓存的案例身份不一致")
        observation = prepared["observation"]
        raw_shapes = shapes(observation)
        # 原缓存生成使用默认 highest；Actor 训练使用 high，分别保持各自设置。
        precision = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            with trace_shapes(frontend, frontend=True) as frontend_trace:
                unbatched = frozen_features(frontend, observation, torch.device(args.device))
        finally:
            torch.set_float32_matmul_precision(precision)
        for key in REMOVED_FEATURES:
            unbatched.pop(key, None)
        if unbatched.keys() != row["features"].keys():
            raise ValueError("重算前端的特征字段与原缓存不一致")
        parity = {}
        for key, value in unbatched.items():
            old = row["features"][key]
            torch.testing.assert_close(value, old, rtol=1e-4, atol=1e-5)
            parity[key] = float((value.float() - old.float()).abs().max())
    features = {key: value.unsqueeze(0).to(args.device) for key, value in unbatched.items()}
    return features, {"mode": args.frontend, "raw_observation_shapes": raw_shapes,
                      "feature_shapes": shapes(features), "frontend_trace": frontend_trace,
                      "recomputed_vs_cache_max_abs": parity}


def report_markdown(cases):
    lines = ["# 小样本推理调试", "", "行号从 0 开始。这是所选案例的诊断，不是重新评估整个 val100。",
        "Profile 数值按 GT 槽位对齐，需结合支持面/拓扑判断；不代表曲面距离。GT 干预是诊断，不是自主准确率。", "",
        "| 案例 | 条件 | Profile MAE mm | Profile 最大误差 mm | Distance 误差 mm |",
        "|---|---|---:|---:|---:|"]
    for case in cases:
        stages = [("free_FSQ_center", case["metrics"]["physical"], False),
                  ("free_after_Flow", case["metrics"]["physical"], True)]
        stages += [(x["name"], x["physical"], True) for x in case["counterfactuals"]]
        for name, physical, after in stages:
            p = physical["per_task"][0]
            stem = "final" if after else "coarse"
            lines.append(f'| {case["split"]}[{case["row"]}] | {name} | '
                         f'{p[f"profile_{stem}_mae_mm"]:.6f} | {p[f"profile_{stem}_max_error_mm"]:.6f} | '
                         f'{p[f"distance_{stem}_error_mm"]:.6f} |')
    lines += ["", "每个案例的 JSON 包含真实预测、GT、逐头 Top8、逐槽 FSQ/毫米值、bin 可达范围、"
              "模块准确率、GT 条件干预和张量形状。Top8 是单个分类头的候选，不是 8 个完整动作。",
              "误差随干预下降支持上游级联影响；GT 父级+code 后仍有误差，说明连续分支也存在误差。"
              "各项干预相互作用，不能把差值相加当成独立模块责任百分比。"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    with ExitStack() as stack:
        if args.device.startswith("cuda"):
            if os.environ.get("CUDA_VISIBLE_DEVICES") != "3" or not torch.cuda.is_available():
                raise RuntimeError("需要 CUDA_VISIBLE_DEVICES=3 且 CUDA 可用；否则选择 --device cpu")
            lock = stack.enter_context(Path("/tmp/cad_vla_minimal_gpu3.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        # mmap 只映射已有缓存文件；不把全部 1000 条特征复制到 CPU/GPU。
        # 明确的旧实验容量预算用于校验；真正参与推理的只有 args.rows。
        cache = load_cache(args.cache, train_limit=900, val_limit=100)
        if max(args.rows) >= len(cache[args.split]):
            raise IndexError("所选行号超过缓存中的 split 长度")
        selected = [(index, cache[args.split][index]) for index in args.rows]
        spec = cache["spec"]
        model, checkpoint = load_actor(args.checkpoint, spec, args.device)
        del cache
        frontend, frontend_receipt = (None, None)
        if args.frontend == "recompute":
            frontend, frontend_receipt = load_frontend(args.device)
        if args.output_dir is None:
            runs = ROOT.parent / "cad_vla_flow_runs"
            runs.mkdir(exist_ok=True)
            output_dir = Path(tempfile.mkdtemp(prefix="cad_infer_debug_", dir=runs))
        else:
            output_dir = args.output_dir
            output_dir.mkdir(parents=True, exist_ok=False)
        print(f"输出目录：{output_dir}", flush=True)
        cases = []
        with torch.inference_mode():
            for index, row in selected:
                features, observation_report = observe(args, row, index, frontend)
                if args.breakpoint:
                    breakpoint()
                # 断点 C：真实推理，从这里 F11 进入 MinimalCADModel.forward。
                # 没有 teacher/GT：Operation → Pointer → Profile/Loop/Curve → FSQ。
                with trace_shapes(model) as actor_trace:
                    free = model(features)
                    # 断点 D：两个独立 Flow 只修正各自选中 bin 内的连续残差。
                    final = model.sample_flow(free)

                # 断点 E：真实预测已完成；到这里才取 GT 做对比和反事实诊断。
                targets = {key: value.unsqueeze(0).to(args.device) for key, value in row["targets"].items()}
                case = {"split": args.split, "row": index, "sample_id": row["metadata"]["sample_id"],
                    "scale_mm": float(features["scale"][0]), "observation": observation_report,
                    "actor_trace": actor_trace,
                    "gt": {key: json_value(value[0]) for key, value in targets.items()},
                    "coarse_prediction": {key: json_value(value[0]) for key, value in free["pred"].items()},
                    "prediction": {key: json_value(value[0]) for key, value in final.items()},
                    "metrics": compare(free, final, targets, features["scale"], spec),
                    "details": case_details(model, free, final, targets, features["scale"], spec),
                    "counterfactuals": []}
                if not args.no_diagnostics:
                    case["counterfactuals"] = counterfactuals(model, features, targets, spec)
                # 断点 F：只有原始 final 可以送进 CAD，干预诊断不能代替模型答案。
                case["cad"] = {"status": "NOT_REQUESTED", "execution_success": None}
                if args.execute_cad:
                    from minimal_cad.cad_validation import execute_prediction
                    execution_row = {"metadata": row["metadata"],
                                     "features": {"pointer_mask": row["features"]["pointer_mask"]}}
                    case["cad"] = execute_prediction(execution_row, case["prediction"],
                        output_dir / f"{args.split}_{index:04d}_cad", {"spec": spec})
                atomic_json(output_dir / f"{args.split}_{index:04d}.json", case)
                cases.append(case)
                p = case["metrics"]["physical"]
                print(f'{args.split}[{index}] Profile MAE {p["profile_coarse_mae_mm"]:.4f} → '
                      f'{p["profile_final_mae_mm"]:.4f} mm；Distance '
                      f'{p["distance_coarse_mae_mm"]:.4f} → {p["distance_final_mae_mm"]:.4f} mm', flush=True)
        atomic_json(output_dir / "summary.json", {"status": "COMPLETE", "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": digest(args.checkpoint), "cache": str(args.cache),
            "cache_access": "CPU_mmap_only_selected_rows_materialized; full_cache_hash_not_recomputed",
            "checkpoint_recorded_cache_sha256": checkpoint["cache_sha256"],
            "device": args.device, "model_config": checkpoint["model_config"],
            "frontend": args.frontend, "frontend_receipt": frontend_receipt,
            "split": args.split, "rows": args.rows, "trained": False,
            "cad_requested": args.execute_cad, "diagnostics_requested": not args.no_diagnostics,
            "case_files": [f'{args.split}_{index:04d}.json' for index in args.rows]})
        (output_dir / "REPORT_ZH.md").write_text(report_markdown(cases), encoding="utf-8")
        print(f"对比表：{output_dir / 'REPORT_ZH.md'}", flush=True)
        return output_dir


if __name__ == "__main__":
    main()
