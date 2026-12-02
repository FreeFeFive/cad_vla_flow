# 启动脚本索引

命令从项目根目录执行。本机现有 uv 环境可通过 `export UV_PROJECT_ENVIRONMENT=.venv-portable` 选择。Python 工具见[工具分类索引](../tools/README.md)。

历史脚本中的数据路径、解释器路径和设备设置对应原实验环境，运行前需要核对。

## 常用入口

- [run_inference.sh](../run_inference.sh) — 论文模型命令行推理
- [run_inference_web.sh](../run_inference_web.sh) — 网页推理服务
- [train.sh](train.sh) — 从特征缓存训练
- [closed_loop.sh](closed_loop.sh) — 多步闭环评测
- [smoke.sh](smoke.sh) — 推理样例预检与冒烟运行
- [env.sh](env.sh) — 加载项目路径与运行环境
- [verify_weights.py](verify_weights.py) — 校验本地权重大小及 SHA-256
- [run_autonomous.sh](training/run_autonomous.sh) — 原始小规模自主决策实验

## 历史数据准备

- [run_fusion360_native_multistep_finalize.sh](data/run_fusion360_native_multistep_finalize.sh)
- [run_fusion360_native_multistep_full_cache.sh](data/run_fusion360_native_multistep_full_cache.sh)
- [run_fusion360_native_multistep_full_preprocess.sh](data/run_fusion360_native_multistep_full_preprocess.sh)
- [run_fusion360_native_multistep_preprocess.sh](data/run_fusion360_native_multistep_preprocess.sh)
- [run_zero2cad_full_single_step_cache.sh](data/run_zero2cad_full_single_step_cache.sh)

## 历史规模对照实验

- [run_samepart128.sh](experiments/run_samepart128.sh)
- [run_scale1000.sh](experiments/run_scale1000.sh)
- [run_scale10000_language_fixed.sh](experiments/run_scale10000_language_fixed.sh)
- [run_scale128.sh](experiments/run_scale128.sh)
- [run_scale512.sh](experiments/run_scale512.sh)

## 历史逐步评测

- [run_teacher_forced_720.sh](evaluation/run_teacher_forced_720.sh)
- [run_teacher_forced_old_720.sh](evaluation/run_teacher_forced_old_720.sh)

## 回归测试

加载现有环境配置后运行测试。

```bash
source scripts/env.sh
UV_PROJECT_ENVIRONMENT=.venv-portable UV_NO_CACHE=1 OMP_NUM_THREADS=4 \
  uv run --no-sync python -m pytest -q -p no:cacheprovider
```
