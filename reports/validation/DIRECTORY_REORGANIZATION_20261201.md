# 2026-12-01 目录整理验证

## 文件归档

根目录的 28 个文件已迁入用途对应的目录，其中包含 13 份文档、2 份 JSON 状态记录和 13 个 Shell 脚本。入口位置见[项目导航](../../docs/README.md)，89 个 Python 工具见[分类索引](../../tools/README.md)。

已核对迁移文件的存在性、执行权限和两份 JSON 的原始 SHA-256。任务开始时已有的 13 个修改或未跟踪文件经 SHA-256 核对，内容一致。

## 目录与入口检查

- 19 个 Shell 脚本逐一执行 `bash -n`，均退出 0。
- 146 处相对文档链接均能找到目标。
- `git diff --check` 退出 0，新建索引文档也通过行尾空格检查。
- 推理、网页、训练和闭环入口的帮助命令均退出 0。
- 从项目外调用迁移后的训练入口，环境定位正确。用临时替代命令核对其 `tests`、`prepare`、`dry`、`train`、`cad` 五个分支的参数转发，均通过。

帮助命令使用现有 uv 环境执行。

```bash
source scripts/env.sh
export UV_PROJECT_ENVIRONMENT=.venv-portable UV_NO_CACHE=1 OMP_NUM_THREADS=4
bash run_inference.sh --help
bash scripts/train.sh --help
bash scripts/closed_loop.sh --help
bash run_inference_web.sh --help
```

## 自动化回归

首次直接运行局部测试时缺少 `cad_vla_flow` 导入路径，加载 `scripts/env.sh` 后可正常收集测试。网页测试在受限环境的 TestClient 异步通信初始化处超时，随后在普通本机环境复测通过。

其余测试执行如下命令，退出码为 1。结果为 1,037 项通过、8 项跳过、3 项失败，耗时 46.69 秒。

```bash
source scripts/env.sh
UV_PROJECT_ENVIRONMENT=.venv-portable UV_NO_CACHE=1 OMP_NUM_THREADS=4 timeout 180s uv run --no-sync python -m pytest -q -p no:cacheprovider --ignore=tests/test_inference_web.py
```

三项失败均来自 `tests/test_sketch_data.py::test_gpu_preflight_rechecks_saved_inputs_and_labels` 的参数化案例 `observation_gt`、`label`、`split_size`。历史预检记录保存的源码 SHA-256 与以下外部文件当前内容不一致，触发了前置校验错误。

```text
/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src/cad_vla_flow/dataset.py
```

网页测试在普通本机环境执行以下命令，退出码为 0。结果为 10 项通过、2 条依赖弃用警告，耗时 0.54 秒。

```bash
source scripts/env.sh
UV_PROJECT_ENVIRONMENT=.venv-portable UV_NO_CACHE=1 OMP_NUM_THREADS=4 timeout 60s uv run --no-sync python -m pytest -q -p no:cacheprovider tests/test_inference_web.py
```

合计 1,047 项通过、8 项跳过、3 项历史预检失败。历史数据准备和规模实验脚本进行了语法检查，完整数据制备、训练与 CAD 评测仍需各脚本对应的原服务器依赖和输入数据。
