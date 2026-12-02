# 目录与文档导航

下列命令以项目根目录为工作目录。本服务器使用现有的 uv 环境，可先执行 `export UV_PROJECT_ENVIRONMENT=.venv-portable`。

## 项目目录

| 目录或文件 | 用途 |
| --- | --- |
| `minimal_cad/` | 模型、数据、推理、CAD 执行及运行环境 |
| `inference_web/` | 网页服务及静态页面资源 |
| `external_baselines/` | 外部基线模型与统一评测适配 |
| `tools/` | 数据准备、训练、评测和报告工具，见[分类索引](../tools/README.md) |
| `scripts/` | Shell 启动入口及环境、权重检查工具，见[脚本索引](../scripts/README.md) |
| `tests/` | 自动化回归测试 |
| `vendor/` | 项目携带的 R23、CAD 几何库和 Sonata 依赖源码 |
| `third_party/` | 第三方项目，包含 DeepCAD 子模块 |
| `docs/guides/` | 安装迁移、命令行推理、网页使用说明 |
| `docs/training/` | DAgger、多视角、离散 RL 与基线训练说明 |
| `docs/experiments/` | 历史实验报告 |
| `docs/validation/` | 评测口径说明 |
| `reports/data/` | 数据准备状态快照 |
| `reports/validation/` | 输入预检记录 |
| `data/` | 本地样例、冒烟测试缓存和迁移用 Git bundle |
| `weights/` | 本地模型权重及来源凭据 |
| `runs/` | 按实验名称存放的配置、日志、缓存、权重和评测输出 |
| `.venv/`、`.venv-portable/` | 本地 Python 环境 |
| `pyproject.toml`、`uv.lock` | 项目依赖声明与锁定版本 |
| `weights.manifest.json` | 权重文件大小与 SHA-256 校验清单 |

## 常用入口

| 任务 | 入口 |
| --- | --- |
| 命令行推理 | `bash run_inference.sh --help` |
| 网页推理 | `bash run_inference_web.sh --help` |
| 从特征缓存训练 | `bash scripts/train.sh --help` |
| 多步闭环评测 | `bash scripts/closed_loop.sh --help` |
| Sonata 三阶段训练 | `uv run --no-sync python tools/run_sonata_full_training.py --help` |
| 点云编码与采样缓存 | `uv run --no-sync python tools/build_sonata_sampling_cache.py --help` |
| 样例输入预检 | `bash scripts/smoke.sh --prepare-only` |
| 权重校验 | `uv run --no-sync python scripts/verify_weights.py` |

根目录的 `infer.py`、`infer_paper.py`、`serve_inference.py` 是现有 Python 入口。`tools/` 的脚本名称也被代码、测试和实验记录引用，通过分类索引查找具体功能。

## 使用与训练说明

- [服务器迁移与环境安装](guides/PORTABLE_ZH.md)
- [论文主模型命令行推理](guides/INFERENCE_PAPER_ZH.md)
- [网页推理](guides/WEB_INFERENCE_ZH.md)
- [多步 DAgger](training/DAGGER_MULTISTEP_ZH.md)
- [多视角 DAgger](training/FIVEVIEW_DAGGER3_ZH.md)
- [离散 RL 后训练](training/DISCRETE_RL_POSTTRAIN_ZH.md)
- [外部基线](training/EXTERNAL_BASELINES_ZH.md)
- [评测口径](validation/VALIDATION_POLICY.md)

## 历史实验与数据记录

历史报告记录当时的配置、路径与结果，运行参数以相应实验目录中的配置为准。`scripts/data/`、`scripts/experiments/` 和 `scripts/evaluation/` 中的历史脚本依赖各自的原服务器环境和数据路径。

- [自主决策 v3 实验](experiments/AUTONOMOUS_V3_RESULTS_ZH.md)
- [128 条真实数据实验](experiments/EXPERIMENT_REAL128_ZH.md)
- [128 条数据 BS16 对照](experiments/EXPERIMENT_REAL128_BS16_ZH.md)
- [1,000 条真实数据实验](experiments/EXPERIMENT_REAL1000_ZH.md)
- [2026-10-16 多视角 DAgger 验证记录](experiments/FIVEVIEW_DAGGER3_VALIDATION_20261016.md)
- [2026-10-08 训练数据状态快照](../reports/data/TRAINING_DATA_STATUS.json)
- [2026-10-16 多视角输入预检](../reports/validation/FIVEVIEW_INPUT_PREFLIGHT_20261016.json)

## 本机 Sonata 实验

这些目录由本机保存，随项目迁移时需要同时提供对应实验文件。

- [2026-11-28 采样对照实验](../runs/sonata-sampling-20261128/)
- [2026-11-29 四组三阶段完整训练](../runs/sonata-full-20261129/)
- [2026-11-30 模型验收与对照报告](../runs/sonata-full-20261129/acceptance-20261130/report.md)

## 目录调整后的路径

原根目录的使用说明归入 `docs/guides/`，训练方案归入 `docs/training/`，实验报告归入 `docs/experiments/`，评测口径归入 `docs/validation/`。两份 JSON 状态记录归入 `reports/`。

原 `run_autonomous.sh` 的入口为 `scripts/training/run_autonomous.sh`。原 `run_fusion360_*.sh` 和 `run_zero2cad_*.sh` 归入 `scripts/data/`，`run_scale*.sh` 和 `run_samepart128.sh` 归入 `scripts/experiments/`，`run_teacher_forced*.sh` 归入 `scripts/evaluation/`。各文件保留原文件名。

本次移动与测试结果见[2026-12-01 目录整理验证](../reports/validation/DIRECTORY_REORGANIZATION_20261201.md)。
