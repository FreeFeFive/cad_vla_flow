# 服务器迁移

仓库支持 Linux x86_64，依赖锁定为 Python 3.11、PyTorch 2.4 / CUDA 11.8。其他服务器需要能运行 CUDA 11.8 的 NVIDIA 驱动，以及可无界面执行 Python 脚本的 FreeCAD 命令。FreeCAD 子进程使用自己的 Python，需能导入 FreeCAD、Part 和 NumPy。若系统提供不同命令，用 `CAD_VLA_FREECAD` 指定，或在命令行传入 `--freecad-cmd`。

```bash
git clone https://github.com/FreeFeFive/cad_vla_flow.git
cd cad_vla_flow
uv sync --locked --extra gpu --extra web --extra cloud
```

也可从源服务器传输 `data/cad-vla-flow.bundle`，然后在目标服务器执行 `git clone cad-vla-flow.bundle cad_vla_flow`，直接取得当前 Git 历史。若使用源服务器已建好的独立 uv 环境，在运行下列命令前执行 `export UV_PROJECT_ENVIRONMENT=.venv-portable`。

`gpu` 安装 Sonata 使用的 CUDA 扩展，`web` 安装网页服务，`cloud` 安装读取 PLY/PCD 所需的 Open3D。只训练已有特征缓存时用 `uv sync --locked`。复现实验需要 DeepCAD 时再执行 `git submodule update --init third_party/DeepCAD`。

主模型源码在 `minimal_cad/`，原本分散的 R23 兼容代码、CAD 几何库和 Sonata 源码在 `vendor/`。原训练和评估脚本仍在仓库中。依赖原始数据或历史实验目录的脚本需要在目标机器提供相应数据及路径。主模型推理、网页及下列训练入口使用仓库内的源码。

## 权重与样例

从源服务器将仓库中的 `weights/` 原样复制到新克隆的仓库。可以通过共享盘或 rsync 传输。Git 保存 `weights.manifest.json` 中每个文件的版本、尺寸和 SHA-256。权重目录存有原始 Sonata 文件、R20-C、论文 Actor、已归档的 Actor 训练阶段和 R20 对照权重。R20-C 校验所需的原始配置、词表和来源凭据也随权重复制。Sonata 权重遵循上游 CC BY-NC 4.0，源码许可见 `vendor/sonata/LICENSE` 和其 README。

`data/example/` 是推理样例，`data/smoke/` 是小规模训练特征缓存，可按需随权重复制。它们由服务器存储管理。完整训练或闭环复现实验还需要各自的数据、缓存和轨迹文件。

```bash
uv run --no-sync python scripts/verify_weights.py
bash scripts/smoke.sh --prepare-only
bash scripts/smoke.sh --device cuda:0
bash run_inference_web.sh
```

使用自己的数据时运行 `bash run_inference.sh --help`。输出默认保存到仓库的 `runs/`。可以设置 `CAD_VLA_WEIGHTS`、`CAD_VLA_RUNS` 和 `CAD_VLA_EXAMPLE` 指定其他位置。

## 训练和闭环

```bash
bash scripts/train.sh --cache data/smoke/cache.pt --run-dir runs/train-smoke \
  --device cpu --train-limit 32 --val-limit 4 --batch-size 2 \
  --stage1-steps 1 --stage2-steps 1 --force-stage2 --eval-every 1
bash scripts/closed_loop.sh --help
```

正式训练通过 `--cache` 指定现有特征缓存，`--run-dir` 指定新的输出目录。闭环脚本需要匹配的 checkpoint、观测缓存、预处理目录和轨迹清单。早期实验文档中的服务器路径用于记录历史运行。
