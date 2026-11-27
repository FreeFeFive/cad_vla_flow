# 论文主模型：完整输入到 STEP 推理

入口：[run_inference.sh](/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916/run_inference.sh)，对应 [infer_paper.py](/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916/infer_paper.py)。

输入是**当前 STEP、当前点云、目标点云、英文文本**；输出是**下一步预测动作和执行后的 STEP**。不需要目标 STEP、GT 动作、训练缓存或训练标签。默认加载论文主实验的 2026-10-13 DAgger i01 权重，SHA256 以 `13d2cf73` 开头，不加载后续三轮 DAgger 或早期 train1000 权重。

## 使用自己的输入

从任意目录运行，替换下面三个输入路径和指令即可。启动脚本使用服务器已有 `lfm` 环境，无需先激活环境。

```bash
bash /home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916/run_inference.sh \
  --current-step /path/to/current.step \
  --current-points /path/to/current.npz \
  --target-points /path/to/target.npz \
  --text "create one circular profile on the selected support face and extrude it"
```

默认使用当前可见的 `cuda:0`，冻结 Sonata 前端需要 GPU。可在命令前加 `CUDA_VISIBLE_DEVICES=0` 选择服务器物理 GPU0，或在已设置的可见卡内使用 `--device cuda:1`。不固定占用某张物理卡。

默认创建全新的 `/home/amax/LFM/cad_vla_flow_runs/cad_full_inference_*` 目录。可以用 `--output-dir /path/to/new_output` 指定新目录；已有目录会被拒绝，输入与历史结果不覆盖。

## 输入格式与真实能力范围

- 当前 STEP 必须包含一个有效非空实体，当前点云与目标点云都使用**毫米单位和同一世界坐标系**。脚本不自动配准或调整单位。
- 点云支持 `.npz`、`.npy`、`.ply`、`.pcd`、`.xyz`、`.txt`、`.csv`。NPZ 使用 `points`（也接受 `xyz`）及可选 `normals`；NPY/文本使用 N×3 坐标或 N×6 的 XYZ＋法向。CSV 用逗号分隔；文本文件不带表头。PLY/PCD 通过服务器已有 Open3D 读取。
- 提供法向时将其单位化。没有法向时，从完整点云的局部邻域估计所选点法向，并按点云中心向外定向；这是估计，扫描缺失、薄壁或开放表面时建议提供可靠法向。估计方法记录在 `summary.json`。
- 每路按照训练契约实际输入 512 点，以完整目标点云的包围盒中心和对角线进行统一归一化。候选面、面与边网格都从**输入的当前 STEP**重新提取；点云编码使用**用户提供的两份点云**。
- 文本端是训练时的 **31 词英文词表、24 token**，不是通用语言模型。示例指令可以直接使用；其他文本会按原词表编码，未知词与截断记录在结果中。完全没有可识别英文词的输入会报错。不能据此宣称支持任意中文、任意自然语言或精确文本尺寸控制。
- 当前执行器支持单侧 Join/Cut、Line/Circle/Arc，一次一张共面草图及一次拉伸。模型容量为最多 2 Profile × 3 Loop × 16 Curve、203 个候选实体（含 3 个基准面）、1000 条有向边。超容量或预测非法时报告失败，不自动修改动作或几何。

这里“完整推理”指上述四项输入经过几何提取、冻结前端、Actor、FSQ/Flow、编译和 CAD 执行的全部环节。**一次调用执行一个动作，不表示任意零件均能成功，也不自动循环到目标或判断停止。** 要继续编辑，应将本次结果作为新的当前 STEP，并准备其对应点云后再次调用。

## 输出

| 文件 | 内容 |
|---|---|
| `prediction.json` | 模型原始离散动作、层级草图、FSQ 码、Flow 连续参数 |
| `action.json` | 解码后的实际草图、编译动作和 Action IR；编译成功后产生 |
| `result.step` | 执行成功且实体有效时导出的新实体 |
| `execution.json` | 实际执行状态、实体有效性、内核输出位置及错误 |
| `observation.json` | 归一化尺度、候选支持面和当前 STEP 的实体引用 |
| `summary.json` | 输入/权重 SHA256、文本编码、设备、执行结果与状态 |
| `current_geometry/`、`cad/` | 本次重新提取的几何、内核日志和实际执行产物 |

成功时退出码为 0，`summary.json` 状态为 `COMPLETE`。执行器返回执行或有效性失败时退出码为 2，状态为 `CAD_FAILED`；输入、特征提取、解码编译等异常返回非零，已经创建结果目录时状态记为 `FAILED`。错误结果仍保留模型预测和日志，不用 GT 修复或挑选其他候选。

没有目标 STEP，所以不报告与 GT STEP 比较的严格成功率；有效实体与重建正确是不同指标。

## 先做小规模输入检查

在上述命令后添加 `--prepare-only`，会验证输入、提取 STEP 面与边、构造观察并记录文本编码，暂不加载 GPU 前端、不执行动作。状态为 `PREPARED`，退出 0。检查输出与正式推理分别使用新目录。

## 一个现有真实样本

以下三个文件都在服务器上，目标输入只使用点云。

```bash
CUDA_VISIBLE_DEVICES=0 bash /home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916/run_inference.sh \
  --current-step /data1/LFM_data/fusion_dataset/fusion_dataset/r1.0.1/reconstruction/96269_56363b24_0000_0001.step \
  --current-points /data1/LFM_data/cad_vla_data_v1/fusion360_point_delta_v1/surface_points/96269_56363b24_0000_0001.npz \
  --target-points /data1/LFM_data/cad_vla_data_v1/fusion360_point_delta_v1/surface_points/96269_56363b24_0000.npz \
  --text "create one circular profile on the selected support face and extrude it"
```

同一代码默认权重、前端权重和必要共享源码见[最终版本索引](/home/amax/LFM/FINAL_VERSION_ZH.md)。这次新输入会重新采样、重新编码，不能把其输出直接当作论文原缓存观察协议的逐值复现。

## 2026-11-24 验证记录

上述真实样本已经通过最终 `run_inference.sh` 入口在 GPU0 完成全部流程，退出 0；输出状态 `COMPLETE`、执行成功且实体有效。没有传入目标 STEP。动作和 STEP 保存在：

- [action.json](/home/amax/LFM/cad_vla_flow_runs/cad_full_inference_im4v2ii9/action.json)
- [result.step](/home/amax/LFM/cad_vla_flow_runs/cad_full_inference_im4v2ii9/result.step)
- [summary.json](/home/amax/LFM/cad_vla_flow_runs/cad_full_inference_im4v2ii9/summary.json)

另一轮同输入的输出还经过独立 FreeCAD STEP 重读：实体有效、1 个实体、体积为正。这是输入到输出流程的烟雾验证，不是任意新零件的成功率评估。

相关回归命令（工作目录为本项目）：

```bash
env PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/amax/anaconda3/envs/lfm/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_standalone_inference.py tests/test_model.py tests/test_multiview.py \
  tests/test_dagger.py tests/test_discrete_rl.py tests/test_sketch_executor.py \
  tests/test_cad_validation.py tests/test_probe_inputs.py \
  tests/test_sketch_kernel_metrics.py tests/test_inference_debug.py
```

结果为 **191 passed in 15.02s**，退出 0。随后补充输出目录保护测试并按项目约定格式化，对最终入口的新增测试和文本契约测试再运行：

```bash
env PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/amax/anaconda3/envs/lfm/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_standalone_inference.py tests/test_language_fixed_scale.py
```

结果为 **14 passed in 2.53s**，退出 0。新增四个 Python 文件通过项目约定的 `black --check` 与 `isort --profile black --check-only`，启动脚本通过 `bash -n`；PLY/PCD 的实际文件读取检查通过。项目未配置独立类型检查入口；未运行全量数据推理或全项目测试。
