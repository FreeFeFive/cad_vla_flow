# 独立自主决策版本 v3

项目目录、常用入口和实验结果位置见[目录与文档导航](docs/README.md)。启动脚本按用途放在 `scripts/`，Python 工具可通过[分类索引](tools/README.md)查找。

| 内容 | 位置 |
| --- | --- |
| 模型与数据处理源码 | `minimal_cad/` |
| 网页推理界面 | `inference_web/` |
| 使用说明、训练说明、历史实验报告 | `docs/` |
| 数据准备、训练与评测启动脚本 | `scripts/` |
| 数据状态与预检记录 | `reports/` |
| 本地数据、权重、实验产物 | `data/`、`weights/`、`runs/` |

2026-11-24 新增[网页上传与三维推理界面](docs/guides/WEB_INFERENCE_ZH.md)：运行 `bash run_inference_web.sh`，通过浏览器上传输入、填写指令、查看三维对照和下载 STEP。默认地址 http://127.0.0.1:8780。

2026-11-24 新增[论文主模型完整推理入口](docs/guides/INFERENCE_PAPER_ZH.md)：输入当前 STEP、当前点云、目标点云和文本，重新计算冻结前端特征，输出下一步动作及执行后的 STEP。入口为 `run_inference.sh`，默认使用 2026-10-13 论文主实验权重，无需目标 STEP 或训练缓存。

2026-09-19 新增 [128 条真实数据对照说明](docs/experiments/EXPERIMENT_REAL128_ZH.md)：train112/val16，与原大实验按相同案例比较，入口为 `scripts/experiments/run_scale128.sh`。最新结果以各运行目录的实际状态与报告为准。

同日新增用户指定的 [BS16 / LR0.0006 重训对照](docs/experiments/EXPERIMENT_REAL128_BS16_ZH.md)，使用同一批128条数据，入口为 `scripts/experiments/run_scale128.sh bs16-*`。

本版本从 `CAD-VLA-FLOW-SKETCH-20260914` 单独建立。旧源码、缓存、权重和执行结果保持原样。大框架仍为冻结 R20-C/Sonata 几何观察 → 可训练 action/profile/loop/curve 层级解码 → Profile/Distance FSQ64 → 两个独立有界 Flow → 真实 CAD 编译执行。没有 RL。

2026-09-17 新增用户明确授权的 train900/val100 实验入口 `scripts/experiments/run_scale1000.sh`，使用小批次与 Profile/Distance 各 0.5 mm 参数误差验收；说明见 [EXPERIMENT_REAL1000_ZH.md](docs/experiments/EXPERIMENT_REAL1000_ZH.md)。下文 train32/val4 描述的是保留的原始实验与旧入口，不是新实验的规模上限。

这里的“自主”指网络的语义选择不再由规则替换；不表示移除了 CAD 数据结构、数值域或物理合法性约束，也不表示前端参与端到端训练。

跨服务器安装、权重校验、推理和训练入口见 [服务器迁移](docs/guides/PORTABLE_ZH.md)。

## 从模型决策中移除的规则

- Operation/Pointer 不使用冻结先验 logits，输入若带这两项先验会被拒绝。
- Operation/Extent/Direction 不使用执行能力 mask 替网络选择结果；网络在全部已知词表类别中分类。未知占位类不属于有效动作。
- 内外环使用可训练 `loop_role_head`；不固定第一个环为外环，不自动选一个外环。
- 有效 Curve 槽自主分类 Line/Circle/Arc，不根据曲线数强制类型。
- 不再把两条 Line 的预测改成 Line+Arc，也不做候选替换、按 GT 排名或几何补救。

执行器目前仍只支持 Join/Cut、OneSide、正负单侧方向。若网络选择 NewBody/Intersect/Symmetric/TwoSides/BOTH，本轮保存该原始预测并报告能力范围外的失败，绝不改写为受支持动作。开放分类类别并不代表已经实现这些类别的 CAD 执行能力。

## 保留的必要约束和表示

- 排除 UNKNOWN/PAD；忽略无效观察/实体/子槽；支持面来自当前 BRep 的真实平面或基准面。
- 一步输出一张共面草图及一次拉伸，容量为 2 Profile × 3 Loop × 16 Curve。有效分支至少有一个子项，0 只表示不活跃槽。
- Line/Arc 使用共享顶点参数化，末端回接起点；这属于闭合草图的表示约束。Arc 的圆心/半径由三个预测点解析求得。没有增加独立端点闭合学习器。
- 固定解析 FSQ64 编解码和所选 bin 内的有界 Flow；保留毫米单位与编译时 0.001 mm 量化。
- 拉伸从草图平面开始、锥度为 0；Profile 共用预测支持面、操作和距离。单实体面板不额外训练 body-selection head。
- CAD 编译器检查每 Profile 恰好一个外环、孔包含关系、自交、曲线组合、单实体有效性等。检查只能接受/拒绝，不能补答案。

## 数据和训练边界

原始小规模入口 `scripts/training/run_autonomous.sh` 从已有无两项先验的 train32/val4 缓存构建新缓存，逐 tensor 检查保留观察与全部标签一致，再移除三项语义 mask。v3 增加角色头，拒绝旧架构权重直接续训；从同 seed 20260914 开始监督训练。

训练先离散、后 Flow；训练阶段允许显式 GT 父级/GT code 作监督条件，自由评估及导出只走模型预测。离散训练门槛未稳定时不进入正式 Flow；2+2 dry 的 `--force-stage2` 仅检查代码路径，不算学习质量通过。

这 36 条仍是同一六角底座、同一支持面的人工参数面板。操作标签只有 Join/Cut，extent 标签只有 OneSide，Loop 标签沿用外环在前的序列。增加学习头不会凭空产生新类别或消除数据偏置。因此本次只能检验在取消强制决策后能否真实学习并执行，不能证明未知零件、换面、任意排序或完整动作词表的泛化。

输出目录：`/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_train32_20260916_v1`。所有阶段拒绝覆盖已存在的输出目录；只使用 GPU3，训练遵守 `/tmp/cad_vla_minimal_gpu3.lock`。没有默认加载全量数据。

```bash
bash scripts/training/run_autonomous.sh tests
bash scripts/training/run_autonomous.sh prepare
bash scripts/training/run_autonomous.sh dry
bash scripts/training/run_autonomous.sh train
bash scripts/training/run_autonomous.sh cad
```

CAD 阶段分别报告编译、执行、有效实体、严格目标几何验收，失败样本保留原预测和原因。阶段结果以各次 run 的实际 JSON 为准；新增源码和文档本身不是训练完成或准确率改善的证据。
