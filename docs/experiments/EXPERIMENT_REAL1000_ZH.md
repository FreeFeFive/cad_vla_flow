# 1000 组真实多零件实验（2026-09-17）

本次是用户明确要求的独立规模扩展，不改变已有 train32/val4 结果。运行目录：

`/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_real1000_20260917_v1`

## 数据与任务

- 训练 900 条、900 个零件；验证 100 条、79 个零件，零件身份跨集合不重叠。
- 从既有 canonical train/val 中按固定顺序选取符合容量的样本；训练每个零件取一个 transition。扫描 train 977 条、val 100 条元数据，没有加载 test，也没有默认加载全量几何数据。
- 这是 eligible prefix 样本，不能代表全库随机分布。原始 PASS 凭据与所选文件哈希已检查，排除原因保存在 selection/selection.json。
- R20-C 历史配置使用过前 32 条 canonical validation 选型；因此完整 val100 不是全新的盲测。最终报告额外统计未参与历史前端选型的验证零件子集。本次 Actor 不使用验证标签训练，也不按验证结果修改预算或选择 checkpoint。
- 任务为当前零件到该次操作完成后的目标形状。输入目标采用已有 sealed surrogate next 点云；不是原始多步设计的最终目标，也不是人工复制同一底座。训练与推理均只输入当前/目标点云和当前 BRep。
- 目标由原始 Profile/Distance 在新目标的归一化尺度下重新编码，GT 不进入几何前端。四条小样本还检查了观察适配器与原数据路径一致，以及 GT 经严格编译、FreeCAD 执行后与 sealed next 的实体差异不超过 1e-6。
- 实际所选 1000 条均为单 Profile、单 Loop；架构仍保留 2 Profile × 3 Loop × 16 Curve 容量。本实验不证明多 Profile / 多 Loop 的泛化。训练来源为 Fusion360 Gallery 357 条、Zero-to-CAD 543 条；验证为 45 / 55 条。

## 0.5 mm 的精确定义

Profile：目标有效几何槽位中，最终 Flow 输出相对 GT 的最大绝对标量误差 ≤0.5 mm；不是平均值，也不是整张曲面的 Hausdorff 距离。Distance：最终有符号拉伸距离的绝对误差 ≤0.5 mm。边界等于 0.5 计通过。

模块与完整动作的容差通过还要求相应离散结构正确。Profile 要求拓扑与目标支持面坐标系一致；Distance 要求 extent/direction 正确；完整动作还要求 operation 正确。FSQ code 不必与 GT 完全一致，只要最终物理参数通过；FSQ exact 指标仍独立保留。其他等价面的不同 UV 基底不直接拿坐标比较，不据此宣布通过。

验收报告分开记录：参数容差、可编译、实际执行、有效实体、原有严格 CAD 几何成功。只有执行且实体有效并满足完整动作参数容差，才计为 executable_within_parameter_tolerance。原有 strict success 不改名、不放宽。0.5 mm 不改变 FSQ bin 范围、Flow 的有界 residual、CAD 编译的 0.001 mm 量化，也不是限制模型输出距 bin 中心只能移动 0.5 mm。

## 模型与训练

继续使用 v3 自主决策架构：冻结 R20-C/Sonata 几何特征，不使用冻结 Operation/Pointer logits，不使用语义替换规则，无 RL。离散阶段训练动作、层级草图和 FSQ；第二阶段冻结离散模块训练两个独立 Flow。

从新 seed 20260917 起训，不续写历史 checkpoint。GPU3，小批次 8；CPU/mmap 保存特征，评估按小批次推理，再合并 CPU 预测计算总体指标，避免将不同有效槽位数量的批次准确率简单平均。

预设预算为离散 10000 次更新、Flow 4000 次更新，每 500 次完整评估。离散质量门槛保持训练 complete_discrete_exact≥0.999；连续两次通过可提前结束该阶段。规模实验采用显式 stage2-policy=budget：若离散阶段预算耗尽仍不通过，仍可在 GT 条件下训练 Flow，并明确保存 entry_discrete_gate_passed=false；不得把这样的训练完成称为离散稳定或整体成功。Flow 的新门槛使用 0.5 mm 完整参数匹配，最终仍以实际验证与 CAD 执行结果为准。

所有新目录拒绝覆盖；GPU 使用共享锁 /tmp/cad_vla_minimal_gpu3.lock；保留已有 GPU 进程。

## 检查与入口

`bash scripts/experiments/run_scale1000.sh tests`：237 passed，8 skipped（旧 v2 哈希身份对照，与 v3 的主动架构变化不兼容）。`bash -n scripts/experiments/run_scale1000.sh`、修改 Python 文件 py_compile 通过。首次直接 pytest 因缺少项目 PYTHONPATH 未能收集，使用项目入口环境后通过。

GT preflight：4/4 通过；train2/val2、每阶段两次更新的 GPU smoke 已完成，约 2.3 秒，峰值 allocated 144507904 bytes。该 smoke 的质量门槛未通过，属于代码路径诊断，不是训练效果证据。

CAD 评估扩展到最多 4 个独立 FreeCAD 进程，各写独立案例目录。已用旧版本 4 个已知案例进行并行复跑，compiled/executed/solid_valid/success/quality_rejections 均与历史结果一致；新 smoke 的 4 个未训练充分预测也完整记录了失败，未替换答案。

入口：`bash scripts/experiments/run_scale1000.sh cache` → `train` → `cad`。真实状态分别见 cache1000/cache_report.json、train_v1/status.json 和 cad_v1/summary.json；本文不代表这些后续阶段已经完成。
