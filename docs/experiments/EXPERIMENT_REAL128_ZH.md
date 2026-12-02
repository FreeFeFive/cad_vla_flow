# 128 条真实数据对照（2026-09-19）

运行目录：`/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_real128_20260919_v1`。

本实验用训练112条、验证16条，共128条。样本从原 train900/val100 缓存选择，复用原始观察和标签，不重新生成目标。训练样本按固定 seed 20260919 随机抽取；验证样本从未参与历史 R20-C 选型的零件中随机抽取16个不同零件。选择只使用样本身份和固定随机数，不读取模型预测或误差。训练与验证零件不重叠。

训练来源为 Fusion360 Gallery 45 / Zero-to-CAD 67；验证来源为 2 / 14。因此结果只描述这个固定小样本，不等价于原 val100 的总体分布，也不是显著性结论。所选数据仍是单 Profile / 单 Loop。

保留当前自主 v3 架构、冻结 R20-C/Sonata、FSQ64 和两个独立 bounded Flow，无 RL。从 seed 20260917 重新初始化，不加载原1000实验的模型权重。采用与原大实验相同的 batch8、学习率0.0003、离散最大10000次更新、Flow最大4000次更新、每500步评估，以及原训练质量门槛和提前停止规则。Flow继续使用显式 budget 策略；预算完成不代表质量门槛通过。小数据重复次数会更多，FSQ类别权重也按其训练标签重新计算，不能称为只改变数据数量的严格单因素消融。

每例 Profile 最大有效标量误差与 Distance 绝对误差均以0.5 mm验收。结构、支持坐标系、操作、方向的要求沿用原定义；实际 CAD 执行与旧严格几何指标分别统计。

对比旧模型时，按 sample_id 对齐完全相同的112条训练案例和16条验证案例，读取其原来的保存预测与真实CAD执行记录。不将新val16直接与旧val100的百分比横向比较。Profile MAE按GT有效标量数量加权，避免不同复杂度案例的均值被简单平均。

入口：

```bash
bash scripts/experiments/run_scale128.sh prepare
bash scripts/experiments/run_scale128.sh dry
bash scripts/experiments/run_scale128.sh train
bash scripts/experiments/run_scale128.sh cad
bash scripts/experiments/run_scale128.sh report
```

各阶段拒绝覆盖已有输出。GPU阶段使用物理GPU3与共享锁。当前状态以 `train_v1/status.json`、`cad_v1/summary.json` 为准；最终比较位于 `comparison_v1/RESULTS_ZH.md`。训练进行中的指标不是最终结论。

数据检查已通过：原缓存SHA256与原训练记录一致；新缓存3840个观察/标签张量逐项一致。train2/val2、每阶段2步的GPU smoke完成，约3.77秒，峰值allocated显存144507904 bytes。该smoke质量门槛未通过，属于代码路径检查。新增推理诊断与对照测试后的完整测试结果为248 passed、8 skipped；跳过项属于旧v2参考模型契约。

旧32条实验与1000条实验的核对证据位于本运行的 `architecture_audit_v1/evidence.json`。旧32/4是同一当前零件、同一支持面上的参数面板；不可将它等同于跨零件验证。

## 完成结果与新发现

正式训练已完成：离散5000步、Flow4000步，约709秒；峰值allocated显存399180800 bytes。训练112条完整离散动作与0.5 mm参数验收均112/112；实际CAD执行有效75/112、原严格几何成功64/112。验证16条Operation10/16、Pointer4/16、Topology7/16、Profile离散整体0/16、Distance FSQ6/16；执行有效14/16、严格几何成功0/16、完整0.5 mm参数验收0/16。Flow只有最后一次评估过训练门槛，未满足连续两次稳定通过，整体stage_gates_passed=false。

新旧模型在相同16条验证案例上的完整对照见运行目录 `comparison_v1/RESULTS_ZH.md`，逐例结果见 `comparison_v1/cases.csv`。缩小训练集改善训练拟合，并未恢复旧32条面板的验证表现。

额外的4条GT执行诊断（1条成功对照、3条失败案例）见 `execution_audit4_v2`。3条失败案例输入GT仍失败：1条支持面float32精度造成接触间隙；1条旧Join目标允许分离体；1条旧Cut目标与当前几何相同。后两条历史执行器直接fuse/cut，现执行器要求存在相交实体，证明数据/执行语义不一致。该诊断是定向抽例，不代表总体发生率。优先修复数据与执行链路，再做架构消融。完整解释在 `architecture_audit_v1/ANALYSIS_ZH.md`。

检查记录：`bash -n scripts/experiments/run_scale128.sh`通过；`bash scripts/experiments/run_scale1000.sh tests`为248 passed、8 skipped；`bash scripts/experiments/run_scale128.sh dry/train/cad/report`均完成。后加的两个执行诊断脚本通过py_compile和真实FreeCAD运行。诊断初版因FreeCAD不接受自定义CLI选项而中断，证据保留在execution_audit4_v1；改为环境变量传参后在v2完成。原目标审计也修复了不必要的模型模块导入后通过。没有修改模型核心、数据集、既有权重或既有预测。
