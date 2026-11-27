# 自主决策 v3 实验结果

运行目录：`/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_train32_20260916_v1`

本版本从旧最小模型独立复制建立，使用同一 bounded train32/val4 缓存。缓存逐项保留观察、标签和元数据，只移除 `base_operation_logits`、`base_pointer_logits`、`operation_mask`、`extent_mask`、`direction_mask`；本次输入源已经没有前两项，因此实际新增移除的是三类语义 mask。冻结的 R20-C/Sonata 几何观察前端仍然保留。

## 实现状态

模型为 `architecture_version=3`，策略标识为 `autonomous_v3_no_semantic_override`。已实现：

- Operation、Extent、Direction 在全部已知词表类别中自主分类；未知占位类别仍屏蔽。
- Loop 内外环增加可训练 `loop_role_head`，不再按槽位固定外环。
- Curve 类型在有效槽中自主选择 Line/Circle/Arc，不按曲线数量改写类型。
- 删除“两条 Line 自动改成 Line+Arc”的后处理。
- 输入含 R20-C Operation/Pointer 先验时直接拒绝，避免静默使用。
- Flow 继续在 FSQ 选定 bin 的有界 latent 区间内更新。
- 不支持的 CAD 操作由执行器拒绝原始预测，不替换为 Join/Cut 或 GT。

保留了必要的容量、padding、真实平面支持面、共享顶点闭合表示、固定 FSQ 编解码、Flow 边界、0.001 mm 编译量化和 CAD 几何合法性检查。

## 训练与推理证据

- 离散阶段：275 步，连续两次通过稳定门槛。
- Flow 阶段：200 步，连续两次通过稳定门槛。
- 离散阶段 160 个可训练张量全部发生更新，Flow 阶段 24 个张量全部发生更新。
- 冻结参数在两个阶段均无梯度且哈希未变化。
- 训练配置标记 `rl_enabled=false`；这是监督两阶段训练，不是 RL。
- 自由评估只调用 `model(features)` 和 `sample_flow(free)`；GT parent/code 只保留为单独诊断。
- 保存权重的自由推理结果被 CAD 阶段直接读取；未进行 GT 重排或候选搜索。

## 模块指标

| 指标 | Train32 | Val4 |
|---|---:|---:|
| Operation | 32/32 | 4/4 |
| Pointer | 32/32 | 4/4 |
| Extent | 32/32 | 4/4 |
| Direction | 32/32 | 4/4 |
| Topology | 32/32 | 4/4 |
| Profile 模块 | 32/32 | 2/4 |
| Distance 模块 | 32/32 | 4/4 |
| 完整离散动作 | 32/32 | 2/4 |
| 自主预测满足执行器必要条件 | 32/32 | 4/4 |

Val 中，raw head 与解码后的 Operation、Extent、Direction、Loop role、Curve type 均为 4/4；没有语义规则把 raw 结果改写成最终结果。

Flow 后自由几何误差为：

```text
Train Profile 平均误差：0.00762 mm，最大：0.07451 mm
Train Distance 平均误差：0.00270 mm，最大：0.02268 mm

Val Profile 平均误差：0.08034 mm，最大：0.44067 mm
Val Distance 平均误差：0.38312 mm，最大：0.57861 mm
```

## 真实 CAD 执行

| 阶段 | 编译 | 执行 | 有效实体 | 严格几何验收 |
|---|---:|---:|---:|---:|
| Train32 | 32/32 | 32/32 | 32/32 | 32/32 |
| Val4 | 4/4 | 4/4 | 4/4 | 0/4 |

Val4 并非内核执行崩溃，四条都生成了有效 STEP；严格验收仍因 Point F-score 和/或 Kernel 对称差异未达阈值而拒绝。执行器没有用规则补答案。

## 测试

```text
232 passed, 8 skipped
py_compile 全部通过
```

跳过的 8 项属于旧 v2 参考模型的字节哈希回归测试，与 v3 有意改变的模型契约不兼容；v3 有独立缓存、模型、训练门槛和执行器测试。

这次结果说明：去除语义决策规则后，模型可以真实学会当前面板中的动作、拓扑和 Loop role；验证瓶颈仍集中在 Profile FSQ 泛化和 Distance Flow 连续值泛化。该面板仍是同一零件、同一支持面，不能据此宣称跨零件或换面泛化。
