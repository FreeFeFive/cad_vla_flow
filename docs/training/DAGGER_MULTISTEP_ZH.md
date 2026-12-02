# 多步 DAgger 训练

本链路使用当前 Actor 的真实 FreeCAD 闭环状态继续做监督学习，不是强化学习。

## 数据闭环

1. 当前 Actor 从每条轨迹的 GT 初始状态开始自主预测。
2. FreeCAD 执行动作，下一步只读取上一预测生成的 STEP、点云和 BRep。
3. 将原设计动作的支持平面重映射到预测 BRep；找不到等价平面的状态拒收。Profile UV 参数绑定到被选实体的局部 frame，因此监督 Pointer 只接受用于重编码 Profile 的精确实体，不能把局部原点不同的共面实体当作同一标签。
4. 默认在预测状态上真实执行重映射后的 GT 动作；只有严格几何验收成功才接收标签。
5. 聚合 `原始500条 + 接收的预测状态`，继续使用现有 CE、FSQ 和 Flow 监督损失更新 Actor。
6. 新缓存的 val 是同一批聚合状态，只用于确认拟合，不代表泛化能力。

当纯 Actor 因不可执行动作无法到达第三步时，可在数据收集阶段使用
`--teacher-recovery --min-steps 3`。该模式只在 Actor 执行失败后，使用当前状态上
经过严格几何验收的重映射 GT 动作恢复一次，以继续访问后续状态。恢复结果单独记账，
不得计入自主闭环成功率；最终验收仍必须关闭 `--teacher-recovery`。

FreeCAD 不参与反向传播。参数更新仍由 `loss.backward()` 和 `optimizer.step()` 完成。

## 第一轮入口

```bash
CUDA_VISIBLE_DEVICES=0 python tools/build_dagger_cache.py \
  --source-cache <base-cache.pt> \
  --prepared-dir <prepared-dir> \
  --rollout-dir <completed-rollout-dir> \
  --output-dir <new-dagger-cache-dir> \
  --iteration 1 --oracle-policy strict
```

随后使用 `tools/train.py --initialize-from <current-final.pt>` 在聚合缓存上监督微调，最后必须重新运行 `tools/run_multistep_closed_loop.py`。训练集模块指标与真实闭环轨迹完成率分开报告。

`strict` 是默认且最可靠的教师标签策略。`executable` 和 `remap-only` 仅用于诊断；后两者不能证明原动作仍是预测状态上的正确恢复动作。
