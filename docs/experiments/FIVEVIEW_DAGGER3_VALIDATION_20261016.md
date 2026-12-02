# 五采样、三轮 DAgger 验证与全量启动记录

2026-10-16：三轮双卡小批量流程完成，全量后台流程已启动。此处的流程完成不等于所有 CAD 案例严格成功。

## 小批量证据

运行目录：`/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fiveview_dagger3_dualgpu_smoke_20261016_v4`

源码快照：`/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fiveview_dagger3_dualgpu_20261016_source_v3`

- `status.json`：COMPLETE，15 个阶段完成，耗时 446.2 秒。
- 前两条完整轨迹共五个 transition，每个五种真实点云采样，共 25 个观测。离散和 Flow 各实际覆盖全部 25 个观测，receipt 中 coverage_complete 均为 true。
- 三轮均完成 10 个轨迹/view 实例、25 次模型推理，观测/推理技术失败均为 0；目标采样跨步骤、轮次一致，五种当前采样不同。
- 三轮严格专家审计各接纳 5 条状态；按小批量预算每轮仅编码其中 2 条，实际训练规模为 27、29、31，验证各 4 条。未截断本轮样本。
- 预适应实际更新：离散 40、Flow 120。三轮实际更新分别为 32/32、20/32、20/32；提前停止由稳定质量门槛决定。
- 两阶段冻结参数审计全部通过，预期可训练参数有实际更新。
- 独立采样、关闭专家恢复的自主复测：基线严格成功 0/5 步，最终 2/5 步；最终完整严格成功轨迹为 0/2。采集阶段允许专家恢复，不能用其统计代替纯自主完整轨迹成功率。

## 本次修复

部分原生 GT 实体之间出现 FreeCAD cut/common 同时返回假零交集，原有体积守恒检查没有发现。现增加独立 fuse 一致性检查；冲突时必须通过正反向 union、有效性、体积范围、包围盒、内部重叠见证和双向边界顶点归属，才允许用 union 的体积恒等式测量。保留所有原始测量和修复来源。

真实回归案例的 kernel 相对本步变化误差从错误测量 4.8743 修正为 0.1333059175；原验收阈值仍为 0.35。所有阈值与预测几何均未修改。缺少足够数值证据时测量不可用；有限见证并非形式化几何证明。

## 检查命令与结果

在 `/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916` 执行：

```bash
env PYTHONPATH=/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/amax/anaconda3/envs/lfm/bin/python -m pytest -q tests/test_multiview_pipeline.py tests/test_mixture.py tests/test_multiview.py tests/test_probe_inputs.py tests/test_dagger.py tests/test_multistep_closed_loop.py tests/test_sharded_cache.py tests/test_batched.py tests/test_training_gates.py tests/test_model.py tests/test_threeway.py
```

结果：173 passed，7.98 秒。

```bash
env PYTHONPATH=/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/amax/anaconda3/envs/lfm/bin/python -m pytest -q tests/test_cad_validation.py tests/test_expanded_panel.py tests/test_sketch_executor.py
```

结果：34 passed，8 skipped，3.28 秒。跳过项为已归档 v2 专用契约测试，与当前自主 v3 不兼容。

```bash
env PYTHONPATH=/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/amax/anaconda3/envs/lfm/bin/python -m pytest -q tests/test_sketch_kernel_metrics.py
```

结果：18 passed，10.23 秒，包含真实 FreeCAD 回归。修改的生产文件均已通过 py_compile。没有配置独立 formatter、lint 或类型检查入口。

## 全量任务

运行目录：`/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fiveview_dagger3_dualgpu_20261016_v1`

父进程 PID：3262653。启动核验时两个特征构建 worker 为 3262672、3262673，均为 FEATURE_CACHING，已分别处理 40/4693、39/4692 个观测。当前状态以运行目录中的 status.json 为准；全量最终效果尚待任务完成评估。

- 720 条已见训练轨迹、1877 个 transition，先构建 9385 个五采样观测。
- 预适应最多离散 4000 / Flow 1000 次更新；随后三轮 DAgger，每轮最多 2000 / 500。
- 每轮 720×5=3600 个轨迹/view 实例，双卡分片采集、严格审计，汇总后 GPU0 微调统一 Actor。
- BS16，weight decay 1e-4，clip 1；离散/Flow 学习率预适应和第一轮 5e-5/2e-5，第二轮 3e-5/1e-5，第三轮 1e-5/5e-6。
- 验证对象为已见训练零件；纯自主基线和最终验收关闭专家恢复。
- 不启用 RL/Q。前端冻结，Profile/Distance FSQ 与有界 Flow 分开建模。已有运行不覆盖，严格验收阈值不变。
- 小批量与全量使用匹配源码哈希。外部共享依赖哈希记录在 config.json；运行期间应保持共享依赖稳定。真实 worker 异常或整轮零严格入库会标记 FAILED，当前流程没有自动重试。

进度条：

```bash
/home/amax/anaconda3/envs/lfm/bin/python /data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fiveview_dagger3_dualgpu_20261016_source_v3/tools/watch_multiview_dagger.py --run-dir /data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fiveview_dagger3_dualgpu_20261016_v1
```

损失曲线（模型训练阶段开始后产生 events）：

```bash
tensorboard --logdir /data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fiveview_dagger3_dualgpu_20261016_v1 --port 6010 --bind_all
```
