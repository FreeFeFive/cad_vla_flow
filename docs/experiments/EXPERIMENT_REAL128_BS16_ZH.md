# 128条实验：BS16、初始学习率0.0006

用户授权将BS从8改为16、提高学习率，并重新完成一轮128条训练。两个阶段的初始学习率均从0.0003提高到0.0006；离散阶段固定，Flow余弦衰减至0.000006。AdamW、weight_decay=0、无梯度累积。

复用此前同一份train112/val16缓存和样本顺序，从同seed20260917重新初始化。架构、监督目标、0.5 mm参数验收、每500步评估、训练门槛及提前停止规则保持一致。离散最大10000次更新、Flow最大4000次更新。BS与LR同时改变，且相同更新预算下每例参与训练次数增加，不能将效果单独归因于BS或LR。

先检查缓存SHA256、样本身份、当前模型/训练源码与上一轮一致，再做实际BS16的train16/val2、两阶段各2步smoke。正式实验只使用GPU3和共享锁；输出目录拒绝覆盖。

运行目录：`/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_real128_bs16_lr0p0006_20260919_v1`。

```bash
bash scripts/experiments/run_scale128.sh bs16-prepare
bash scripts/experiments/run_scale128.sh bs16-dry
bash scripts/experiments/run_scale128.sh bs16-train
bash scripts/experiments/run_scale128.sh bs16-cad
bash scripts/experiments/run_scale128.sh bs16-report
```

前一轮已发现GT/执行器语义和支持面精度问题，本轮保留原样用于用户请求的超参数对照。不会把已知数据问题的修复混入本次结果。最终同时报告训练拟合、验证各模块/FSQ bin误差、连续参数误差、实际CAD执行与几何成功。

状态以`train_v1/status.json`、`cad_v1/summary.json`为准；结果在`comparison_v1/RESULTS_ZH.md`、`summary.json`和`cases.csv`。配置准备、smoke完成或训练结束，都不能替代验证成功。

检查记录：`bash -n scripts/experiments/run_scale128.sh`与新脚本py_compile通过；`pytest tests/test_scale128_compare.py tests/test_training_gates.py tests/test_batched.py -q -p no:cacheprovider`为13 passed。准备阶段确认缓存SHA256、112/16样本身份、模型核心和训练器源码均与上一轮一致。实际BS16的16/2 smoke完成，两阶段各2步，trainer约4.25秒，峰值allocated显存727905280 bytes；smoke训练质量门槛未通过，属于预期的短流程诊断。正式训练从头初始化，状态和真实结果持续记录在独立run中。

## 最终结果

正式训练、全部128次CAD执行和同样本对照报告均已完成。离散1500步结束（连续两次训练全对），Flow完成4000步，总训练约514.8秒；峰值allocated显存729084928 bytes。两个阶段冻结参数哈希均保持一致，逐步检查未发现冻结参数梯度。配置差异经核对只有运行目录、batch size及两个初始学习率。

训练集：完整离散动作112/112、完整0.5 mm参数验收112/112，Profile/Distance参数MAE约0.00709/0.01185 mm；CAD执行有效74/112、严格几何成功68/112。上一轮对应执行有效75/112、严格成功64/112。Flow仅最后一次评估通过训练门槛，连续两次稳定条件未满足，整体stage_gates_passed=false。

| 相同val16上的指标 | BS8、LR0.0003 | BS16、LR0.0006 |
|---|---:|---:|
| Operation / Pointer | 10/16、4/16 | 11/16、5/16 |
| Topology / Profile离散整体 | 7/16、0/16 | 6/16、0/16 |
| Distance FSQ | 6/16 | 7/16 |
| Profile平均bin偏差 | 14.2778 | 16.6574 |
| GT父级条件Profile平均bin偏差 | 2.6667 | 2.9722 |
| Profile最终参数MAE | 17.3645 mm | 19.6296 mm |
| Distance最终MAE | 24.2141 mm | 20.8499 mm |
| 实际执行有效 | 14/16 | 13/16 |
| 严格几何成功 / 完整参数≤0.5 mm | 0/16、0/16 | 0/16、0/16 |

BS16/LR0.0006加快了离散训练拟合，验证表现有升有降，没有解决整体泛化问题。新模型Flow每例约571.4次参与更新，上一轮约285.7次；比较不隔离训练曝光次数。正式结论仅限此次固定16条验证集、单seed，且仍含已知数据/执行语义问题。

`bash scripts/experiments/run_scale128.sh bs16-prepare/bs16-dry/bs16-train/bs16-cad/bs16-report`各阶段均以退出码0完成；最终核对了128条唯一CAD记录、256条新旧模型匹配CSV记录及报告聚合一致性。权重位于运行目录`train_v1/final.pt`，完整比较位于`comparison_v1/RESULTS_ZH.md`。
