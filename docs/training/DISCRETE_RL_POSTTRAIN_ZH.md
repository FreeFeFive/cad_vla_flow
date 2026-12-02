# 离散动作 Post-training RL

本版本在自主 v3 监督模型之上增加离散动作候选排序，不改变原有监督训练和自由推理入口。

## 固定边界

- R20-C/Sonata 冻结特征和模型的视觉状态投影保持冻结。
- Profile Flow、Distance Flow 以及连续 residual 不参与 RL 更新。
- Q 输入是结构化离散动作：Operation、Pointer、Extent、Direction、拓扑、Curve 类型和 FSQ bin。
- 默认只训练 Q critic；Actor 更新必须显式提供 `--actor-steps`。
- 缓存前缀受 `train<=32`、`val<=4` 限制，不加载全量 split 参与计算。

候选池最多 8 个：Actor baseline、Operation/Pointer/Extent/Direction/Distance
FSQ/Profile FSQ 的单字段 Top-2 变体，以及首个有效 Curve 类型的 Top-2 变体。
Curve 类型变体会同步重算 Profile 有效槽 mask；连续 Profile/Distance Flow residual
不会被候选替换。
Profile/Curve 变体优先修改当前有效槽位中 Top-1 与 Top-2 logit 间隔最小的槽位，
避免多 loop/多 curve 时始终只改第一个槽位。候选生成仍是有限的单字段干预，不能替代
监督 Actor 对多个同时错误字段的联合预测。

## 训练 Q critic

```bash
/home/amax/anaconda3/envs/lfm/bin/python tools/posttrain_discrete_rl.py \
  --cache /home/amax/LFM/cad_vla_flow_runs/cad_autonomous_real512_20260920_v1/cache512/cache.pt \
  --checkpoint /home/amax/LFM/cad_vla_flow_runs/cad_autonomous_real512_20260920_v1/train_v1/final.pt \
  --run-dir /home/amax/LFM/cad_vla_flow_runs/cad_discrete_rl_posttrain_<timestamp> \
  --device cuda:0 --train-limit 32 --val-limit 4 \
  --candidates 8 --q-steps 200 --selection-margin 0.10 --eval-every 20
```

输出包括：

- `q_critic.pt`：结构化 Action Embedding 和 Q 网络；
- `final.pt`：保持 autonomous v3 checkpoint 契约的 Actor 权重；
- `final_metrics.json`：监督 Actor 与 Q rerank 的模块指标；
- `q_eval_*.json`：训练过程评估；
- `config.json`：缓存、权重、奖励范围和冻结边界 receipt。

Q 训练不会盲目保存最后一步。每次评估都按照训练集上的
“候选 regret + 基线负增益惩罚”选择最佳 critic，并在 `config.json` 和
`q_critic.pt` 中记录 `q_best_step`。这避免小批量反复更新后 Q 过拟合，反而破坏冻结的监督 Actor。

## 可选 Actor 更新

只有在 Q-only 的 Top-1/Top-8 排序优于基线后才建议开启：

```bash
  --actor-steps 50 --actor-lr 1e-5 --advantage-weight 0.25 --kl-weight 0.05
```

Actor loss 包含监督 anchor、以 baseline 为零点的 Q advantage-weighted behavior cloning 和相对原监督 Actor 的 KL 约束。Flow 参数在整个过程中保持冻结。

## Q-reranked 推理

```bash
PYTHONPATH=/home/amax/LFM \
/home/amax/anaconda3/envs/lfm/bin/python tools/infer_discrete_rl.py \
  --cache <cache.pt> --checkpoint <posttrain>/final.pt \
  --q-checkpoint <posttrain>/q_critic.pt \
  --output-dir <new-inference-dir> --split val --rows 0 1 2 3 \
  --device cuda:0 --candidates 8 --execute-cad
```

推理脚本同时保存原 Actor 动作和 Q 选中的动作；只有 Q 选中的真实预测会送入 FreeCAD。目标标签只用于事后统计，不参与候选选择。
如果 Q 的最高候选相对 baseline 的预测增益低于 `--selection-margin`（默认从 Q checkpoint
receipt 读取，当前新版本为 `0.10`），推理会回退到
baseline，并同时记录 raw Q index 和回退标志，避免低置信度重排破坏原 Actor。
也可以增加 `--min-q-value` 设置绝对置信度下限；该参数同样默认从 checkpoint receipt 读取。

## Seen-part variation 验证

此前已由 FreeCAD 生成并验收的同零件修改面板，可以作为只读 val 输入测试
Q 的泛化选择，但不混入 Q 训练：

```bash
/home/amax/anaconda3/envs/lfm/bin/python tools/infer_seen_variations_discrete_rl.py \
  --output-dir /home/amax/LFM/cad_discrete_rl_seen_variations_val4_<timestamp> \
  --device cuda:0
```

默认四条分别是 Profile 缩放、支持面变化、Operation 切换和 Distance 缩放。
该入口只重建保存的 observation/features，目标标签只用于事后评分，并强制
`train_count=0、val_count<=4`；它测试的是 seen-part counterfactual，不替代设计不重叠的 val。

## 奖励和验收

Q 训练使用 Operation、Pointer、Extent、Direction、拓扑、Profile FSQ、Distance FSQ 和离散有效性组成的模块级 reward。连续 Flow 数值误差不作为 RL 动作变量。

正式实验必须同时报告：模块准确率、Correct candidate Recall@8、Q Top-1、FreeCAD compiled/executed/solid_valid，以及严格 CAD success。Q-only 未超过基线时，不应继续 Actor 更新。

Q 输出经过 sigmoid 限制在 `[0,1]`，与模块 reward 的范围一致；ranking loss 对所有非平局
候选对施加排序约束，而不是只比较 best 候选。Q 评估还会记录
`q_pairwise_accuracy`（排除 reward 平局的候选对）、
`q_selection_regret_mean`（Q 选中 reward 与候选池最佳 reward 的差）、
`q_selected_reward_mean`、`q_selected_vs_baseline_reward_delta` 和
`q_baseline_fallback_rate`。这些指标用于
区分“Q 分数有跨度”和“Q 实际选对候选”，不能用 Q 分数跨度代替排序证据。
