# Python 工具分类索引

按任务查找入口。工具文件位于本目录，现有代码、测试和实验记录使用这些路径。常用 Shell 入口见[启动脚本索引](../scripts/README.md)，数据和实验目录见[项目导航](../docs/README.md)。

先从项目根目录执行 `source scripts/env.sh`，再使用当前 uv 环境。普通命令行工具可通过 `uv run --no-sync python tools/<文件名>.py --help` 查看参数。FreeCAD 工作脚本由对应调用器启动。历史工具的默认数据路径和运行前提以源码及实验配置为准。

## Sonata 点云采样实验

- [build_sonata_sampling_cache.py](build_sonata_sampling_cache.py)
- [run_sonata_full_training.py](run_sonata_full_training.py)

## 数据准备与特征缓存

- [align_multistep_cache_contract.py](align_multistep_cache_contract.py)
- [build_cache.py](build_cache.py)
- [build_language_fixed_scale.py](build_language_fixed_scale.py)
- [build_language_free_smoke.py](build_language_free_smoke.py)
- [build_language_smoke.py](build_language_smoke.py)
- [build_oracle_strict_dataset.py](build_oracle_strict_dataset.py)
- [build_seen_part_language_cache.py](build_seen_part_language_cache.py)
- [build_sketch_cache.py](build_sketch_cache.py)
- [build_sketch_expanded_cache.py](build_sketch_expanded_cache.py)
- [cache_fusion360_native_multistep.py](cache_fusion360_native_multistep.py)
- [cache_fusion360_native_multistep_sharded.py](cache_fusion360_native_multistep_sharded.py)
- [cache_samepart128.py](cache_samepart128.py)
- [filter_trajectory_cache.py](filter_trajectory_cache.py)
- [make_no_r20c_prior_cache.py](make_no_r20c_prior_cache.py)
- [materialize_fusion360_rollout_templates.py](materialize_fusion360_rollout_templates.py)
- [prepare_autonomous_cache.py](prepare_autonomous_cache.py)
- [prepare_fusion360_native_multistep.py](prepare_fusion360_native_multistep.py)
- [prepare_multistep32.py](prepare_multistep32.py)
- [prepare_multistep500.py](prepare_multistep500.py)
- [prepare_samepart128.py](prepare_samepart128.py)
- [prepare_scale1000.py](prepare_scale1000.py)
- [prepare_scale10000.py](prepare_scale10000.py)
- [prepare_zero2cad_full.py](prepare_zero2cad_full.py)
- [subset_cached_features.py](subset_cached_features.py)
- [validate_fusion360_native_multistep.py](validate_fusion360_native_multistep.py)

## 监督训练与强化学习

- [online_cad_rl_smoke.py](online_cad_rl_smoke.py)
- [posttrain_discrete_rl.py](posttrain_discrete_rl.py)
- [run_measured_train.py](run_measured_train.py)
- [train.py](train.py)

## DAgger 与多视角训练

- [build_dagger_cache.py](build_dagger_cache.py)
- [build_multiview_cache.py](build_multiview_cache.py)
- [launch_multiview_dagger.py](launch_multiview_dagger.py)
- [run_multiview_dagger.py](run_multiview_dagger.py)
- [watch_multiview_dagger.py](watch_multiview_dagger.py)

## 推理与评测

- [evaluate_cad.py](evaluate_cad.py)
- [evaluate_teacher_forced_strict.py](evaluate_teacher_forced_strict.py)
- [infer_discrete_rl.py](infer_discrete_rl.py)
- [infer_seen_variations_discrete_rl.py](infer_seen_variations_discrete_rl.py)
- [rescore_samepart_probe.py](rescore_samepart_probe.py)
- [run_multistep_closed_loop.py](run_multistep_closed_loop.py)
- [run_samepart_probe.py](run_samepart_probe.py)
- [run_seen_part_variations.py](run_seen_part_variations.py)

## 数据与观测审计

- [audit_execution_gap.py](audit_execution_gap.py)
- [audit_firststep_observation_gap.py](audit_firststep_observation_gap.py)
- [audit_fusion360_native_multistep_tensorization.py](audit_fusion360_native_multistep_tensorization.py)
- [audit_gt_oracle.py](audit_gt_oracle.py)
- [audit_multistep_candidates.py](audit_multistep_candidates.py)
- [audit_original_targets.py](audit_original_targets.py)
- [audit_rollout_pointcloud_gap.py](audit_rollout_pointcloud_gap.py)
- [audit_scale_gap.py](audit_scale_gap.py)
- [audit_zero2cad_full_tensorization.py](audit_zero2cad_full_tensorization.py)
- [check_scale_preflight.py](check_scale_preflight.py)
- [merge_firststep_observation_audit.py](merge_firststep_observation_audit.py)
- [run_latest_threeway_audit.py](run_latest_threeway_audit.py)
- [run_threeway_observation_audit.py](run_threeway_observation_audit.py)

## 外部基线与统一比较

- [assess_external_strict.py](assess_external_strict.py)
- [assess_five_method_strict.py](assess_five_method_strict.py)
- [audit_external_native_dataset.py](audit_external_native_dataset.py)
- [build_external_baseline_dataset.py](build_external_baseline_dataset.py)
- [evaluate_react_metrics.py](evaluate_react_metrics.py)
- [prepare_external_react_feedback.py](prepare_external_react_feedback.py)
- [run_external_baseline_closed_loop.py](run_external_baseline_closed_loop.py)
- [run_external_four_pipeline.py](run_external_four_pipeline.py)
- [run_react_gt_state_teacher_forced.py](run_react_gt_state_teacher_forced.py)
- [smoke_external_native_execution.py](smoke_external_native_execution.py)
- [snapshot_external_sources.py](snapshot_external_sources.py)
- [summarize_external_four.py](summarize_external_four.py)
- [train_external_baseline.py](train_external_baseline.py)

## CAD 与网格处理

- [export_step_meshes.py](export_step_meshes.py)
- [freecad_extract_mesh.py](freecad_extract_mesh.py)
- [inference_web_mesh.py](inference_web_mesh.py)
- [standalone_step_worker.py](standalone_step_worker.py)

## 报告与可视化

- [compare_sketch_panels.py](compare_sketch_panels.py)
- [draw_online_rl_architecture.py](draw_online_rl_architecture.py)
- [export_training_curves.py](export_training_curves.py)
- [plot_step_mesh_comparisons.py](plot_step_mesh_comparisons.py)
- [render_successful_step_comparisons.py](render_successful_step_comparisons.py)
- [render_val_mesh_comparisons.py](render_val_mesh_comparisons.py)
- [render_val_step_comparisons.py](render_val_step_comparisons.py)
- [report_observation_gap_experiment.py](report_observation_gap_experiment.py)
- [report_scale1000.py](report_scale1000.py)
- [report_teacher_forced_strict.py](report_teacher_forced_strict.py)
- [report_threeway_observation_audit.py](report_threeway_observation_audit.py)
- [summarize_sketch_smoke.py](summarize_sketch_smoke.py)

## 历史规模实验

- [monitor_scale10000.py](monitor_scale10000.py)
- [scale128_bs16.py](scale128_bs16.py)
- [scale128_compare.py](scale128_compare.py)
