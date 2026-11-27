#!/usr/bin/env python3
"""Combine disjoint GT-state evaluation shards without rerunning any model/CAD."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.io import atomic_json
from minimal_cad.teacher_forced_strict import (
    aggregate_teacher_forced, fingerprint, validate_plan,
)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rate(n, d):
    return f"{n}/{d}（{100*n/d:.2f}%）" if d else "无分母"


def bounds(a, prefix):
    return (f"{100*a[prefix+'_lower_bound']:.2f}%–"
            f"{100*a[prefix+'_upper_bound']:.2f}%")


def combine(directories):
    plans, records, summaries, bindings, seen = [], [], [], [], set()
    common = None
    common_keys = ('schema', 'protocol', 'checkpoint', 'cache', 'selection',
                   'trajectory_manifest', 'source_summaries', 'full_plan_sha256',
                   'sources', 'freecad', 'pointercad_builder')
    for directory in directories:
        directory = Path(directory).resolve()
        summary_path, plan_path = directory/'summary.json', directory/'plan.json'
        manifest_path = directory/'manifest.json'
        summary, plan = read(summary_path), read(plan_path)
        manifest = read(manifest_path)
        if summary['manifest_sha256'] != sha(manifest_path):
            raise ValueError('shard_manifest_hash_mismatch')
        current_common = {k:manifest[k] for k in common_keys}
        current_common.update({k:manifest.get(k) for k in (
            'frontend_config', 'dataset_admission', 'reference_checkpoint',
            'checkpoint_mode', 'expected_checkpoint_sha256')})
        if common is not None and current_common != common:
            raise ValueError('shard_common_model_or_inputs_differ')
        common = current_common
        if summary.get('status') not in {
                'COMPLETE_TEACHER_FORCED', 'COMPLETE_REDUCED_TEACHER_FORCED'}:
            raise ValueError('shard_is_not_complete:'+str(directory))
        if summary['checkpoint_sha256'] != manifest['checkpoint']['sha256']:
            raise ValueError('shard_evaluated_checkpoint_binding_mismatch')
        full = plan['full_plan']
        validate_plan(full)
        if plan['full_plan_sha256'] != fingerprint(full):
            raise ValueError('full_plan_fingerprint_mismatch')
        if (summary['full_plan_sha256'] != fingerprint(full)
                or manifest['full_plan_sha256'] != fingerprint(full)):
            raise ValueError('shard_full_plan_binding_mismatch')
        selected = plan['selected_plan']
        selected_hash = fingerprint(selected)
        if any(value != selected_hash for value in (
                plan['selected_plan_sha256'], summary['selected_plan_sha256'],
                manifest['selected_plan_sha256'])):
            raise ValueError('shard_selected_plan_binding_mismatch')
        full_index = {t['trajectory_id']:t for t in full}
        if any(t != full_index.get(t['trajectory_id']) for t in selected):
            raise ValueError('selected_plan_is_not_original_full_plan_subset')
        if summary['protocol'] != manifest['protocol']:
            raise ValueError('shard_protocol_manifest_mismatch')
        if plans and full != plans[0]:
            raise ValueError('shard_full_plans_differ')
        if summaries and summary['protocol'] != summaries[0]['protocol']:
            raise ValueError('shard_protocols_differ')
        declared = {t['trajectory_id'] for t in plan['selected_plan']}
        if declared & seen:
            raise ValueError('overlapping_shard_trajectories')
        seen |= declared
        for record in summary['records']:
            declaration = full_index[record['trajectory_id']]['rows'][record['position']]
            if any(record.get(k) != declaration[k] for k in declaration):
                raise ValueError('record_full_plan_identity_mismatch')
            if (record['manifest_sha256'] != summary['manifest_sha256']
                    or record['input_provenance'] != manifest['inputs'][str(record['row_index'])]):
                raise ValueError('record_input_manifest_binding_mismatch')
        local = aggregate_teacher_forced(plan['selected_plan'], summary['records'])
        if local != summary['aggregate'] or local['pending_steps']:
            raise ValueError('incomplete_or_inconsistent_shard_aggregation')
        plans.append(full)
        records.extend(summary['records'])
        summaries.append(summary)
        bindings.append(dict(directory=str(directory), summary_sha256=sha(summary_path),
                             plan_sha256=sha(plan_path), manifest_sha256=summary['manifest_sha256']))
    if not plans or seen != {t['trajectory_id'] for t in plans[0]}:
        raise ValueError('shards_do_not_cover_all_720_trajectories')
    records.sort(key=lambda r: (r['row_index'], r['position']))
    result = aggregate_teacher_forced(plans[0], records)
    if result['planned_steps'] != 1877 or result['attempted_steps'] != 1877 or result['pending_steps']:
        raise ValueError('full_1877_steps_not_complete')
    return dict(schema='minimal_cad.teacher_forced_strict_combined.v1',
                status='COMPLETE_TEACHER_FORCED', protocol=summaries[0]['protocol'],
                full_plan_sha256=fingerprint(plans[0]), aggregate=result,
                common_inputs=common, source_shards=bindings, records=records)


def markdown(summary, autonomous):
    a = summary['aggregate']
    lines = ['# 720条任务：GT中间状态下的严格几何评估', '',
        '每一步从记录的GT当前STEP重新构建点云和BRep，由同一个固定模型自由预测并执行本步。'
        '不提供当前动作、父级或连续参数答案。前步失败也继续测试全部后续GT步骤。', '',
        '|指标|确认通过|未定|成功率可确定范围|', '|---|---:|---:|---:|',
        f"|严格单步几何|{rate(a['strict_steps'],1877)}|{a['unknown_steps']}|"
        f"{bounds(a,'strict_step_rate')}|",
        f"|全部独立步骤通过的任务|{rate(a['strict_trajectories'],720)}|"
        f"{a['unknown_trajectories']}|{bounds(a,'strict_trajectory_rate')}|", '',
        f"全部1877步均已尝试；模型推理完成{a['inferred_steps']}步，执行{a['executed_steps']}步，"
        f"有效实体{a['solid_valid_steps']}步。已知严格失败{a['failed_steps']}步，"
        f"基础设施/输入管线异常{a['pipeline_error_steps']}步（保留未定）。", '',
        '范围下限只计算已确认通过，上限假定未定全部通过；不是统计置信区间。'
        '任务通过要求其所有独立步骤通过，不能称为自主闭环成功率。', '',
        '评价从保存的预测STEP与对应GT下一状态STEP重新导入，统一tessellation tolerance=0.2mm、'
        '最多16384个确定性顶点、精确欧氏最近邻及GT包围盒归一化。'
        '严格阈值与前次五方法统一评估相同：CD≤0.05、2%半径F-score≥0.75、'
        '体积/面积相对误差≤0.25、安全布尔差异比例≤0.35，要求有效且实体数一致。'
        '布尔变化分母使用本步GT当前状态。', '',
        '模型输入保留原autonomous_eval/round0/view0/seed20261016，16384 raw点中采样512点，'
        '最终目标、语言及冻结前端不变。只将当前状态重置为GT；不是训练缓存特征评估。'
        '本次未训练、未按GT挑选预测或修复几何。数据属于已有训练设计。', '']
    identity = summary['common_inputs']
    lines += [f"实际评估权重：`{identity['checkpoint']['path']}`；"
              f"SHA256：`{identity['checkpoint']['sha256']}`。", '']
    if identity.get('checkpoint_mode') == 'explicit_checkpoint_comparison':
        lines += ['本次使用显式指定的对照权重；历史自主运行摘要只提供原任务计划、输入和采样协议。'
                  '重建GT观测与原固定训练缓存输入不同，严格CAD成功率也不同于缓存上的参数达标率。', '']
    if autonomous:
        old = autonomous['methods']['ours']
        lines += ['|同一严格评价标准|GT状态逐步评估|原自主闭环|', '|---|---:|---:|',
            f"|严格通过步骤/计划步骤|{a['strict_steps']}/1877|{old['strict_steps']}/1877|",
            f"|全部步骤严格通过任务/720|{a['strict_trajectories']}/720|"
            f"{old['strict_completed_trajectories']}/720|", '',
            '自主闭环失败后未访问的步骤保留在分母中；GT状态评估会继续访问所有后续步骤。'
            '因此两者差距同时反映状态误差累积和失败后无法继续执行的影响，不能全部归因于点云采样。', '']
    lines += ['|步骤位置|计划数|严格通过|已知失败|未定|', '|---|---:|---:|---:|---:|']
    for position, row in sorted(a['by_step_position'].items(), key=lambda kv:int(kv[0])):
        lines.append(f"|{position}|{row['planned']}|{row.get('pass',0)}|"
                     f"{row.get('fail',0)}|{row.get('unknown',0)}|")
    lines += ['', '逐步骤原始记录、输入和测量收据见 [summary.json](summary.json)。'
              '测试及测量异常说明见 [AUDIT_NOTES_ZH.md](AUDIT_NOTES_ZH.md)。', '']
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shard-dir', type=Path, action='append', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--autonomous-summary', type=Path)
    args = p.parse_args()
    output = args.output_dir.resolve()
    if (output/'summary.json').exists() or (output/'REPORT_ZH.md').exists():
        raise FileExistsError('refusing_to_replace_final_report')
    for shard in args.shard_dir:
        if output == shard.resolve() or shard.resolve() in output.parents:
            raise ValueError('combined_report_cannot_replace_a_source_shard')
    summary = combine(args.shard_dir)
    old = read(args.autonomous_summary) if args.autonomous_summary else None
    if args.autonomous_summary:
        summary['autonomous_comparison'] = dict(path=str(args.autonomous_summary.resolve()),
                                                sha256=sha(args.autonomous_summary))
    summary['reporter_source_sha256'] = sha(Path(__file__))
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output/'summary.json', summary)
    (output/'REPORT_ZH.md').write_text(markdown(summary, old))
    print(json.dumps({k:v for k,v in summary['aggregate'].items()
                      if k not in ['trajectories','by_step_position','failure_checks']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
