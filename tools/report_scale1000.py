#!/usr/bin/env python3
"""Join recorded model and actual CAD results; never select or repair predictions."""
import argparse
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from minimal_cad.io import atomic_json, digest


def summarize(records):
    return dict(tasks=len(records),
        counts={key:sum(bool(r[key]) for r in records) for key in (
            'operation','pointer','topology','distance_code','profile_codes_with_topology',
            'profile_numeric_within_tolerance','distance_numeric_within_tolerance',
            'profile_module_within_tolerance','distance_module_within_tolerance',
            'action_parameters_within_tolerance','executed','solid_valid','success',
            'executable_within_parameter_tolerance','executed_without_kernel_quality_measurement')},
        errors={key:dict(mean=sum(r[key] for r in records)/len(records),max=max(r[key] for r in records))
            for key in ('profile_coarse_mae_mm','profile_final_mae_mm',
                        'profile_final_max_error_mm','distance_coarse_error_mm','distance_final_error_mm')})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    run=args.run_root
    training=json.loads((run/'train_v1/final_metrics.json').read_text())
    status=json.loads((run/'train_v1/status.json').read_text())
    cad=json.loads((run/'cad_v1/summary.json').read_text())
    selection=json.loads((run/'selection/selection.json').read_text())
    if status['status']!='COMPLETE' or cad['status']!='COMPLETE':
        raise ValueError('Training and actual CAD execution must both finish')
    lookup={(r['split'],r['sample_id']):r for r in cad['records']}
    if len(lookup)!=1000 or len(cad['records'])!=1000:
        raise ValueError('Report requires exactly 1000 distinct attempted CAD cases')
    manifests={}
    for split in ('train','val'):
        with (run/'selection'/f'{split}.jsonl').open() as stream:
            manifests[split]=[json.loads(line) for line in stream]
    # R20-C was selected on the first 32 canonical validation rows. Report
    # both the full fixed val100 and the subset with new design identities.
    previous_val_designs={(r['source_dataset'],r['design_id']) for r in manifests['val'][:32]}
    records=[]
    for split,expected in (('train',900),('val',100)):
        report=training[split]
        if len(report['predictions'])!=expected or len(manifests[split])!=expected:
            raise ValueError('Recorded prediction counts differ from selection')
        for i,pred in enumerate(report['predictions']):
            case=lookup[(split,pred['sample_id'])]
            original=manifests[split][i]
            if pred['sample_id']!=original['sample_id']+'::one_edit_next':
                raise ValueError('Source and output order mismatch')
            detail=json.loads((run/'cad_v1'/split/f'row_{i:04d}'/'candidate_00/result.json').read_text())
            kernel=(detail.get('execution') or {}).get('metrics') or {}
            records.append(dict(split=split,row=i,sample_id=pred['sample_id'],
                design_id=original['design_id'],source_dataset=original['source_dataset'],
                prior_frontend_selection_design=(split=='val' and
                    (original['source_dataset'],original['design_id']) in previous_val_designs),
                **report['free']['per_task'][i], **report['free_geometry']['per_task'][i],
                **report['tolerance']['per_task'][i],
                executed_without_kernel_quality_measurement=bool(case['executed'] and not kernel.get('kernel_metric_available')),
                kernel_metric_error=kernel.get('kernel_metric_error'),
                **{k:case[k] for k in ('executed','solid_valid','success',
                    'executable_within_parameter_tolerance','current_step','target_step','predicted_step','error')}))
    groups={split:summarize([r for r in records if r['split']==split]) for split in ('train','val')}
    fresh=[r for r in records if r['split']=='val' and not r['prior_frontend_selection_design']]
    if fresh:
        groups['val_new_to_frontend_selection_designs']=summarize(fresh)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    result=dict(status='COMPLETE',total_cases=len(records),groups=groups,
        stage_gates_passed=training['stage_gates_passed'],stages=training['stages'],
        tolerances=dict(profile_mm=.5,distance_mm=.5,statistic='per_case_max_active_scalar_error'),
        scope='real_multiple_parts_one_edit; parameter_tolerance_is_not_surface_distance',
        flow_decomposition={split:{name:{k:v for k,v in training[split][name].items() if k!='per_task'}
            for name in ('free_geometry','gt_code_flow_diagnostic')} for split in ('train','val')},
        gt_code_flow_diagnostic_is_not_autonomous=True,
        source_selection=selection,
        input_hashes={name:digest(run/name) for name in (
            'train_v1/final_metrics.json','train_v1/final.pt','cad_v1/summary.json')})
    atomic_json(args.output_dir/'summary.json',result)
    with (args.output_dir/'cases.csv').open('x',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    table=['# 1000 组实验实际结果','',
        '训练 900 / 验证 100；冻结前端、独立 FSQ + bounded Flow，无 RL。',
        '0.5 mm 是每案例有效标量最大误差门槛；原严格 CAD 指标独立保留。','',
        '| 指标 | Train 900 | Val 100 |','|---|---:|---:|']
    for key,label in (
        ('operation','Operation'),('pointer','Pointer（等价正样本）'),('topology','Topology'),
        ('profile_codes_with_topology','Profile 离散整体'),('distance_code','Distance FSQ'),
        ('profile_numeric_within_tolerance','Profile 数值误差 ≤0.5 mm（GT 槽位诊断）'),
        ('distance_numeric_within_tolerance','Distance 数值误差 ≤0.5 mm'),
        ('profile_module_within_tolerance','Profile 模块 ≤0.5 mm（拓扑/坐标系正确）'),
        ('action_parameters_within_tolerance','完整动作参数 ≤0.5 mm'),
        ('executed','实际执行'),('solid_valid','有效实体'),
        ('executable_within_parameter_tolerance','有效执行且参数 ≤0.5 mm'),('success','原严格 CAD 成功')):
        table.append(f"| {label} | {groups['train']['counts'][key]}/900 | {groups['val']['counts'][key]}/100 |")
    table.extend(['','| Flow 误差（mm） | Train 900 | Val 100 |','|---|---:|---:|'])
    for mode,key,label in (
        ('free_geometry','profile_coarse_mae_mm','自由推理 Profile / Flow 前 MAE'),
        ('free_geometry','profile_final_mae_mm','自由推理 Profile / Flow 后 MAE'),
        ('free_geometry','profile_final_max_error_mm','自由推理 Profile / 最大误差'),
        ('free_geometry','distance_coarse_mae_mm','自由推理 Distance / Flow 前 MAE'),
        ('free_geometry','distance_final_mae_mm','自由推理 Distance / Flow 后 MAE'),
        ('free_geometry','distance_final_max_error_mm','自由推理 Distance / 最大误差'),
        ('gt_code_flow_diagnostic','profile_final_mae_mm','GT 条件诊断 Profile / Flow 后 MAE'),
        ('gt_code_flow_diagnostic','distance_final_mae_mm','GT 条件诊断 Distance / Flow 后 MAE')):
        table.append(f"| {label} | {training['train'][mode][key]:.6f} | {training['val'][mode][key]:.6f} |")
    table.extend(['','上述 Profile 自由推理数值按 GT 槽位对齐，必须结合拓扑与支持面命中率解释；GT 条件诊断不代表自主推理成功。',
        '完整逐案例结果：cases.csv；完整指标与输入哈希：summary.json。',
        '验证集沿用 canonical validation；R20-C 曾在前 32 条上选型。summary.json 另外列出未参与该次前端选型的零件子集，不能把全体 val100 称为完全未使用过的盲测。',
        '本次目标采用 sealed surrogate next，而非任意多步最终设计；所选数据都是单 Profile。',
        f"训练阶段质量门槛是否全部通过：{training['stage_gates_passed']}。训练完成不等于所有案例达标。"])
    (args.output_dir/'RESULTS_ZH.md').write_text('\n'.join(table)+'\n')
    print(json.dumps(dict(status='COMPLETE',groups=groups),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
