#!/usr/bin/env python3
"""Publish the completed, precision-matched observation audit without inference."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from tools import report_threeway_observation_audit as report

ROOT = Path('/home/amax/LFM/cad_vla_flow_runs/cad_observation_gap_20261018_v1')
OLD_EVAL = Path('/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fusion360_stage3_dagger_i01_train_full2051_20261013_v2/flow_eval_04000.json')
ARMS = ('A_cached', 'T_recomputed', 'S_GTraw', 'D_renderedraw', 'R_reobserved')
MODELS = ('old', 'latest')
MANIFEST = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def track(path, expected=None):
    path = Path(path).resolve()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    value = h.hexdigest()
    require(expected is None or value == expected, f'SHA256 mismatch: {path}')
    require(str(path) not in MANIFEST or MANIFEST[str(path)]['sha256'] == value, f'input changed: {path}')
    MANIFEST[str(path)] = {'sha256': value, 'size_bytes': path.stat().st_size}
    return path


def load(path, complete=False, expected=None):
    value = json.loads(track(path, expected).read_text(encoding='utf-8'))
    require(not complete or value.get('status') == 'COMPLETE', f'not COMPLETE: {path}')
    return value


def lines(path):
    with track(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def add(acc, value):
    acc['attempted'] += 1
    metrics = value.get('metrics')
    if metrics is not None:
        acc['comparable'] += 1
        for key, correct in metrics['discrete'].items():
            acc[key] += int(correct is True)
        acc['whole_discrete_exact_frame'] += int(value['whole_discrete_exact_frame'] is True)
        acc['joint_0_5mm'] += int(metrics['tolerance']['action_parameters_within_tolerance'] is True)
        acc['pointer_exact_frame'] += int(value['pointer_exact_frame'] is True)
        acc['same_support_frame'] += int(metrics['tolerance']['same_support_frame'] is True)


def fraction(correct, total):
    return f'{correct}/{total} ({100 * correct / total:.2f}%)' if total else '0/0（不可比）'


def fr(value):
    return fraction(value['correct'], value['denominator']) + (f"；缺{value['unavailable']}" if value['unavailable'] else '')


def table(header, rows):
    def cells(row):
        return '|' + '|'.join(str(v).replace('|', '\\|').replace('\n', '<br>') for v in row) + '|'
    return [cells(header), '|' + '|'.join('---' for _ in header) + '|'] + [cells(row) for row in rows] + ['']


def number(value):
    return f'{value:.6g}' if report.finite(value) else 'NA'


def trend(before, after):
    return '下降' if after < before else '上升' if after > before else '持平'


def load_panel_pointcloud(three):
    """Bind the supplemental CPU census to the formal threeway panel and receipts."""
    base = ROOT / 'panel_pointcloud32'
    audit = load(base / 'audit_checks.json')
    require(audit.get('status') == 'PASS' and audit.get('all_passed') is True and audit.get('cases') == 32, 'panel CPU audit must pass for all 32 cases')
    require(audit.get('checks') and audit.get('check_count') == len(audit['checks']) and all(value is True for value in audit['checks'].values()), 'panel CPU audit has missing/failed checks')
    expected_files = {'summary.json', 'cases.jsonl', 'provenance.json', 'report.md'}
    require(set(audit.get('output_sha256', {})) == expected_files, 'panel CPU output receipts incomplete')
    for name, expected in audit['output_sha256'].items():
        track(base / name, expected)
    panel = load(base / 'summary.json', True)
    provenance = load(base / 'provenance.json')
    require(panel.get('schema') == provenance.get('schema') == 'cad_observation_gap.panel_pointcloud.v1', 'panel CPU schema differs')
    require(panel.get('selected_cases') == three['completed_cases'] == 32 and provenance.get('gpu_used') is False, 'panel CPU scope differs')
    checks = panel['checks']
    require(checks.get('completed_panel_required') is True and checks.get('case_count_matches') is True and checks.get('historical_sampling_receipts_verified') == checks.get('all_raw_clouds_16384') == 32 and checks.get('missing_cases') == 0 and checks.get('gpu_used') is False, 'panel CPU completeness/sampling checks differ')
    require(Path(provenance['panel_summary']['path']).resolve() == (ROOT / 'threeway_high_full32/summary.json').resolve(), 'panel CPU references another threeway run')
    require(provenance['cache_index']['sha256'] == three['cache_sha256'], 'panel CPU cache differs')
    for key in ('panel_summary', 'panel_selection', 'source_run_config', 'cache_index'):
        receipt = provenance[key]
        track(receipt['path'], receipt['sha256'])
    selection = load(provenance['panel_selection']['path'])
    selected = {row['trajectory_id']: row for row in selection['cases']}
    require(len(selected) == len(selection['cases']) == 32, 'panel CPU selection duplicated/incomplete')
    require(set(selected) == {row['trajectory_id'] for row in three['cases']}, 'panel CPU/threeway identities differ')
    track(base / 'cases.jsonl', panel['cases_sha256'])
    records = list(lines(base / 'cases.jsonl'))
    require(len(records) == len({row['trajectory_id'] for row in records}) == 32 and {row['trajectory_id'] for row in records} == set(selected), 'panel CPU case identities differ')
    for row in records:
        pair = selected[row['trajectory_id']]
        require(row['status'] == 'OK' and row['historical_receipt_verified'] is True and row['shared_B_C_indices'] is True and row['populations'] == {arm:16384 for arm in ('A','B','C')}, 'panel CPU raw clouds or receipt incomplete')
        require((row['row'], row['position'], row['stratum'], row['previous_first_strict']) == (pair['second']['row'], pair['second']['position'], pair['stratum'], pair['first']['strict_success']), 'panel CPU selection identity/stratum differs')
        for receipt in row['sources'].values():
            track(receipt['path'], receipt['sha256'])
    for receipt in provenance['cache_shards']:
        track(receipt['path'], receipt['sha256'])
    for path, expected in ((provenance['command'][0], provenance['script_sha256']), (PROJECT / 'tools/audit_rollout_pointcloud_gap.py', provenance['metric_tool_sha256']), (PROJECT / 'minimal_cad/multiview.py', provenance['multiview_source_sha256'])):
        track(path, expected)
    for group, rows in (('all', records), ('previous_first_strict_true', [r for r in records if r['previous_first_strict'] is True]), ('previous_first_strict_false', [r for r in records if r['previous_first_strict'] is False]), ('previous_first_strict_unknown', [r for r in records if not isinstance(r['previous_first_strict'], bool)])):
        value = panel['groups'][group]
        require(value['total'] == value['available'] == len(rows) and value['missing'] == 0, f'panel CPU group counts differ: {group}')
        if rows:
            for metric in ('A_B_16384.chamfer_normalized', 'A_C_16384.chamfer_normalized', 'B_C_16384.chamfer_normalized', 'B_C_512.chamfer_normalized'):
                require(value['metrics'][metric]['count'] == len(rows), f'panel CPU metric missing: {group}/{metric}')
    return panel, audit


def load_failure_analysis(initial, sources):
    failure = load(ROOT / 'firststep_failure_analysis.json')
    require(failure.get('schema') == 'cad_observation_gap.firststep_failure_analysis.v1' and failure['validation'].get('all_passed') is True and all(v is True for v in failure['validation']['checks'].values()), 'historical failure analysis did not pass validation')
    require({(s['path'],s['sha256']) for s in failure['sources']} == {(s['path'],s['sha256']) for s in sources} and all(s['status'] == 'COMPLETE' for s in failure['sources']), 'failure analysis source receipts differ')
    summary = failure['summary']
    counts = {'raw_whole_discrete':sum(report.discrete(r).get('whole_action_discrete') is True for r in initial), 'action_parameters_0p5mm':sum((report.metrics(r).get('tolerance') or {}).get('action_parameters_within_tolerance') is True for r in initial), **{key:sum(r.get(field) is True for r in initial) for key,field in (('strict_CAD','strict_success'),('compiled','compiled'),('executed','executed'),('solid_valid','solid_valid'))}}
    require(summary['denominator'] == len(initial) and all(summary['counts'][key] == value for key,value in counts.items()), 'failure analysis historical counts differ')
    pipeline = {'not_compiled':len(initial)-counts['compiled'], 'compiled_not_executed':counts['compiled']-counts['executed'], 'executed_invalid_solid':counts['executed']-counts['solid_valid'], 'valid_solid_not_strict':counts['solid_valid']-counts['strict_CAD'], 'strict_success':counts['strict_CAD']}
    require(summary['pipeline_mutually_exclusive'] == pipeline and sum(pipeline.values()) == len(initial), 'failure analysis pipeline counts differ')
    for metric, name in (('raw_whole_discrete','raw_vs_strict'), ('action_parameters_0p5mm','action_parameters_vs_strict')):
        cross = Counter()
        for row in initial:
            a = report.discrete(row).get('whole_action_discrete') is True if metric == 'raw_whole_discrete' else (report.metrics(row).get('tolerance') or {}).get('action_parameters_within_tolerance') is True
            b = row.get('strict_success') is True
            cross['both_true' if a and b else 'a_true_b_false' if a else 'a_false_b_true' if b else 'both_false'] += 1
        require(all(summary['cross_tables'][name][key] == cross[key] for key in ('both_true','a_true_b_false','a_false_b_true','both_false')), f'failure analysis cross table differs: {name}')
    return summary


def plot(aggregate):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/cad_observation_gap_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, metric, title in zip(axes, ('whole_discrete_exact_frame', 'joint_0_5mm'), ('Exact-frame whole discrete', 'Joint parameters within 0.5 mm')):
        for model, offset, color in [('old', -.18, '#4978a8'), ('latest', .18, '#dd8745')]:
            values = [100 * aggregate[f'{model}/{arm}'][metric] / 720 for arm in ARMS]
            bars = ax.bar([i + offset for i in range(5)], values, .36, label=model, color=color)
            ax.bar_label(bars, fmt='%.1f', fontsize=8, padding=2)
        ax.set(xticks=range(5), xticklabels=['A cached', 'T same512', 'S GTraw', 'D render', 'R reobs'], ylim=(0, 108), ylabel='Correct / all 720 attempts (%)', title=title)
        ax.legend(frameon=False)
    fig.suptitle('First-step paired input audit; fixed old/latest checkpoints, matmul=high')
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=180)
    plt.close(fig)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-json', type=Path, default=ROOT / 'validation.json')
    args = parser.parse_args()
    outputs = [ROOT / name for name in ('REPORT_ZH.md', 'experiment_checks.json', 'firststep_5arms.png')]
    require(not any(p.exists() for p in outputs), 'report outputs already exist; refusing overwrite')
    cpu = load(ROOT / 'pointcloud_full/summary.json', True)
    first_dir = ROOT / 'firststep_high_combined720'
    first = load(first_dir / 'summary.json', True)
    require(first['parents']['prefix']['selected_slice'] == [0,360] and first['parents']['suffix']['selected_slice'] == [360,720], 'formal first-step shards must cover fixed disjoint halves')
    require(first['source_verification']['all_preexisting_other_sources_equal'] is True, 'first-step source verification missing')
    for path, receipt in first['input_sha256'].items():
        track(path, receipt['sha256'])
    for name, expected in first['output_sha256'].items():
        track(first_dir / name, expected)
    three = load(ROOT / 'threeway_high_full32/summary.json', True)
    provenance = load(ROOT / 'pointcloud_full/provenance.json')
    validation = load(args.validation_json)
    require(validation.get('tests_passed') == 111 and Path(validation['cwd']).resolve() == PROJECT, 'need final 111-test receipt and project cwd')
    require(validation.get('commands') and all(c.get('exit_code') == 0 and c.get('command') and c.get('result') for c in validation['commands']), 'validation commands must all pass')
    require(any('pytest' in c['command'] for c in validation['commands']), 'pytest command absent from validation receipt')
    require(all(s.get('weights_updated') is False and s.get('float32_matmul_precision') == 'high' for s in (first, three)), 'require unchanged actors and historical matmul=high')
    require(provenance.get('gpu_used') is False and provenance.get('checkpoint_loaded') is False, 'point-cloud census must be CPU-only')
    sources = provenance['summaries']
    require(sources == three['historical_source_summaries'] and len(sources) == 2, 'historical shard receipts differ')
    history = [row for s in sources for row in load(s['path'], True, s['sha256'])['steps']]
    initial = [r for r in history if r['position'] == 0]
    require(len(history) == 1469 and len(initial) == 720, 'historical census must be 1469 attempted / 720 first steps')
    require(len({(r['trajectory_id'], r.get('view_id', 0), r['position']) for r in history}) == 1469, 'duplicate historical case')
    require(cpu['input_attempts'] == cpu['selected_attempts'] == cpu['groups']['all']['total'] == cpu['groups']['all']['available'] == 1469, 'CPU census incomplete')
    require(cpu['groups']['first']['total'] == 720 and cpu['groups']['middle']['total'] == 749, 'CPU first/middle counts differ')
    require(sum(1 for _ in lines(ROOT / 'pointcloud_full/cases.jsonl')) == 1469, 'CPU JSONL row count differs')
    track(ROOT / 'pointcloud_full/cases.jsonl', cpu['files_sha256']['cases.jsonl'])
    require(first['selected_first_steps'] == 720 and three['completed_cases'] == 32, 'formal GPU sample counts differ')
    for model in MODELS:
        track(first['checkpoints'][model], first['checkpoint_sha256'][model])
    require(three['checkpoint_sha256'] == first['checkpoint_sha256']['latest'], 'latest actors differ')
    require(first['cache_sha256'] == three['cache_sha256'] == provenance['cache_index']['sha256'], 'cache receipts differ')
    track(first['cache'], first['cache_sha256'])
    aggregate, ids, first_pairs = defaultdict(Counter), set(), defaultdict(Counter)
    for row in lines(first_dir / 'cases.jsonl'):
        require(row['trajectory_id'] not in ids and set(row['arms']) == set(ARMS), 'first-step identity/arms differ')
        ids.add(row['trajectory_id'])
        for arm, models in row['arms'].items():
            require(set(models) == set(MODELS), 'first-step actors differ')
            for model, value in models.items():
                add(aggregate[f'{model}/{arm}'], value)
        for model in MODELS:
            for left, right in zip(ARMS, ARMS[1:]):
                for metric in ('whole_discrete_exact_frame', 'joint_0_5mm'):
                    a, b = row['arms'][left][model], row['arms'][right][model]
                    values = [(v.get('metrics') or {}).get('tolerance', {}).get('action_parameters_within_tolerance') if metric == 'joint_0_5mm' else v.get(metric) for v in (a, b)]
                    a, b = values
                    key = 'unavailable' if not all(isinstance(v,bool) for v in values) else 'both_correct' if a and b else 'left_only' if a else 'right_only' if b else 'both_wrong'
                    first_pairs[f'{model}/{left}->{right}/{metric}'][key] += 1
    require(ids == {r['trajectory_id'] for r in initial}, 'first-step identities differ from census')
    require(set(first['aggregate']) == {f'{m}/{a}' for m in MODELS for a in ARMS}, 'first-step summary groups incomplete')
    for key, expected in first['aggregate'].items():
        require(all(aggregate[key][k] == v for k, v in expected.items()), f'first-step aggregate differs: {key}')
    cached, cached_ids = defaultdict(Counter), set()
    numeric_rows, numeric_ids = {model:[] for model in MODELS}, []
    for row in lines(first_dir / 'cached_all.jsonl'):
        require(row['row'] not in cached_ids and set(row['models']) == set(MODELS), 'cached row duplicated/actor missing')
        cached_ids.add(row['row'])
        for model, value in row['models'].items():
            add(cached[model], value)
        values = row['models']
        if all((value.get('metrics') or {}).get('tolerance', {}).get('same_support_frame') is True and (value.get('metrics') or {}).get('discrete', {}).get('topology') is True and all(report.finite((value['metrics'].get('physical') or {}).get(key)) and value['metrics']['physical'][key] >= 0 for key in report.ERROR_FIELDS[1:]) for value in values.values()):
            numeric_ids.append(row['row'])
            for model in MODELS:
                numeric_rows[model].append({'metrics':values[model]['metrics']})
    require(cached_ids == set(range(1877)), 'cached census must be all 1877 original rows')
    require(set(first['cached_all']) == set(MODELS), 'cached summary actors incomplete')
    for model, expected in first['cached_all'].items():
        require(all(cached[model][k] == v for k, v in expected.items()), f'cached aggregate differs: {model}')
    cached_numeric = {'selection':'Both old/latest have same_support_frame=true, topology=true, and finite nonnegative profile-max/distance errors on the same original cached row; conditional numeric diagnostic only.', 'rows':numeric_ids, 'paired_cases':len(numeric_ids), 'models':{model:report.parameter_summary(numeric_rows[model]) for model in MODELS}}
    indexed, cases = {}, []
    for entry in three['cases']:
        case = load(entry['case_path']); trajectory = entry['trajectory_id']
        require(trajectory not in indexed and case['trajectory_id'] == trajectory, 'duplicate/mismatched panel identity')
        indexed[trajectory] = {r['arm']: r for r in case['arms']}; cases.append(case)
        require(len(case['arms']) == 3 and set(indexed[trajectory]) == {'A', 'B', 'C'}, 'incomplete panel arm set')
    require(len(indexed) == 32 and len(three['records']) == 96, '32-case/96-arm panel incomplete')
    require(all(indexed[r['trajectory_id']][r['arm']] == r for r in three['records']), 'case and summary records differ')
    panel, panel_audit = load_panel_pointcloud(three)
    by_arm = {arm: report.arm_summary([arms[arm] for arms in indexed.values()]) for arm in report.ARMS}
    common = report.common_bc_modules(indexed)
    replay = [arms['C']['historical_replay'] for arms in indexed.values()]
    require(sum(r.get('sampling_receipt_equal') is True for r in replay) == three['c_replay_sampling_equal'] == 32, 'C input receipt replay differs')
    replay_summary = report.prediction_summary(replay, 32)
    require(replay_summary['complete_discrete_equal']['correct'] == three['c_replay_discrete_equal'], 'C parity aggregate differs')
    frontend = report.prediction_summary([report.predictions(indexed[c['trajectory_id']]['A']['prediction'], c['frontend_parity']['prediction']) for c in cases], 32)
    controls = {}
    for name in report.CONTROL_NAMES:
        values = [c['sampling_controls'][name] for c in cases]
        require(all(v.get('prediction') and v.get('cad_executed') is False for v in values), 'control prediction missing or unexpected CAD')
        controls[name] = {'raw_correct': report.rate([report.discrete(v).get('whole_action_discrete') for v in values], 32), **{f'prediction_vs_{arm}': report.prediction_summary([report.predictions(indexed[c['trajectory_id']][arm]['prediction'], v['prediction']) for c, v in zip(cases, values)], 32) for arm in ('A', 'B')}}
    historical_counts = Counter({k: sum(r.get(k) is True for r in initial) for k in ('inference_completed', 'compiled', 'executed', 'solid_valid', 'strict_success')})
    for row in initial:
        checks = ((row.get('cad') or {}).get('quality') or {}).get('checks') or {}
        missing, practical = checks.get('kernel_metric_available') is False, report.practical(row)
        historical_counts.update(kernel_unavailable=int(missing), valid_kernel_unavailable=int(missing and row.get('solid_valid') is True), only_kernel_failed=int(missing and practical), practical_without_kernel=int(practical))
    require(all(historical_counts[k] == v for k, v in {'inference_completed':720, 'compiled':600, 'executed':552, 'solid_valid':551, 'strict_success':83, 'kernel_unavailable':232, 'valid_kernel_unavailable':183, 'only_kernel_failed':82, 'practical_without_kernel':237}.items()), 'historical first-step counts changed')
    failure = load_failure_analysis(initial, sources)
    kernel_examples = []
    candidates = [r for r in initial if report.practical(r) and r['cad']['quality']['checks']['kernel_metric_available'] is False]
    for row in candidates[:3]:
        case = load(row['case_path']); metric = case['cad']['execution']['metrics']; audit = metric.get('kernel_boolean_validation') or {}
        kernel_examples.append({'trajectory_id':row['trajectory_id'], 'case_path':row['case_path'], 'error':metric.get('kernel_metric_error'), 'input_shapes':audit.get('inputs'), 'attempts':[{'tolerance_mm':a.get('fuzzy_tolerance_mm'), 'error':a.get('error'), 'failed_checks':[k for k,v in a.get('checks',{}).items() if v is False]} for a in audit.get('attempts',[])]})
    old = load(OLD_EVAL)['train']['free']
    require(old['tasks'] == 2051, 'old flow evaluation denominator changed')
    old_rate = old['whole_action_discrete_exact']
    require(round(100 * old_rate, 2) == 98.73, 'historical 98.73% reference changed')
    result = {'schema':'cad_autonomous.observation_gap_experiment.v1', 'status':'COMPLETE', 'checks':{'rows_1469_720_32_1877':True, 'all_formal_inputs_complete':True, 'matmul_precision_high':True, 'weights_unchanged':True, 'final_111_tests_passed':True}, 'firststep':dict(aggregate), 'cached_all':dict(cached), 'historical_firststep':dict(historical_counts), 'threeway':{'by_arm':by_arm, 'B_C_common_metrics_subset':common, 'paired_strict':report.paired_strict(indexed), 'raw_B_C_prediction_parity':report.prediction_summary([report.predictions(a['B']['prediction'], a['C']['prediction']) for a in indexed.values()],32), 'C_replay':replay_summary, 'C_receipts_equal':32, 'frontend_recomputation':frontend, 'controls':controls}, 'old2051_raw_whole_action_rate':old_rate, 'validation':validation, 'excluded_pilots':[str(ROOT / n) for n in ('firststep_full720','threeway_full32')]}
    result.update(firststep_paired_transitions=dict(first_pairs), kernel_unavailable_examples=kernel_examples, cached_common_frame_numeric=cached_numeric, historical_failure_analysis=failure, panel_pointcloud={'summary':panel, 'audit':panel_audit})
    result['checks'].update(panel_pointcloud_complete_and_sha_verified=True, historical_failure_counts_verified=True)
    text = ['# 点云观测差异对照实验', '', '正式结果使用 pointcloud_full、firststep_high_combined720、threeway_high_full32、panel_pointcloud32 的 COMPLETE 产物。old/latest 权重固定，未训练、未执行 RL；GPU 对照均设 matmul=high，与历史 rollout 一致。', '']
    text += [f"正式首步720例由 firststep_high_full720 已完成的前360例与 firststep_high_suffix360 的固定后360例合并。原前缀提供正式结果的一个分片；原计划720的任务在达到分片边界后停止，额外完整尾部 {first['parents']['prefix']['excluded_overlap_tail_count']} 例保留在原目录，不重复计数。合并按原trajectory_number顺序，不按预测对错选样；核对原始receipt与源码SHA，唯一允许的旧源码差异是start/end切片CLI，精确还原补丁保存在合并provenance。", '']
    sampled = first_pairs['latest/T_recomputed->S_GTraw/joint_0_5mm']
    changed = sampled['left_only'] + sampled['right_only']
    text += [f"相同latest模型下，仅独立重采样同一GT的current与goal点云，带结构/frame门控的联合参数≤0.5 mm由 {fraction(aggregate['latest/T_recomputed']['joint_0_5mm'],len(ids))} 变为 {fraction(aggregate['latest/S_GTraw']['joint_0_5mm'],len(ids))}；原对→错{sampled['left_only']}例，原错→对{sampled['right_only']}例，不可比{sampled['unavailable']}例。" + ('该协议下的正确性变化说明模型对点采样敏感。' if changed else '该协议下未观察到联合参数容差正确性的变化。') + '这项干预同时改变当前与目标采样。', '']
    old_numeric, latest_numeric = [cached_numeric['models'][m]['thresholds_mm']['0.5']['joint_numeric'] for m in MODELS]
    text += [f"固定同一{len(cached_ids)}行缓存，old→latest的exact完整离散为 {fraction(cached['old']['whole_discrete_exact_frame'],len(cached_ids))} → {fraction(cached['latest']['whole_discrete_exact_frame'],len(cached_ids))}；带结构/frame门控的joint 0.5 mm为 {fraction(cached['old']['joint_0_5mm'],len(cached_ids))} → {fraction(cached['latest']['joint_0_5mm'],len(cached_ids))}。在两模型均frame匹配、拓扑正确且两项数值齐全的共同{len(numeric_ids)}行中，纯连续数值同时≤0.5 mm为 {fr(old_numeric)} → {fr(latest_numeric)}，latest连续参数达标率{trend(old_numeric['correct'],latest_numeric['correct'])}；这是共同条件子集的数值检验，不等同于完整动作或CAD成功，也不能单独归因于Flow模块。输入不变时存在的模型差异，不能用点采样变化解释。", '']
    dense_first, dense_middle = [cpu['groups'][g]['metrics']['dense.chamfer_mm'] for g in ('first','middle')]
    ab, ac = [panel['groups']['all']['metrics'][f'{pair}.chamfer_normalized'] for pair in ('A_B_16384','A_C_16384')]
    text += [f"历史749个中间步的dense点云CD中位数/p95为{dense_middle['median']:.6g}/{dense_middle['p95']:.6g} mm，720个首步为{dense_first['median']:.6g}/{dense_first['p95']:.6g} mm。不同零件尺度不同，归一化指标见原CPU结果；中间步均值{dense_middle['mean']:.6g} mm受少数极大误差影响。分层32例在同16384点密度下，GT↔自主状态CD的跨case p95为{ac['p95']:.6g}，同一GT重渲染采样基线为{ab['p95']:.6g}（均按固定最终目标尺度归一化）。" + ('该面板提示中间状态存在采样之外的真实几何漂移。' if ac['p95'] > ab['p95'] else '该面板的此项统计未显示超出同GT采样基线的差异。') + '32例按历史结果分层，不能外推总体，也不能相减得到精确曲面误差。', '']
    text += [f"旧{100*old_rate:.2f}%衡量{old['tasks']}行上的raw完整离散标签；历史首步严格CAD为{fraction(historical_counts['strict_success'],len(initial))}，还要求实际执行、有效实体和全部几何检查，二者不能直接相减当作退化幅度。kernel度量缺失{historical_counts['kernel_unavailable']}例，其中{historical_counts['only_kernel_failed']}例仅剩两个kernel检查未通过，几何质量仍未确证，不能自动加进严格成功。", '']
    text += ['## 评分口径与固定输入检查', '', f'旧 98.73% 的来源是 [{OLD_EVAL.name}]({OLD_EVAL}) 的 train.free.whole_action_discrete_exact={old_rate:.9f}，分母2051，约{round(old_rate*2051)}/2051。它使用多正例 pointer，且不含连续 Flow 误差或 CAD 执行；不能直接当成本次1877行或 exact-frame 成绩。', '', 'raw pointer 允许多个支持面正例；exact-frame 要求预测 pointer 与编码 UV 参数的 GT pointer 相等。三路表使用 report_threeway_observation_audit.exact_discrete：pointer 改为精确相等，并将 feature_skeleton、skeleton、whole_action_discrete 与它相与，raw 数据另外保留。joint 0.5 mm 使用原 compare 的结构与 same_support_frame 门控；首步只推理参数，不执行 CAD。', '']
    text += table(['固定原缓存1877行','raw完整离散','exact-frame完整离散','joint 0.5 mm'], [[m]+[fraction(cached[m][k],1877) for k in ('whole_action_discrete','whole_discrete_exact_frame','joint_0_5mm')] for m in MODELS])
    text += ['共同frame/拓扑子集只比较连续误差，不要求离散code相等。profile为活跃参数坐标最大误差，distance为带符号拉伸距离的绝对误差；均为mm，不是CAD曲面距离。完整共同row ID与各档容差结果保存于experiment_checks.json。', '']
    text += table([f'固定缓存共同条件子集 n={len(numeric_ids)}','profile最大误差中位数mm','distance误差中位数mm','纯数值joint≤0.5 mm'], [[m]+[number(cached_numeric['models'][m][key]['median']) for key in report.ERROR_FIELDS[1:]]+[fr(cached_numeric['models'][m]['thresholds_mm']['0.5']['joint_numeric'])] for m in MODELS])
    text += ['## 首步720行、五种输入、两个固定模型', '', 'A=原冻结GT缓存；T=完全相同的原512点/法线重算冻结前端；S=原GT raw中独立重采样current与goal，保留非点张量；D=保存的GT STEP重渲染raw采样，仍保留原非点张量；R=完整重建观测、BRep及remap标签。S同时改变current与goal；D→R同时改变非点信息和GT表示，不能全归因于采样。', '', '所有比例以720次尝试为分母；不可比单独列出。0.5 mm为参数容差，不能等同于严格CAD成功。', '']
    text += table(['模型/输入','动作可比','same_support_frame','exact pointer','exact完整离散','joint 0.5 mm','raw完整离散'], [[f'{m}/{a}',aggregate[f'{m}/{a}']['comparable']]+[fraction(aggregate[f'{m}/{a}'][k],720) for k in ('same_support_frame','pointer_exact_frame','whole_discrete_exact_frame','joint_0_5mm','whole_action_discrete')] for m in MODELS for a in ARMS])
    text += table(['相邻输入干预/指标','均对','仅左对','仅右对','均错','不可比'], [[k]+[v[x] for x in ('both_correct','left_only','right_only','both_wrong','unavailable')] for k,v in first_pairs.items()])
    text += ['![首步五组输入对照](firststep_5arms.png)', '', f"R/latest 与历史首步原预测的离散重放一致 {first['historical_replay_discrete_equal']}/{first['historical_replay_count']}；最大 profile_values 差 {first['historical_replay_max_profile_delta']:.8g}（归一化原始单位，非mm），distance_mm 差 {first['historical_replay_max_distance_delta']:.8g} mm。", '']
    text += ['## CPU点云分布', '', '每条已尝试transition等权；CD为双向最近邻欧氏距离均值的半和，不配准、不逐点编号相减。dense均为16384点；sampled512含有限采样覆盖误差，同GT512基线不能直接相减校正。下表为跨case mean / median / p95，均注明有效n；previous_strict_success仅要求紧邻前一步严格成功。', '']
    cpu_rows = []
    for group in ('all','first','middle','previous_strict_success'):
        for metric in ('dense.chamfer_mm','dense.fscore_0p5mm','sampled512.chamfer_mm','sampling_baseline512.chamfer_mm','autonomous512_to_gt_dense.mean_mm'):
            value = cpu['groups'][group]['metrics'][metric]
            cpu_rows.append([group,metric,value['count']]+[f'{value[k]:.6g}' for k in ('mean','median','p95')])
    text += table(['分组','指标（距离mm）','有效n','均值','中位数','跨case p95'], cpu_rows)
    text += table(['分组','有效n','dense CD normalized中位数','dense CD normalized跨case p95'], [[g,cpu['groups'][g]['metrics']['dense.chamfer_normalized']['count']]+[number(cpu['groups'][g]['metrics']['dense.chamfer_normalized'][k]) for k in ('median','p95')] for g in ('first','middle','previous_strict_success')])
    text += ['全量点云定义、缺失核对及分布见[CPU报告](pointcloud_full/report.md)；下图的各指标使用各自注明的单位。', '', '![全量点云差距分布](pointcloud_full/pointcloud_gap_distributions.png)', '', '[前一步严格成功案例的世界坐标投影](pointcloud_full/previous_strict_success_world_projections.png)', '']
    for name in ('report.md','pointcloud_gap_distributions.png','previous_strict_success_world_projections.png','plot_provenance.json','audit_checks.json'):
        track(ROOT / 'pointcloud_full' / name)
    text += ['## 分层32例的同密度点云采样基线', '', '此处A=原GT当前raw，B=同一GT当前STEP重渲染raw，C=保存的自主当前raw；A/B/C均16384点。A↔B给出同GT、同点密度的重渲染采样对照，A↔C与B↔C还含当前几何状态差异。B512↔C512复用相同原协议index；最近邻距离不假设同index代表对应表面点。', '', '下表全部为normalized Chamfer（mm除以固定最终目标尺度），列中p95是逐case CD的跨case p95，不是点级NN p95。前步strict按面板选择中的首步结果分组。该面板按历史结果分层，不能推断总体比例，也不能将A↔B从A↔C/B↔C直接相减校正。', '']
    panel_rows = []
    for group in ('all','previous_first_strict_true','previous_first_strict_false','previous_first_strict_unknown'):
        value = panel['groups'][group]
        panel_rows.append([group,f"{value['total']}/{value['available']}/{value['missing']}"]+[(' / '.join(number(value['metrics'][metric][key]) for key in ('median','p95')) if value['available'] else 'NA') for metric in ('A_B_16384.chamfer_normalized','A_C_16384.chamfer_normalized','B_C_16384.chamfer_normalized','B_C_512.chamfer_normalized')])
    text += table(['分组','全部/可比/缺失','同GT A↔B median / p95','GT↔自主 A↔C','重渲染GT↔自主 B↔C','B512↔C512'], panel_rows)
    text += [f"面板点云审计{panel_audit['check_count']}项全部通过；输出及原始输入SHA已核验。毫米指标、F-score、单向512→dense距离和分层详情见[补充报告](panel_pointcloud32/report.md)与[summary.json](panel_pointcloud32/summary.json)。其32例不另加进五臂参数或三路CAD分母。", '']
    text += ['## 分层第二步32例：A缓存、B重建GT、C历史自主状态', '', '三臂相同latest权重。B/C共用goal采样与归一化，C复用保存的自主STEP、surface、BRep及原协议；面板按历史失败类型分层，不代表总体成功率。先按各臂可比标签报告，再在B/C共同可比子集比较。局部实体编号/UV改变时，标签错误须结合物理支持面与CAD结果解释。', '']
    text += table(['臂','动作可比','有效实体','严格CAD','exact完整离散','raw完整离散','joint 0.5 mm'], [[a,by_arm[a]['metrics_comparable'],fr(by_arm[a]['solid_valid']),fr(by_arm[a]['strict']),fr(by_arm[a]['modules']['whole_action_discrete']),fr(by_arm[a]['modules_raw']['whole_action_discrete']),fr(by_arm[a]['original_compare_tolerance'].get('action_parameters_within_tolerance', report.rate([],32)))] for a in report.ARMS])
    text += table([f"B/C共同可比子集 n={common['paired_cases']}",'B正确','C正确','均对','仅B对','仅C对','均错'], [[k,fr(v['B']),fr(v['C'])]+[v['counts'][x] for x in ('both_correct','B_only_correct','C_only_correct','both_wrong')] for k,v in common['modules'].items()])
    raw_pair = result['threeway']['raw_B_C_prediction_parity']
    text += [f"原位raw预测不做编号/几何重写：B/C完整离散token相等 {fr(raw_pair['complete_discrete_equal'])}；逐字段相等计数及连续原值差保存于 experiment_checks.json，双方评分都错不表示预测相同。", '', f"A缓存与相同原512点前端重算的完整离散预测一致 {fr(frontend['complete_discrete_equal'])}。特征差及原始logits保存在每例case.json。", '']
    text += table(['B输入采样控制','raw完整离散正确','原预测与A完全离散相等','原预测与B完全离散相等'], [[n,fr(v['raw_correct']),fr(v['prediction_vs_A']['complete_discrete_equal']),fr(v['prediction_vs_B']['complete_discrete_equal'])] for n,v in controls.items()])
    text += ['两个控制分别换回原goal采样、原current+goal采样；均保存原prediction和logits，均未执行CAD，不计为CAD成功。', '', f"C与历史第二步完整离散预测一致 {fr(replay_summary['complete_discrete_equal'])}，sampling receipt精确一致32/32。", '']
    text += table(['C连续重放字段','最大绝对差','单位'], [[k,v['max'],'归一化原始单位（非mm）' if k=='profile_values' else 'mm'] for k,v in replay_summary['continuous_max_abs_delta'].items() if k in ('profile_values','distance_mm')])
    text += ['## 原首步严格CAD指标的边界', '', '原720例：推理720、编译600、执行552、有效实体551、严格成功83（11.53%）。kernel metric unavailable共232，其中有效实体183；82例除两个kernel检查外全部通过。去掉kernel_metric_available与kernel_symmetric_difference_rel_change后的237/720（32.92%）仅为诊断：83严格成功 + 72已测得但差异超阈值 + 82度量未确证，不能替换严格标准。', '', '缺度量不等于实体生成失败，也不能自动算成功。已抽读case出现 no_valid_conserving_boolean_within_fixed_tolerance_budget：布尔计算无有效且守恒结果；输入有效不保证交并差测量有效。raw direct数值未经审计不可采信。尚不能确定具体由内核、几何退化或验收包装实现引起。', '']
    pipeline = failure['pipeline_mutually_exclusive']
    text += [f"同一历史首步{failure['denominator']}例中，raw完整离散{failure['counts']['raw_whole_discrete']}例，原compare带结构/frame门控的动作参数≤0.5 mm为{failure['counts']['action_parameters_0p5mm']}例。它们不构成单调漏斗：raw与strict交集{failure['cross_tables']['raw_vs_strict']['both_true']}例，strict但raw未通过{failure['cross_tables']['raw_vs_strict']['a_false_b_true']}例，动作参数门控与strict交集{failure['cross_tables']['action_parameters_vs_strict']['both_true']}例。执行链自身的互斥分层为：未编译{pipeline['not_compiled']} + 编译但未执行{pipeline['compiled_not_executed']} + 执行但实体无效{pipeline['executed_invalid_solid']} + 实体有效但未strict{pipeline['valid_solid_not_strict']} + strict{pipeline['strict_success']} = {sum(pipeline.values())}。已与原历史summary逐项核对；详见[firststep_failure_analysis.json](firststep_failure_analysis.json)。", '']
    text += ['严格kernel差异阈值仍为0.35，分母是 max(abs(Vtarget−Vcurrent), 1e−6×max(Vtarget,1), 1e−9)，不是整个目标体积；其余原阈值未改。以下是缺度量但其他检查通过的原case证据；每档尝试失败项保存在experiment_checks.json。', '']
    text += table(['原case JSON','kernel metric error'], [[f"[{v['trajectory_id']}]({v['case_path']})",v['error']] for v in kernel_examples])
    text += ['## 范围、保留试跑与验证', '', '结论限于seen parts、单个autonomous_eval seed=20261016；32例为分层诊断样本。首步重采样每例只复用一个协议，未估计多seed分布；S同时改变current/goal，D→R含BRep重建及标签remap。缓存固定输入的模型差异说明采样不能解释全部退化；具体效应以表中配对计数为准。', '', '此前默认highest的中断pilot保留在 [firststep_full720](firststep_full720/) 与 [threeway_full32](threeway_full32/)，不纳入上述正式high结果；所有smoke/preflight亦不混入。', '', f"验证cwd：`{validation['cwd']}`。最终相关测试111项通过，实际命令与结果如下；收据为 [{args.validation_json.name}]({args.validation_json})。", '']
    text += table(['实际命令','exit','结果'], [[f"`{c['command']}`",c['exit_code'],c['result']] for c in validation['commands']])
    text += ['CPU原始执行argv：`' + shlex.join([provenance['python'], *provenance['command']]) + '`。', '', '## JSON来源与SHA256清单', '']
    track(Path(__file__)); track(Path(report.__file__))
    for model in MODELS:
        track(first['checkpoints'][model], first['checkpoint_sha256'][model])
    for path, value in list(MANIFEST.items()):
        track(path, value['sha256'])
    text += table(['输入/代码文件','SHA256'], [[f'[{Path(p).name}]({p})',v['sha256']] for p,v in MANIFEST.items()])
    png, markdown = plot(aggregate), ('\n'.join(text) + '\n').encode('utf-8')
    result['sha256_manifest'] = MANIFEST
    result['output_sha256'] = {outputs[0].name:hashlib.sha256(markdown).hexdigest(), outputs[2].name:hashlib.sha256(png).hexdigest()}
    result['all_checks_passed'] = all(result['checks'].values())
    payload = (json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
    for path, data in zip(outputs, (markdown,payload,png)):
        with path.open('xb') as stream:
            stream.write(data)
    print(json.dumps({'status':'COMPLETE','outputs':[str(p) for p in outputs]},ensure_ascii=False))


if __name__ == '__main__':
    main()
