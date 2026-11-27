#!/usr/bin/env python3
"""Paired cached-GT / reobserved-GT / reobserved-prediction diagnostic (<=32)."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.run_multistep_closed_loop import (
    DEFAULT_BUILDER, DEFAULT_FREECAD, batch_features, batch_targets,
    build_pointercad_asset, load_actor, load_frontend, remap_rollout_target,
    render_surface, task_metrics,
)
from minimal_cad.cad_validation import execute_prediction
from minimal_cad.data import DEFAULT_CONFIG, frozen_features
from minimal_cad.debug_report import compare, json_value
from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.probe_inputs import rebuild_rollout_observation
from minimal_cad.sharded_cache import SHARD_SCHEMA
from minimal_cad.threeway import select_panel, summarize
from tools.prepare_autonomous_cache import REMOVED_FEATURES

RUNS = Path('/data1/LFM_data/cad_vla_flow_runs')
NATIVE = RUNS / 'cad_autonomous_fusion360_native_multistep_all_20261006_v1'


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=RUNS / 'cad_autonomous_fusion360_stage3_dagger_i01_train_full2051_20261013_v2/final.pt')
    p.add_argument('--cache', type=Path, default=NATIVE / 'cache_sharded_aligned_zero2cad31_v1/cache_index.json')
    p.add_argument('--prepared-dir', type=Path, default=NATIVE / 'rollout_templates_full_v1')
    p.add_argument('--historical-summary', type=Path, default=RUNS / 'cad_autonomous_fusion360_stage3_dagger_i01_eval_autonomous_full720_20261013_v1/summary.json')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--limit', type=int, default=4)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--freecad-cmd', default=DEFAULT_FREECAD)
    p.add_argument('--pointercad-builder', type=Path, default=DEFAULT_BUILDER)
    args = p.parse_args()
    if not 1 <= args.limit <= 32:
        p.error('--limit must be in [1,32]; no full-data default')
    if args.output_dir.exists():
        p.error('output directory exists; refusing overwrite')
    return args


def selected_rows(index_path, index, indices):
    """Hash only touched shards and mmap only explicitly selected train rows."""
    if not 1 <= len(indices) <= 32 or any(i < 0 for i in indices):
        raise ValueError('only 1..32 explicit nonnegative training rows may be loaded')
    positions, cursor = {}, 0
    for descriptor in index['splits']['train']['shards']:
        hits = [i for i in indices if cursor <= i < cursor + descriptor['rows']]
        if hits:
            path = Path(descriptor['path'])
            if not path.is_absolute():
                path = index_path.parent / path
            if path.stat().st_size != descriptor['size_bytes'] or digest(path) != descriptor['sha256']:
                raise ValueError(f'shard provenance mismatch: {path}')
            payload = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
            if payload.get('schema') != SHARD_SCHEMA:
                raise ValueError('unexpected shard schema')
            for i in hits:
                positions[i] = payload['rows'][i - cursor]
        cursor += descriptor['rows']
    if set(positions) != set(indices):
        raise ValueError('selected train rows are missing')
    return positions


def differences(left, right):
    result = {}
    for key in sorted(set(left) | set(right)):
        a, b = left.get(key), right.get(key)
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            result[key] = {'both_present': a is not None and b is not None}
            continue
        same_shape = a.shape == b.shape
        value = {'shape_a': list(a.shape), 'shape_b': list(b.shape),
                 'equal': same_shape and torch.equal(a, b)}
        if same_shape and a.numel():
            delta = a.double() - b.double()
            value.update(max_abs=float(delta.abs().max()), mean_abs=float(delta.abs().mean()))
            if a.is_floating_point():
                value['relative_l2'] = float(delta.norm() / a.double().norm().clamp_min(1e-12))
            else:
                value['changed'] = int((a != b).sum())
        result[key] = value
    return result


def observation_stats(item):
    return {key: {'shape': list(value.shape), 'dtype': str(value.dtype),
                  **({'true': int(value.sum())} if value.dtype == torch.bool else {})}
            for key, value in item.items() if isinstance(value, torch.Tensor)}


def frontend_features(frontend, observation, row, device):
    values = frozen_features(frontend, observation, device)
    for key in REMOVED_FEATURES:
        values.pop(key, None)
    for key in ('language_token_ids', 'language_token_mask'):
        values[key] = row['features'][key].clone()
    return values


def support_diagnostic(metadata, pointer, reference):
    """Compare physical planes, independent of observation-local integer ids."""
    planes = metadata.get('candidate_planes') or []
    if not 0 <= pointer < len(planes) or planes[pointer] is None:
        return {'available': False, 'reason': 'predicted_entity_has_no_support_plane'}
    plane = planes[pointer]
    normal = np.asarray(plane['normal'], dtype=np.float64)
    gt = reference['profile_schema_json']['profiles'][0]['plane']
    other = np.asarray(gt['normal'], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    other /= np.linalg.norm(other)
    offset = abs(float(np.dot(np.asarray(plane['origin']) - np.asarray(gt['origin']), other)))
    cosine = float(np.dot(normal, other))
    return {'available': True, 'plane_offset_mm': offset,
            'normal_abs_cosine': abs(cosine), 'normal_same_orientation': cosine > 0,
            'same_infinite_plane_0_001mm': offset <= .001 and 1 - abs(cosine) <= 1e-6,
            'predicted_plane': plane, 'gt_plane': gt}


def infer(model, values, device):
    features = batch_features(values, device)
    free = model(features)
    final = model.sample_flow(free)
    prediction = {key: json_value(value[0]) for key, value in final.items()}
    return features, free, final, prediction


def run_arm(arm, model, values, metadata, row, observation, spec, device, directory, freecad):
    directory.mkdir()
    start = time.monotonic()
    features, free, final, prediction = infer(model, values, device)
    # All GT remapping occurs after autonomous inference; it never selects actions.
    target, remap_error = row['targets'], None
    if arm != 'A':
        try:
            target = remap_rollout_target(observation, metadata, row, spec)
        except (ValueError, IndexError, KeyError) as error:
            target, remap_error = None, f'{type(error).__name__}: {error}'
    measured = (task_metrics(compare(free, final, batch_targets(target, device), features['scale'], spec))
                if target is not None else None)
    cad = execute_prediction({'metadata': metadata,
        'features': {'pointer_mask': values['pointer_mask']}}, prediction, directory / 'cad',
        {'spec': spec, 'cad_validation': {'freecad_cmd': freecad}})
    execution = cad.get('execution') or {}
    record = {'arm': arm, 'metrics': measured, 'metric_target_available': target is not None,
        'metric_target_error': remap_error, 'prediction': prediction,
        'gt': json_value(target) if target is not None else None,
        'predicted_operation': int(prediction['operation']), 'gt_operation': int(row['targets']['operation']),
        'operation_correct': int(prediction['operation']) == int(row['targets']['operation']),
        'support': support_diagnostic(metadata, int(prediction['pointer']), row['metadata']),
        'inference_completed': True, 'executed': bool(execution.get('executed')),
        'solid_valid': bool(execution.get('solid_valid')), 'strict_success': bool(cad.get('success')),
        'cad': cad, 'current_step': metadata['current_step'], 'target_step': metadata['target_step'],
        'elapsed_seconds': time.monotonic() - start}
    atomic_json(directory / 'result.json', record)
    return record


def failed_arm(arm, error, directory):
    directory.mkdir(exist_ok=True)
    record = {'arm': arm, 'metrics': None, 'metric_target_available': False,
        'metric_target_error': None, 'prediction': None, 'inference_completed': False,
        'executed': False, 'solid_valid': False, 'strict_success': False, 'cad': None,
        'error': f'{type(error).__name__}: {error}'}
    atomic_json(directory / 'result.json', record)
    return record


def sampling_controls(model, frontend, observation, template, metadata, row, spec, device):
    """Module-only input interventions; never credited as autonomous CAD success."""
    target = remap_rollout_target(observation, metadata, row, spec)
    result = {}
    for name, keys in [('B_original_goal_sample', ('goal_points', 'goal_normals')),
                       ('B_original_both_point_samples', ('current_points', 'current_normals', 'goal_points', 'goal_normals'))]:
        modified = dict(observation)
        for key in keys:
            modified[key] = template[key].clone()
        values = frontend_features(frontend, modified, row, device)
        features, free, final, _ = infer(model, values, device)
        result[name] = {'diagnostic_only': True, 'cad_executed': False,
            'intervention': list(keys),
            'metrics': task_metrics(compare(free, final, batch_targets(target, device), features['scale'], spec))}
    return result


def markdown(result):
    lines = ['# 多步三路配对诊断', '',
        '同一第二步任务、checkpoint、最终目标、语言和解码配置。A=原缓存GT，B=GT STEP重新观测，C=第一步真实预测STEP重新观测。',
        '该面板按历史成功/失败类型分层抽取，只用于诊断，不代表全部轨迹成功率。', '',
        '|指标|A 缓存GT|B 重建GT|C 预测状态|', '|---|---:|---:|---:|']
    arms = result['aggregate']['by_arm']
    for key, label in [('attempted','案例'), ('metrics_comparable','GT可重映射'),
                       ('solid_valid','有效实体'), ('strict','严格通过'), ('practical','除核差异外其余检查通过')]:
        lines.append('|'+label+'|'+'|'.join(str(arms[a][key]) for a in 'ABC')+'|')
    for key, label in [('operation','Operation'), ('pointer','Pointer（精确局部frame）'),
                       ('topology','Topology'), ('profile_codes_with_topology','Profile FSQ'),
                       ('distance_code','Distance FSQ'), ('whole_action_discrete','完整离散动作')]:
        vals = [arms[a]['discrete'][key] for a in 'ABC']
        lines.append('|'+label+'|'+'|'.join(f"{v['correct']}/{v['denominator']}" for v in vals)+'|')
    lines += ['', '严格标准和执行器保持原样；支持面无法重映射不自动记作CAD执行失败。',
        '逐案例的输入差异、缓存重算校验、物理支持平面和CAD拒绝原因见case.json。', '']
    return '\n'.join(lines)


def main():
    args = arguments()
    historical = json.loads(args.historical_summary.read_text())
    index = json.loads(args.cache.read_text())
    panel = select_panel(historical, args.limit)
    if len(panel) != args.limit:
        raise ValueError('insufficient paired cases')
    if historical.get('gt_state_feedback_used'):
        raise ValueError('historical first predictions must be autonomous')
    checkpoint_hash = digest(args.checkpoint)
    if checkpoint_hash != historical['checkpoint_sha256']:
        raise ValueError('historical first predictions used a different checkpoint')
    rows = selected_rows(args.cache, index, {int(p['second']['row']) for p in panel})
    for pair in panel:
        row_index = int(pair['second']['row'])
        row = rows[row_index]
        if row['metadata']['source_sample_id'] != pair['second']['source_sample_id']:
            raise ValueError('historical and cache row identities differ')
        for key in ('current_step', 'target_step', 'goal_step', 'goal_point_path'):
            if not Path(row['metadata'][key]).is_file():
                raise FileNotFoundError(row['metadata'][key])
        first = json.loads(Path(pair['first']['case_path']).read_text())
        output = Path(first['cad']['execution']['output_step'])
        if not output.is_file() or str(output) != pair['second']['current_step']:
            raise ValueError('historical first output is not the second observation state')
        pair['predicted_current_step'] = str(output)
        pair['predicted_current_step_sha256'] = digest(output)
        template = args.prepared_dir / 'rows' / f'{row_index:04d}.pt'
        if not template.is_file():
            raise FileNotFoundError(template)
    args.output_dir.mkdir(parents=True)
    atomic_json(args.output_dir / 'selection.json', {'train_budget': len(panel), 'val_budget': 0,
        'checkpoint_sha256': checkpoint_hash, 'cases': panel})
    if args.preflight_only:
        print(json.dumps({'status': 'PREFLIGHT_PASSED', 'paired_cases': len(panel), 'val': 0}), flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run in the server GPU namespace')
    torch.set_num_threads(4)
    torch.manual_seed(20261015)
    device = torch.device('cuda:0')
    model, _ = load_actor(args.checkpoint, index['spec'], device)
    frontend, receipt = load_frontend(device)
    for key in ('checkpoint_sha256', 'sonata_checkpoint_sha256', 'model_config', 'variant',
                'frontend_frozen', 'optimizer_loaded', 'loaded_tensors', 'source_step', 'parent_data_contract'):
        if receipt.get(key) != index['initialization'].get(key) or receipt.get(key) != historical['frontend_receipt'].get(key):
            raise ValueError(f'frozen frontend identity mismatch: {key}')
    admission = Path(json.loads(DEFAULT_CONFIG.read_text())['data']['canonical_dataset_admission'])
    provenance = {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': checkpoint_hash,
        'cache': str(args.cache), 'cache_sha256': digest(args.cache),
        'historical_summary': str(args.historical_summary), 'frontend_receipt': receipt,
        'sources': source_hashes(ROOT), 'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'train_budget': len(panel), 'val_budget': 0, 'weights_updated': False,
        'target_reranking_used': False, 'selection': 'stratified_diagnostic_not_population_estimate',
        'historical_census': {
            'first_steps': sum(s['position'] == 0 for s in historical['steps']),
            'first_without_valid_solid_C_unavailable': sum(s['position'] == 0 and not s['solid_valid'] for s in historical['steps'])}}
    atomic_json(args.output_dir / 'provenance.json', provenance)
    records, cases = [], []
    with torch.inference_mode():
        for number, pair in enumerate(panel):
            trajectory = pair['trajectory_id']
            row_index = int(pair['second']['row'])
            row = rows[row_index]
            template = torch.load(args.prepared_dir / 'rows' / f'{row_index:04d}.pt',
                                  map_location='cpu', weights_only=False)
            if template['metadata']['source_sample_id'] != row['metadata']['source_sample_id']:
                raise ValueError('prepared observation template and cache sample identities differ')
            directory = args.output_dir / trajectory
            directory.mkdir()
            print(f'CASE {number+1}/{len(panel)} {trajectory} row={row_index}', flush=True)
            cached = {k: v.clone() for k, v in row['features'].items() if k not in REMOVED_FEATURES}
            recalculated = frontend_features(frontend, template['observation'], row, device)
            parity_features, parity_free, parity_final, parity_prediction = infer(model, recalculated, device)
            parity = {'feature_differences': differences(cached, recalculated),
                'metrics': task_metrics(compare(parity_free, parity_final,
                    batch_targets(row['targets'], device), parity_features['scale'], index['spec'])),
                'prediction': parity_prediction}
            # Quantify frontend numerical jitter on the first control, without new geometry.
            if number == 0:
                repeat = frontend_features(frontend, template['observation'], row, device)
                parity['repeat_differences'] = differences(recalculated, repeat)
            local = []
            try:
                a = run_arm('A', model, cached, copy.deepcopy(row['metadata']), row,
                            template['observation'], index['spec'], device, directory / 'A', args.freecad_cmd)
            except (OSError, ValueError, TypeError, IndexError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
                a = failed_arm('A', error, directory / 'A')
            a.update(trajectory_id=trajectory, row=row_index)
            local.append(a)
            observations, feature_sets, auxiliary = {}, {}, {}
            for arm, step in [('B', Path(row['metadata']['current_step'])),
                              ('C', Path(pair['predicted_current_step']))]:
                work = directory / f'{arm}_observation'
                work.mkdir()
                sample_id = f'closed_loop_{trajectory}_step_01'
                surface = work / 'current.surface.npz'
                try:
                    render_surface(step, surface, sample_id, work / 'surface_worker', freecad_cmd=args.freecad_cmd)
                    brep = build_pointercad_asset(args, step, work, sample_id, admission)
                    observation, metadata = rebuild_rollout_observation(template['observation'], row['metadata'],
                        surface, step, brep, rollout_sample_id=sample_id)
                    metadata['closed_loop_observation_contract']['current_state_source'] = (
                        'GT_current_STEP_diagnostic_control' if arm == 'B' else 'historical_autonomous_first_prediction')
                    values = frontend_features(frontend, observation, row, device)
                    observations[arm], feature_sets[arm] = observation, values
                    record = run_arm(arm, model, values, metadata, row, observation, index['spec'],
                                     device, directory / arm, args.freecad_cmd)
                    record.update(observation_stats=observation_stats(observation),
                        observation_proof=metadata['closed_loop_observation_contract'])
                    if arm == 'B':
                        try:
                            auxiliary = sampling_controls(model, frontend, observation, template['observation'],
                                metadata, row, index['spec'], device)
                        except (ValueError, IndexError, KeyError) as error:
                            auxiliary = {'error': f'{type(error).__name__}: {error}'}
                except (OSError, ValueError, TypeError, IndexError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
                    record = failed_arm(arm, error, directory / arm)
                record.update(trajectory_id=trajectory, row=row_index)
                local.append(record)
                atomic_json(directory / arm / 'result.json', record)
                print(f"  {arm}: op={record.get('predicted_operation')} solid={record['solid_valid']} strict={record['strict_success']} comparable={record['metric_target_available']}", flush=True)
            case = {'trajectory_id': trajectory, 'row': row_index, 'stratum': pair['stratum'],
                'arms': local, 'frontend_parity': parity, 'sampling_controls': auxiliary,
                'observation_A_B': differences(template['observation'], observations['B']) if 'B' in observations else {},
                'observation_B_C': differences(observations['B'], observations['C']) if len(observations) == 2 else {},
                'features_A_B': differences(cached, feature_sets['B']) if 'B' in feature_sets else {},
                'features_B_C': differences(feature_sets['B'], feature_sets['C']) if len(feature_sets) == 2 else {}}
            # B/C must have exactly identical goal tensors and normalization.
            for key in ('goal_points', 'goal_normals', 'normalization_center', 'normalization_scale'):
                if len(observations) == 2 and not torch.equal(observations['B'][key], observations['C'][key]):
                    raise ValueError(f'B/C confound: {key} changed')
            atomic_json(directory / 'case.json', case)
            cases.append({'trajectory_id': trajectory, 'case_path': str(directory / 'case.json')})
            records.extend(local)
            result = {'status': 'RUNNING', **provenance, 'aggregate': summarize(records),
                      'records': records, 'cases': cases, 'completed_cases': number+1}
            atomic_json(args.output_dir / 'summary.json', result)
    if digest(args.checkpoint) != checkpoint_hash:
        raise ValueError('checkpoint changed during audit')
    result['status'] = 'COMPLETE'
    atomic_json(args.output_dir / 'summary.json', result)
    (args.output_dir / 'REPORT.md').write_text(markdown(result), encoding='utf-8')
    print(json.dumps({'status': 'COMPLETE', 'output': str(args.output_dir),
        'arms': {a: {k: v for k, v in s.items() if k in ('attempted', 'solid_valid', 'strict', 'practical', 'metrics_comparable')}
                 for a, s in result['aggregate']['by_arm'].items()}}), flush=True)


if __name__ == '__main__':
    main()
