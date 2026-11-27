#!/usr/bin/env python3
"""Replay first steps with paired input interventions and unchanged actors."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.multiview import sample_multiview_indices
from minimal_cad.probe_inputs import _surface, rebuild_rollout_observation
from minimal_cad.sharded_cache import ShardedRows
from tools.run_multistep_closed_loop import batch_targets, load_actor, load_frontend, remap_rollout_target, task_metrics
from tools.run_threeway_observation_audit import differences, frontend_features, infer

RUN = Path('/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fiveview_dagger3_dualgpu_20261016_v1')
DISCRETE = ('operation', 'pointer', 'extent', 'direction', 'distance_code', 'profile_count',
            'loop_count', 'loop_is_outer', 'curve_count', 'curve_type', 'curve_normal_sign',
            'profile_codes', 'profile_active_mask')


def first_steps(summaries):
    steps = [s for summary in summaries for s in summary['steps'] if s['position'] == 0]
    identities = [(s['trajectory_id'], s['view_id']) for s in steps]
    if len(identities) != len(set(identities)):
        raise ValueError('duplicate first-step identities')
    return sorted(steps, key=lambda s: s['trajectory_number'])


def saved_brep(directory):
    index = json.loads((directory / 'pointercad/pointercad_brep_index.json').read_text())
    entries = list(index['entries'].values())
    if len(entries) != 1:
        raise ValueError('expected exactly one saved BRep entry')
    path = directory / 'pointercad' / entries[0]['path']
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def resample_points(template, current, goal, protocol):
    """Change only point/normal inputs; preserve every BRep and frame tensor."""
    ci, gi, receipt = sample_multiview_indices(len(current['points']), len(goal['points']), 512, protocol)
    result = dict(template)
    center = template['normalization_center'].numpy()
    scale = float(template['normalization_scale'])
    for name, surface, indices in [('current', current, ci), ('goal', goal, gi)]:
        result[name + '_points'] = torch.from_numpy(
            ((surface['points'][indices] - center[None, :]) / scale).astype(np.float32))
        result[name + '_normals'] = torch.from_numpy(surface['normals'][indices].astype(np.float32))
    return result, receipt


def measured(model, values, target, spec, device):
    from minimal_cad.debug_report import compare
    features, free, final, prediction = infer(model, values, device)
    metrics = task_metrics(compare(free, final, batch_targets(target, device), features['scale'], spec)) if target is not None else None
    exact = None
    if target is not None:
        exact = prediction['pointer'] == int(target['pointer'])
    return {'prediction': prediction, 'metrics': metrics, 'pointer_exact_frame': exact,
            'whole_discrete_exact_frame': (bool(metrics['discrete']['whole_action_discrete']) and exact)
            if metrics is not None else None}


def prediction_parity(left, right):
    equal = all(left.get(k) == right.get(k) for k in DISCRETE)
    deltas = {}
    for key in ('profile_values', 'distance_mm'):
        a, b = np.asarray(left[key], dtype=float), np.asarray(right[key], dtype=float)
        deltas[key] = float(np.abs(a-b).max()) if a.size else 0.0
    return {'discrete_equal': equal, 'continuous_max_abs': deltas}


def aggregate(records):
    grouped = {}
    for record in records:
        for arm, models in record['arms'].items():
            for name, value in models.items():
                key = f'{name}/{arm}'
                acc = grouped.setdefault(key, Counter())
                acc['attempted'] += 1
                metrics = value.get('metrics')
                if metrics is None:
                    continue
                acc['comparable'] += 1
                for field, correct in metrics['discrete'].items():
                    acc[field] += int(correct)
                acc['whole_discrete_exact_frame'] += int(value['whole_discrete_exact_frame'])
                acc['joint_0_5mm'] += int(metrics['tolerance']['action_parameters_within_tolerance'])
    return {key: dict(value) for key, value in grouped.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=4, help='0 means all 720 first steps')
    parser.add_argument('--start-index', type=int, default=0, help='inclusive offset in sorted first-step census')
    parser.add_argument('--end-index', type=int, default=0, help='exclusive offset; 0 means end of census')
    parser.add_argument('--cached-all', action='store_true', help='also compare both actors on all 1877 original cached rows')
    parser.add_argument('--matmul-precision', choices=('high','highest'), default='high',
                        help='high matches training and the historical autonomous rollout')
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.output_dir.exists() or args.limit < 0:
        parser.error('output must be new, limit must be nonnegative')
    config = json.loads((args.run_dir / 'config.json').read_text())['arguments']
    summaries = [json.loads((args.run_dir / f'round03_autonomous_gpu{i}/summary.json').read_text()) for i in (0,1)]
    selected = first_steps(summaries)
    if len(selected) != 720:
        raise ValueError('expected complete 720 first-step census')
    if args.limit:
        selected = selected[:args.limit]
    if args.start_index < 0 or args.end_index < 0 or (args.end_index and args.end_index <= args.start_index):
        parser.error('invalid first-step slice')
    selected = selected[args.start_index:args.end_index or None]
    if not selected:
        parser.error('empty first-step slice')
    cache_path = Path(config['cache'])
    index = json.loads(cache_path.read_text())
    prepared = Path(config['prepared_dir'])
    checkpoints = {'old': Path(config['checkpoint']), 'latest': Path(summaries[0]['checkpoint'])}
    hashes = {name: digest(path) for name, path in checkpoints.items()}
    if any(s['checkpoint_sha256'] != hashes['latest'] for s in summaries):
        raise ValueError('historical checkpoint differs')
    for step in selected:
        directory = Path(step['case_path']).parent
        for path in [directory/'current.surface.npz', saved_brep(directory), prepared/'rows'/f"{step['row']:04d}.pt"]:
            if not path.is_file():
                raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True)
    provenance = {'schema': 'cad_autonomous.firststep_input_audit.v1', 'status': 'PREFLIGHT_PASSED',
                  'run_dir': str(args.run_dir), 'checkpoints': {k: str(v) for k,v in checkpoints.items()},
                  'checkpoint_sha256': hashes, 'cache': str(cache_path), 'cache_sha256': digest(cache_path),
                  'selected_first_steps': len(selected), 'sources': source_hashes(ROOT),
                  'firststep_slice': [args.start_index, args.end_index or 720],
                  'weights_updated': False, 'teacher_inputs_used': False, 'cad_executed': False,
                  'float32_matmul_precision': args.matmul_precision,
                  'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
                  'arm_definitions': {'A_cached': 'original frozen GT cache',
                  'T_recomputed': 'original 512-point template recomputed through frozen frontend',
                  'S_GTraw': 'independently resample original GT raw populations; preserve template BRep',
                  'D_renderedraw': 'use saved rerendered GT raw population and eval samples; preserve template BRep',
                  'R_reobserved': 'full saved initial-state observation rebuilt with original eval protocol'}}
    atomic_json(args.output_dir/'provenance.json', provenance)
    if args.preflight_only:
        print(json.dumps({'status':'PREFLIGHT_PASSED','selected':len(selected),'output':str(args.output_dir)}), flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: requires server GPU namespace')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision(args.matmul_precision)
    torch.manual_seed(20261018)
    device = torch.device('cuda:0')
    rows = ShardedRows(cache_path, index['splits']['train']['shards'])
    models = {name: load_actor(path, index['spec'], device)[0] for name, path in checkpoints.items()}
    frontend, receipt = load_frontend(device)
    for key in ('checkpoint_sha256','sonata_checkpoint_sha256','model_config'):
        if receipt[key] != summaries[0]['frontend_receipt'][key]:
            raise ValueError(f'frontend mismatch: {key}')
    records = []
    started = time.monotonic()
    with torch.inference_mode(), (args.output_dir/'cases.jsonl').open('x') as stream:
        for n, step in enumerate(selected):
            row = rows[int(step['row'])]
            if row['metadata']['source_sample_id'] != step['source_sample_id']:
                raise ValueError('row identity mismatch')
            template = torch.load(prepared/'rows'/f"{step['row']:04d}.pt", map_location='cpu', weights_only=False)
            original = template['observation']
            directory = Path(step['case_path']).parent
            history = json.loads(Path(step['case_path']).read_text())
            goal = _surface(Path(row['metadata']['goal_point_path']))
            gt_raw = _surface(Path(row['metadata']['current_point_path']))
            rendered_raw = _surface(directory/'current.surface.npz')
            sampled, sample_receipt = resample_points(original, gt_raw, goal, step['sampling_protocol'])
            rendered, _ = resample_points(original, rendered_raw, goal, step['sampling_protocol'])
            rebuilt, metadata = rebuild_rollout_observation(original, row['metadata'],
                directory/'current.surface.npz', step['current_step'], saved_brep(directory),
                rollout_sample_id=f"firststep_audit_{step['trajectory_id']}", sampling_protocol=step['sampling_protocol'])
            if metadata['multiview_sampling'] != step['sampling_receipt']:
                raise ValueError('sampling replay receipt differs')
            try:
                remapped = remap_rollout_target(rebuilt, metadata, row, index['spec'])
                remap_error = None
            except (ValueError, IndexError, KeyError) as error:
                remapped, remap_error = None, str(error)
            arms = {}
            feature_stats = {}
            cached = row['features']
            for arm, observation in [('A_cached',None),('T_recomputed',original),('S_GTraw',sampled),
                                     ('D_renderedraw',rendered),('R_reobserved',rebuilt)]:
                values = cached if observation is None else frontend_features(frontend, observation, row, device)
                target = remapped if arm == 'R_reobserved' else row['targets']
                arms[arm] = {name: measured(model, values, target, index['spec'], device) for name,model in models.items()}
                if observation is not None:
                    feature_stats[arm] = differences({k:cached[k] for k in ('memory','entities','pointer_keys')},
                                                    {k:values[k] for k in ('memory','entities','pointer_keys')})
            record = {'trajectory_id':step['trajectory_id'], 'row':step['row'], 'arms':arms,
                      'sampling_receipt':sample_receipt, 'remap_error':remap_error,
                      'feature_differences_from_cache':feature_stats,
                      'nonpoint_changes_original_to_reobserved': differences(
                          {k:v for k,v in original.items() if not k.startswith(('current_points','current_normals','goal_points','goal_normals'))},
                          {k:v for k,v in rebuilt.items() if not k.startswith(('current_points','current_normals','goal_points','goal_normals'))}),
                      'latest_R_historical_prediction_parity':prediction_parity(arms['R_reobserved']['latest']['prediction'],history['prediction']),
                      'historical_strict_CAD':step['strict_success']}
            stream.write(json.dumps(record,ensure_ascii=False)+'\n'); stream.flush()
            records.append(record)
            if n % 10 == 0 or n+1 == len(selected):
                progress = {'status':'RUNNING','completed':n+1,'total':len(selected),'elapsed_seconds':time.monotonic()-started,
                            'aggregate':aggregate(records)}
                atomic_json(args.output_dir/'progress.json',progress)
                print(json.dumps({k:v for k,v in progress.items() if k!='aggregate'}),flush=True)
        full_cache = None
        if args.cached_all:
            counts = {name:Counter() for name in models}
            with (args.output_dir/'cached_all.jsonl').open('x') as cached_stream:
                for i,row in enumerate(rows):
                    item = {'row':i,'source_sample_id':row['metadata']['source_sample_id'],'models':{}}
                    for name,model in models.items():
                        value = measured(model,row['features'],row['targets'],index['spec'],device)
                        metrics = value['metrics']
                        item['models'][name] = {k:v for k,v in value.items() if k!='prediction'}
                        counts[name]['attempted'] += 1
                        for field,correct in metrics['discrete'].items(): counts[name][field] += int(correct)
                        counts[name]['whole_discrete_exact_frame'] += int(value['whole_discrete_exact_frame'])
                        counts[name]['joint_0_5mm'] += int(metrics['tolerance']['action_parameters_within_tolerance'])
                    cached_stream.write(json.dumps(item)+'\n')
                    if i % 100 == 0: print(f'CACHED {i+1}/{len(rows)}',flush=True)
            full_cache = {k:dict(v) for k,v in counts.items()}
    if hashes != {name:digest(path) for name,path in checkpoints.items()}:
        raise ValueError('checkpoint changed')
    parity = [r['latest_R_historical_prediction_parity'] for r in records]
    summary = {**provenance,'status':'COMPLETE','elapsed_seconds':time.monotonic()-started,
               'aggregate':aggregate(records),'cached_all':full_cache,
               'historical_replay_discrete_equal':sum(p['discrete_equal'] for p in parity),
               'historical_replay_count':len(parity),
               'historical_replay_max_profile_delta':max(p['continuous_max_abs']['profile_values'] for p in parity),
               'historical_replay_max_distance_delta':max(p['continuous_max_abs']['distance_mm'] for p in parity)}
    atomic_json(args.output_dir/'summary.json',summary)
    print(json.dumps({'status':'COMPLETE','output':str(args.output_dir),'elapsed_seconds':summary['elapsed_seconds'],
                      'historical_replay_discrete_equal':summary['historical_replay_discrete_equal'],
                      'historical_replay_count':len(parity)}),flush=True)


if __name__ == '__main__':
    main()
