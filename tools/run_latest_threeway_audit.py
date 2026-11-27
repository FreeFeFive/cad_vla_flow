#!/usr/bin/env python3
"""Audit at most 32 paired second steps from the latest two autonomous shards."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import run_threeway_observation_audit as old
from tools.report_threeway_observation_audit import predictions as compare_predictions
from minimal_cad.data import DEFAULT_CONFIG
from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.multiview import normalize_sampling_protocol
from minimal_cad.threeway import select_panel, summarize

WORKSPACE = Path('/home/amax/LFM')
LATEST = Path('/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fiveview_dagger3_dualgpu_20261016_v1')
NATIVE = LATEST.parent / 'cad_autonomous_fusion360_native_multistep_all_20261006_v1'
ERRORS = (OSError, ValueError, TypeError, IndexError, KeyError, RuntimeError,
          subprocess.SubprocessError)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def merge_historical_summaries(summaries):
    """Require matching autonomous runs and a disjoint, complete shard set."""
    if not summaries:
        raise ValueError('no historical summaries')
    reference = summaries[0]
    contract = ('checkpoint_sha256', 'checkpoint', 'cache', 'selection', 'frontend_receipt',
                'sampling_views', 'sampling_round', 'sampling_stage', 'raw_points', 'num_shards')
    shards, keys, steps, trajectories = set(), set(), [], []
    for summary in summaries:
        if summary.get('status') != 'COMPLETE' or summary.get('gt_state_feedback_used') is not False:
            raise ValueError('history must be COMPLETE and explicitly autonomous')
        if any(summary.get(k) != reference.get(k) for k in contract):
            raise ValueError('historical shard contracts differ')
        shard = summary.get('shard_index')
        if not isinstance(shard, int) or shard in shards:
            raise ValueError('duplicate or missing historical shard index')
        shards.add(shard)
        for row in summary.get('steps', []):
            key = (row['trajectory_id'], row.get('view_id', 0), row['position'])
            if key in keys:
                raise ValueError('duplicate historical trajectory/view/position')
            keys.add(key)
            steps.append(copy.deepcopy(row))
        trajectories.extend(copy.deepcopy(summary.get('trajectories', [])))
    if shards != set(range(int(reference.get('num_shards', 0)))):
        raise ValueError('historical shard set is incomplete')
    if (reference.get('sampling_views') != 1 or reference.get('sampling_round') != 0
            or reference.get('sampling_stage') != 'autonomous_eval'
            or reference.get('raw_points') != 16384):
        raise ValueError('history is not the expected latest autonomous sampling protocol')
    merged = copy.deepcopy(reference)
    merged.update(steps=sorted(steps, key=lambda r: (r['trajectory_id'], r['position'])),
                  trajectories=trajectories, shard_index=None,
                  merge_scope='all_declared_autonomous_shards',
                  trajectory_total=len(trajectories))
    # Per-shard aggregate metrics are deliberately not retained as global metrics.
    merged.pop('aggregate', None)
    return merged


def saved_protocol(record):
    protocol = normalize_sampling_protocol(record['sampling_protocol'])
    if (protocol['trajectory_id'] != record['trajectory_id']
            or protocol['position'] != record['position']
            or protocol['view_id'] != record.get('view_id', 0)
            or protocol['raw_points'] != 16384 or protocol['stage'] != 'autonomous_eval'
            or protocol['round_id'] != 0):
        raise ValueError('saved sampling protocol differs from the historical case')
    receipt = record.get('sampling_receipt') or {}
    if any(receipt.get(k) != v for k, v in protocol.items()):
        raise ValueError('sampling receipt differs from protocol')
    return protocol


def rollout_sample_id(protocol):
    return (f"closed_loop_{protocol['stage']}_r{protocol['round_id']:02d}_"
            f"{protocol['trajectory_id']}_v{protocol['view_id']:02d}_"
            f"step_{protocol['position']:02d}")


def saved_brep_asset(case_path, record):
    """Resolve only the declared asset belonging to the saved current STEP."""
    directory = Path(case_path).resolve().parent / 'pointercad'
    index = read_json(directory / 'pointercad_brep_index.json')
    if index.get('status') != 'PASS':
        raise ValueError('saved BRep index is not PASS')
    entry = index['entries'][rollout_sample_id(saved_protocol(record))]
    asset = (directory / entry['path']).resolve()
    try:
        asset.relative_to(directory.resolve())
    except ValueError as error:
        raise ValueError('saved BRep asset escapes its directory') from error
    if not asset.is_file():
        raise FileNotFoundError(asset)
    if entry.get('current_step_sha256') != digest(Path(record['current_step'])):
        raise ValueError('saved BRep input STEP hash differs')
    return asset


def replay_comparison(current, historical, receipt, historical_receipt):
    result = compare_predictions(current, historical)
    result['sampling_receipt_equal'] = receipt == historical_receipt
    result['scope'] = 'saved_C_input_replay; continuous_deltas_retained_without_rounding'
    return result


def controls(model, frontend, observation, template, metadata, row, spec, device):
    target = old.remap_rollout_target(observation, metadata, row, spec)
    result = {}
    choices = [('B_original_goal_sample', ('goal_points', 'goal_normals')),
               ('B_original_both_point_samples',
                ('current_points', 'current_normals', 'goal_points', 'goal_normals'))]
    for name, keys in choices:
        modified = dict(observation)
        for key in keys:
            modified[key] = template[key].clone()
        values = old.frontend_features(frontend, modified, row, device)
        features, free, final, prediction = old.infer(model, values, device)
        result[name] = {
            'diagnostic_only': True, 'cad_executed': False, 'intervention': list(keys),
            'prediction': prediction,
            'raw_logits': old.json_value(free.get('raw_logits', {})),
            'metrics': old.task_metrics(old.compare(
                free, final, old.batch_targets(target, device), features['scale'], spec)),
        }
    return result


def run_arm(arm, model, values, metadata, row, observation, spec, device, directory, freecad):
    """Retain the prediction even if downstream remapping or CAD execution fails."""
    directory.mkdir()
    started = time.monotonic()
    features, free, final, prediction = old.infer(model, values, device)
    target, remap_error = row['targets'], None
    if arm != 'A':
        try:
            target = old.remap_rollout_target(observation, metadata, row, spec)
        except ERRORS as error:
            target, remap_error = None, f'{type(error).__name__}: {error}'
    measured = (old.task_metrics(old.compare(free, final, old.batch_targets(target, device),
                                           features['scale'], spec))
                if target is not None else None)
    record = {
        'arm': arm, 'prediction': prediction, 'raw_logits': old.json_value(free.get('raw_logits', {})),
        'metrics': measured, 'metric_target_available': target is not None,
        'metric_target_error': remap_error, 'gt': old.json_value(target) if target is not None else None,
        'predicted_operation': int(prediction['operation']),
        'gt_operation': int(row['targets']['operation']),
        'operation_correct': int(prediction['operation']) == int(row['targets']['operation']),
        'support': old.support_diagnostic(metadata, int(prediction['pointer']), row['metadata']),
        'inference_completed': True, 'current_step': metadata['current_step'],
        'target_step': metadata['target_step'], 'parameter_tolerances_mm': {'profile': .5, 'distance': .5},
    }
    try:
        cad = old.execute_prediction(
            {'metadata': metadata, 'features': {'pointer_mask': values['pointer_mask']}},
            prediction, directory / 'cad', {'spec': spec, 'cad_validation': {'freecad_cmd': freecad}})
        execution = cad.get('execution') or {}
        record.update(cad=cad, executed=execution.get('executed') is True,
                      solid_valid=execution.get('solid_valid') is True,
                      strict_success=cad.get('success') is True)
    except ERRORS as error:
        record.update(cad=None, executed=False, solid_valid=False, strict_success=False,
                      error=f'{type(error).__name__}: {error}')
    record['elapsed_seconds'] = time.monotonic() - started
    atomic_json(directory / 'result.json', record)
    return record


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=LATEST / 'round03_train/final.pt')
    parser.add_argument('--historical-summaries', type=Path, nargs='+', default=[
        LATEST / f'round03_autonomous_gpu{gpu}/summary.json' for gpu in (0, 1)])
    parser.add_argument('--cache', type=Path, default=NATIVE / 'cache_sharded_aligned_zero2cad31_v1/cache_index.json')
    parser.add_argument('--prepared-dir', type=Path, default=NATIVE / 'rollout_templates_full_v1')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=32)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--matmul-precision', choices=('high','highest'), default='high')
    parser.add_argument('--freecad-cmd', default=old.DEFAULT_FREECAD)
    parser.add_argument('--pointercad-builder', type=Path, default=old.DEFAULT_BUILDER)
    args = parser.parse_args()
    if not 1 <= args.limit <= 32:
        parser.error('limit must be in [1,32]')
    args.output_dir = args.output_dir.resolve()
    if not args.output_dir.is_relative_to(WORKSPACE):
        parser.error('output-dir must be inside /home/amax/LFM')
    if args.output_dir.exists():
        parser.error('output-dir already exists; refusing overwrite')
    return args


def preflight(args):
    historical = merge_historical_summaries([read_json(p) for p in args.historical_summaries])
    checkpoint_hash = digest(args.checkpoint)
    if checkpoint_hash != historical['checkpoint_sha256']:
        raise ValueError('checkpoint differs from the saved autonomous rollout')
    if args.cache.resolve() != Path(historical['cache']).resolve():
        raise ValueError('cache differs from the historical rollout')
    index = read_json(args.cache)
    panel = select_panel(historical, args.limit)
    if len(panel) != args.limit:
        raise ValueError('insufficient paired second-step cases')
    rows = old.selected_rows(args.cache, index, {int(p['second']['row']) for p in panel})
    for pair in panel:
        row_index = int(pair['second']['row'])
        row = rows[row_index]
        first = read_json(pair['first']['case_path'])
        second = read_json(pair['second']['case_path'])
        output = Path(first['cad']['execution']['output_step']).resolve()
        if output != Path(second['current_step']).resolve() or not output.is_file():
            raise ValueError('first autonomous output is not the paired second input')
        if second['source_sample_id'] != row['metadata']['source_sample_id']:
            raise ValueError('historical and canonical cache rows differ')
        protocol = saved_protocol(second)
        brep = saved_brep_asset(pair['second']['case_path'], second)
        surface = Path(pair['second']['case_path']).parent / 'current.surface.npz'
        for path in [surface, args.prepared_dir / 'rows' / f'{row_index:04d}.pt',
                     *[Path(row['metadata'][k]) for k in
                       ('current_step', 'target_step', 'goal_step', 'goal_point_path')]]:
            if not path.is_file():
                raise FileNotFoundError(path)
        pair.update(sampling_protocol=protocol, historical_second_case=second,
                    predicted_current_step=str(output), saved_surface=str(surface.resolve()),
                    saved_brep=str(brep),
                    saved_asset_sha256={str(p): digest(p) for p in (surface, brep, output)})
    return historical, index, panel, rows, checkpoint_hash


def main():
    args = arguments()
    historical, index, panel, rows, checkpoint_hash = preflight(args)
    current_sources = source_hashes(ROOT)
    previous_sources = historical.get('sources', {})
    source_changes = {k: {'historical': previous_sources.get(k), 'current': current_sources.get(k)}
                      for k in set(previous_sources) | set(current_sources)
                      if previous_sources.get(k) != current_sources.get(k)}
    args.output_dir.mkdir(parents=True)
    merged_path = args.output_dir / 'historical_summary_merged.json'
    atomic_json(merged_path, historical)
    selection = {'train_budget': len(panel), 'val_budget': 0, 'cases': panel,
                 'scope': 'stratified_paired_second_steps_not_population_estimate'}
    atomic_json(args.output_dir / 'selection.json', selection)
    provenance = {
        'schema': 'cad_autonomous.latest_threeway_audit.v1',
        'checkpoint': str(args.checkpoint), 'checkpoint_sha256': checkpoint_hash,
        'cache': str(args.cache), 'cache_sha256': digest(args.cache),
        'historical_summary': str(merged_path),
        'historical_source_summaries': [{'path': str(p), 'sha256': digest(p)}
                                        for p in args.historical_summaries],
        'sources': current_sources, 'source_changes': source_changes,
        'source_hash_policy': 'record_differences_without_rejecting; checkpoint_and_input_identity_checked',
        'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'weights_updated': False, 'target_reranking_used': False, 'rl_used': False,
        'float32_matmul_precision': args.matmul_precision,
        'train_budget': len(panel), 'val_budget': 0,
        'selection': 'stratified_diagnostic_not_population_estimate',
        'parameter_tolerances_mm': {'profile': .5, 'distance': .5},
        'historical_census': {
            'first_steps': sum(s['position'] == 0 for s in historical['steps']),
            'first_without_valid_solid_C_unavailable': sum(
                s['position'] == 0 and s.get('solid_valid') is not True for s in historical['steps'])},
    }
    atomic_json(args.output_dir / 'provenance.json', provenance)
    if args.preflight_only:
        atomic_json(args.output_dir / 'status.json', {'status': 'PREFLIGHT_PASSED', 'paired_cases': len(panel)})
        print(json.dumps({'status': 'PREFLIGHT_PASSED', 'paired_cases': len(panel),
                          'source_changes': len(source_changes), 'output': str(args.output_dir)}), flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; set CUDA_VISIBLE_DEVICES externally')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision(args.matmul_precision)
    torch.manual_seed(20261018)
    device = torch.device('cuda:0')
    records, cases = [], []
    result = {'status': 'RUNNING', **provenance, 'records': records, 'cases': cases, 'completed_cases': 0}
    try:
        model, _ = old.load_actor(args.checkpoint, index['spec'], device)
        frontend, receipt = old.load_frontend(device)
        for key in ('checkpoint_sha256', 'sonata_checkpoint_sha256', 'model_config', 'variant',
                    'frontend_frozen', 'optimizer_loaded', 'loaded_tensors', 'source_step', 'parent_data_contract'):
            if (receipt.get(key) != index['initialization'].get(key)
                    or receipt.get(key) != historical['frontend_receipt'].get(key)):
                raise ValueError(f'frozen frontend identity mismatch: {key}')
        provenance['frontend_receipt'] = receipt
        atomic_json(args.output_dir / 'provenance.json', provenance)
        admission = Path(read_json(DEFAULT_CONFIG)['data']['canonical_dataset_admission'])
        with torch.inference_mode():
            for number, pair in enumerate(panel):
                trajectory, row_index = pair['trajectory_id'], int(pair['second']['row'])
                row = rows[row_index]
                template = torch.load(args.prepared_dir / 'rows' / f'{row_index:04d}.pt',
                                      map_location='cpu', weights_only=False)
                if template['metadata']['source_sample_id'] != row['metadata']['source_sample_id']:
                    raise ValueError('prepared observation and cache identities differ')
                directory = args.output_dir / trajectory
                directory.mkdir()
                print(f'CASE {number+1}/{len(panel)} {trajectory} row={row_index}', flush=True)
                cached = {k: v.clone() for k, v in row['features'].items() if k not in old.REMOVED_FEATURES}
                recalculated = old.frontend_features(frontend, template['observation'], row, device)
                pf, po, pp, prediction = old.infer(model, recalculated, device)
                parity = {
                    'feature_differences': old.differences(cached, recalculated), 'prediction': prediction,
                    'raw_logits': old.json_value(po.get('raw_logits', {})),
                    'metrics': old.task_metrics(old.compare(po, pp, old.batch_targets(row['targets'], device),
                                                         pf['scale'], index['spec']))}
                if number == 0:
                    parity['repeat_differences'] = old.differences(
                        recalculated, old.frontend_features(frontend, template['observation'], row, device))
                observations, features_by_arm, local, auxiliary = {}, {}, [], {}
                for arm in ('A', 'B', 'C'):
                    try:
                        if arm == 'A':
                            observation, metadata, values = template['observation'], copy.deepcopy(row['metadata']), cached
                        else:
                            protocol = pair['sampling_protocol']
                            sample_id = rollout_sample_id(protocol)
                            if arm == 'B':
                                work = directory / 'B_observation'
                                work.mkdir()
                                step = Path(row['metadata']['current_step'])
                                surface = work / 'current.surface.npz'
                                old.render_surface(step, surface, sample_id, work / 'surface_worker',
                                                   freecad_cmd=args.freecad_cmd, raw_points=16384)
                                brep = old.build_pointercad_asset(args, step, work, sample_id, admission)
                            else:
                                step, surface, brep = map(Path, (pair['predicted_current_step'],
                                                              pair['saved_surface'], pair['saved_brep']))
                            observation, metadata = old.rebuild_rollout_observation(
                                template['observation'], row['metadata'], surface, step, brep,
                                rollout_sample_id=sample_id, sampling_protocol=protocol)
                            metadata['closed_loop_observation_contract']['current_state_source'] = (
                                'GT_current_STEP_diagnostic_control' if arm == 'B' else 'saved_autonomous_prediction_STEP')
                            values = old.frontend_features(frontend, observation, row, device)
                            observations[arm], features_by_arm[arm] = observation, values
                        record = run_arm(arm, model, values, metadata, row, observation, index['spec'],
                                         device, directory / arm, args.freecad_cmd)
                        if arm != 'A':
                            record.update(observation_stats=old.observation_stats(observation),
                                          observation_proof=metadata['closed_loop_observation_contract'],
                                          sampling_receipt=metadata['multiview_sampling'])
                        if arm == 'B':
                            try:
                                auxiliary = controls(model, frontend, observation, template['observation'],
                                                     metadata, row, index['spec'], device)
                            except ERRORS as error:
                                auxiliary = {'error': f'{type(error).__name__}: {error}'}
                        if arm == 'C':
                            record['historical_replay'] = replay_comparison(
                                record['prediction'], pair['historical_second_case']['prediction'],
                                metadata['multiview_sampling'], pair['historical_second_case']['sampling_receipt'])
                    except ERRORS as error:
                        record = old.failed_arm(arm, error, directory / arm)
                    record.update(trajectory_id=trajectory, row=row_index)
                    atomic_json(directory / arm / 'result.json', record)
                    local.append(record)
                    print(f"  {arm}: inferred={record['inference_completed']} solid={record['solid_valid']} "
                          f"strict={record['strict_success']} replay={record.get('historical_replay', {}).get('complete_discrete_equal')}", flush=True)
                if len(observations) == 2:
                    for key in ('goal_points', 'goal_normals', 'normalization_center', 'normalization_scale'):
                        if not torch.equal(observations['B'][key], observations['C'][key]):
                            raise ValueError(f'B/C confound: {key} changed')
                case = {
                    'trajectory_id': trajectory, 'row': row_index, 'stratum': pair['stratum'],
                    'arms': local, 'frontend_parity': parity, 'sampling_controls': auxiliary,
                    'sampling_protocol': pair['sampling_protocol'],
                    'observation_A_B': old.differences(template['observation'], observations['B']) if 'B' in observations else {},
                    'observation_B_C': old.differences(observations['B'], observations['C']) if len(observations) == 2 else {},
                    'features_A_B': old.differences(cached, features_by_arm['B']) if 'B' in features_by_arm else {},
                    'features_B_C': old.differences(features_by_arm['B'], features_by_arm['C']) if len(features_by_arm) == 2 else {},
                }
                atomic_json(directory / 'case.json', case)
                cases.append({'trajectory_id': trajectory, 'case_path': str(directory / 'case.json')})
                records.extend(local)
                result.update(completed_cases=number+1, aggregate=summarize(records))
                atomic_json(args.output_dir / 'summary.json', result)
        if digest(args.checkpoint) != checkpoint_hash:
            raise ValueError('checkpoint changed during audit')
        c_records = [r for r in records if r['arm'] == 'C']
        result.update(status='COMPLETE', replay_scope='discrete_prediction_and_exact_sampling_receipt',
                      c_replay_discrete_equal=sum(r.get('historical_replay', {}).get('complete_discrete_equal') is True for r in c_records),
                      c_replay_sampling_equal=sum(r.get('historical_replay', {}).get('sampling_receipt_equal') is True for r in c_records))
        atomic_json(args.output_dir / 'summary.json', result)
        atomic_json(args.output_dir / 'status.json', {k: result[k] for k in
                    ('status', 'completed_cases', 'c_replay_discrete_equal', 'c_replay_sampling_equal')})
        (args.output_dir / 'REPORT.md').write_text(old.markdown(result), encoding='utf-8')
        print('LATEST_THREEWAY_COMPLETE=' + str(args.output_dir), flush=True)
    except BaseException as error:
        result.update(status='FAILED', error=f'{type(error).__name__}: {error}')
        atomic_json(args.output_dir / 'summary.json', result)
        atomic_json(args.output_dir / 'status.json', {'status': 'FAILED', 'error': result['error']})
        raise


if __name__ == '__main__':
    main()
