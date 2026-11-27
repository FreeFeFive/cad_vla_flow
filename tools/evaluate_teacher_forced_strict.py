#!/usr/bin/env python3
"""Evaluate all planned edits independently from GT states, with unified geometry."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.teacher_forced_strict import (
    aggregate_teacher_forced, build_plan, fingerprint, sampling_for_step,
    select_plan, validate_plan, validate_resume, validate_teacher_forced_step,
)
from tools.run_multistep_closed_loop import (
    DEFAULT_BUILDER, DEFAULT_FREECAD, batch_features, build_pointercad_asset,
    load_actor, load_external_trajectories, load_frontend, render_surface,
)
from minimal_cad.data import DEFAULT_CONFIG, frozen_features
from minimal_cad.debug_report import json_value
from minimal_cad.probe_inputs import rebuild_rollout_observation
from minimal_cad.sharded_cache import SHARD_SCHEMA
from tools.prepare_autonomous_cache import REMOVED_FEATURES
from external_baselines.unified_strict import (
    POINT_LIMIT, TESSELLATION_TOLERANCE, classify_unified, run_measurement, verify_step,
)
from minimal_cad.cad_validation import DEFAULT_THRESHOLDS, execute_prediction

RUNS = Path('/data1/LFM_data/cad_vla_flow_runs')
DEFAULT_OURS = RUNS / 'cad_autonomous_fiveview_dagger3_dualgpu_20261016_v1'
NATIVE = RUNS / 'cad_autonomous_fusion360_native_multistep_all_20261006_v1'
PROTOCOL = dict(
    scope='GT_state_teacher_forced_independent_steps', gt_state_feedback_used=True,
    teacher_actions_used=False, teacher_forward_conditioning_used=False,
    autonomous_closed_loop=False, teacher_recovery_used=False,
    target_reranking_used=False, weights_updated=False,
    observation='GT_current_STEP_rebuilt_with_original_autonomous_sampling_protocol',
    goal_source='fixed_design_final_goal', language_source='original_cached_language_tokens',
    strict_trajectory_meaning='all_independent_GT_state_steps_pass_not_autonomous_closed_loop',
    point_metric_scope='common_serialized_STEP_reimport', point_sample_count_limit=POINT_LIMIT,
    tessellation_tolerance=TESSELLATION_TOLERANCE, thresholds=DEFAULT_THRESHOLDS,
    kernel_current_reference='GT_current_STEP_for_this_independent_edit',
    unknown_policy='retain_unknown_once_no_automatic_retry', failure_suffix_policy='attempt_every_planned_GT_state',
)


def read_json(path):
    return json.loads(Path(path).read_text())


def bind_evaluated_checkpoint(path, reference, *, allow_comparison=False, expected_sha256=None):
    """Require an explicit, hash-pinned intervention to change actor weights.

    Historical rollout receipts continue to identify the original plan and
    reference actor; their checkpoint fields are never relabelled.
    """
    reference = dict(path=str(Path(reference['path']).resolve()), sha256=reference['sha256'])
    if digest(reference['path']) != reference['sha256']:
        raise ValueError('reference_checkpoint_hash_changed')
    actual = dict(path=str(Path(path).resolve()), sha256=digest(path))
    if allow_comparison and not expected_sha256:
        raise ValueError('checkpoint_comparison_requires_explicit_checkpoint_sha256')
    if expected_sha256 is not None and actual['sha256'] != expected_sha256:
        raise ValueError('evaluated_checkpoint_expected_sha256_mismatch')
    if not allow_comparison and actual['sha256'] != reference['sha256']:
        raise ValueError('checkpoint_differs_from_original_unified_run')
    return dict(checkpoint=actual, reference_checkpoint=reference,
                checkpoint_mode='explicit_checkpoint_comparison' if allow_comparison else 'reference_checkpoint',
                expected_checkpoint_sha256=expected_sha256)


def tensor_hashes(values):
    result = {}
    for key, value in values.items():
        if not isinstance(value, torch.Tensor):
            continue
        tensor = value.detach().cpu().contiguous()
        result[key] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
            sha256=hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
    return result


def reject_output_overlap(output, protected):
    output = Path(output).resolve()
    for value in protected:
        path = Path(value).resolve()
        if output == path or output in path.parents or (path.is_dir() and path in output.parents):
            raise ValueError('output_overlaps_protected_input:' + str(path))


def load_selected_rows(index_path, index, indices):
    positions, descriptors, cursor = {}, [], 0
    for descriptor in index['splits']['train']['shards']:
        hits = [i for i in indices if cursor <= i < cursor + int(descriptor['rows'])]
        if hits:
            path = Path(descriptor['path'])
            path = path if path.is_absolute() else index_path.parent / path
            if path.stat().st_size != descriptor['size_bytes'] or digest(path) != descriptor['sha256']:
                raise ValueError('shard_provenance_mismatch:' + str(path))
            payload = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
            if payload.get('schema') != SHARD_SCHEMA:
                raise ValueError('unexpected_shard_schema')
            for i in hits:
                positions[i] = payload['rows'][i-cursor]
            descriptors.append(dict(path=str(path.resolve()), sha256=descriptor['sha256'],
                                    size_bytes=descriptor['size_bytes']))
        cursor += int(descriptor['rows'])
    if set(positions) != set(indices):
        raise ValueError('selected_rows_missing_from_cache')
    return positions, descriptors


def bind_inputs(plan, rows, prepared_dir):
    bindings, file_hashes = {}, {}
    def bind(path):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if str(path) not in file_hashes:
            file_hashes[str(path)] = digest(path)
        return dict(path=str(path), sha256=file_hashes[str(path)])
    for trajectory in plan:
        for declared in trajectory['rows']:
            row_index = declared['row_index']
            row, metadata = rows[row_index], rows[row_index]['metadata']
            if (metadata['source_sample_id'] != declared['sample_id']
                    or metadata['trajectory_id'] != declared['trajectory_id']
                    or int(metadata['trajectory_position']) != declared['position']
                    or int(metadata['row_index']) != row_index):
                raise ValueError('cache_row_identity_mismatch')
            for key in ('current_step', 'target_step', 'goal_step'):
                if Path(metadata[key]).resolve() != Path(declared[key]).resolve():
                    raise ValueError('cache_GT_state_mismatch:' + key)
            template = prepared_dir / 'rows' / f'{row_index:04d}.pt'
            info = {key: bind(metadata[key]) for key in
                    ('current_step', 'target_step', 'goal_step', 'goal_point_path')}
            info['template'] = bind(template)
            info['language_token_hashes'] = tensor_hashes({key: row['features'][key] for key in
                                                        ('language_token_ids', 'language_token_mask')})
            bindings[str(row_index)] = info
    return bindings


def verify_manifest_files(manifest):
    """Rehash the original immutable inputs and executing sources at completion."""
    files = {}
    for key in ('checkpoint','reference_checkpoint','cache','selection','trajectory_manifest','freecad',
                'pointercad_builder','frontend_config','dataset_admission'):
        binding = manifest[key]
        files[binding['path']] = binding['sha256']
    files.update(manifest['source_summaries'])
    files.update({str(ROOT/key):value for key,value in manifest['sources'].items()})
    for descriptor in manifest['cache_shards']:
        files[descriptor['path']] = descriptor['sha256']
    for bindings in manifest['inputs'].values():
        for name,binding in bindings.items():
            if name != 'language_token_hashes':
                files[binding['path']] = binding['sha256']
    for path,expected in files.items():
        if digest(path) != expected:
            raise ValueError('frozen_input_or_source_changed:' + path)
    return dict(status='PASS',verified_files=len(files),original_inputs_modified=False)


def _verify_artifacts(record):
    for path, value in record.get('artifact_sha256', {}).items():
        if digest(path) != value:
            raise ValueError('resume_artifact_hash_changed:' + path)
    if 'measured' in record:
        directory = Path(record['measurement_directory'])
        if (read_json(directory/'metrics.json') != record['measured']
                or read_json(directory/'worker_receipt.json') != record['worker_receipt']):
            raise ValueError('resume_measurement_receipt_changed')
        classified = classify_unified(record, record['measured'])
        for key in ('strict_success', 'checks', 'failure_checks', 'unknown_checks'):
            if record.get(key) != classified[key]:
                raise ValueError('resume_classification_changed:' + key)


def resume_record(path, declaration, inputs, manifest_sha256):
    record = read_json(path)
    validate_teacher_forced_step(record, declaration)
    if record.get('input_provenance') != inputs or record.get('manifest_sha256') != manifest_sha256:
        raise ValueError('resume_step_provenance_changed')
    _verify_artifacts(record)
    # Unknown is a final measurement result for this run, not a retry request.
    return record


def allocate_attempt(step_dir):
    step_dir.mkdir(parents=True, exist_ok=True)
    number = 1
    while (step_dir / f'work_{number:03d}').exists():
        number += 1
    work = step_dir / f'work_{number:03d}'
    work.mkdir()
    return work


def inference_step(args, trajectory, declaration, row, frontend, model, device, admission, inputs, manifest_sha256):
    step_dir = args.output_dir / declaration['trajectory_id'] / f"step_{declaration['position']:03d}"
    work = allocate_attempt(step_dir)
    record = dict(**declaration, view_id=0, observation_source='GT_current_STEP_teacher_forcing',
        language_text=row['metadata'].get('language_text'),
        sampling_protocol=sampling_for_step(declaration['trajectory_id'], declaration['position']),
        input_provenance=inputs, manifest_sha256=manifest_sha256, case_path=str(step_dir/'case.json'),
        work_directory=str(work), inference_completed=False, executed=False, solid_valid=False,
        output_step=None, strict_success=None, artifact_sha256={})
    start = time.monotonic()
    try:
        if digest(inputs['template']['path']) != inputs['template']['sha256']:
            raise ValueError('runtime_prepared_template_hash_changed')
        template = torch.load(inputs['template']['path'], map_location='cpu', weights_only=False)
        if template['metadata']['source_sample_id'] != declaration['sample_id']:
            raise ValueError('prepared_template_identity_mismatch')
        # Every planned edit starts from its own GT current state, including suffixes
        # after failed earlier predictions. Never read previous predicted outputs.
        current = Path(row['metadata']['current_step'])
        sample_id = (f"closed_loop_autonomous_eval_r00_{declaration['trajectory_id']}_"
                     f"v00_step_{declaration['position']:02d}")
        surface = work / 'current.surface.npz'
        render_surface(current, surface, sample_id, work/'surface_worker',
                       freecad_cmd=args.freecad_cmd, raw_points=16384)
        brep = build_pointercad_asset(args, current, work, sample_id, admission)
        observation, metadata = rebuild_rollout_observation(
            template['observation'], row['metadata'], surface, current, brep,
            rollout_sample_id=sample_id, sampling_protocol=record['sampling_protocol'])
        proof = metadata['closed_loop_observation_contract']
        proof['ground_truth_conditioning'] = True
        proof['current_state_source'] = 'GT_current_STEP_teacher_forcing'
        proof['teacher_action_conditioning'] = False
        for name in ('current_step', 'goal_step', 'goal_point_path'):
            bound = inputs[name]
            if proof['asset_sha256'].get(bound['path']) != bound['sha256']:
                raise ValueError('runtime_observation_input_hash_changed:' + name)
        values = frozen_features(frontend, observation, device)
        for key in REMOVED_FEATURES:
            values.pop(key, None)
        for key in ('language_token_ids', 'language_token_mask'):
            values[key] = row['features'][key].clone()
        if tensor_hashes({key: values[key] for key in ('language_token_ids', 'language_token_mask')}) != inputs['language_token_hashes']:
            raise ValueError('runtime_language_tokens_changed')
        # No target, GT action or remapped label is passed to either actor call.
        features = batch_features(values, device)
        free = model(features)
        final = model.sample_flow(free)
        prediction = {key: json_value(value[0]) for key, value in final.items()}
        record.update(inference_completed=True, prediction=prediction,
            observation_receipt=proof, sampling_receipt=metadata.get('multiview_sampling'),
            observation_tensor_hashes=tensor_hashes(observation), actor_feature_hashes=tensor_hashes(values))
        # Preserve actual sampled point inputs independently of the immutable template.
        points_path = work/'actor_point_inputs.pt'
        torch.save({key: observation[key] for key in ('current_points', 'current_normals',
            'goal_points', 'goal_normals', 'normalization_center', 'normalization_scale')}, points_path)
        record['artifact_sha256'].update({str(p): digest(p) for p in (surface, brep, points_path)})
        record['inference_elapsed_seconds'] = time.monotonic()-start
        return record, {'metadata': metadata, 'features': {'pointer_mask': values['pointer_mask'].cpu()}}, prediction
    except (OSError, ValueError, TypeError, IndexError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        # A broken observation/inference pipeline is reported separately from model CAD failure.
        record.update(pipeline_error=f'{type(error).__name__}:{error}', strict_success=None,
                      failure_checks=[], unknown_checks=['teacher_forced_pipeline_unavailable'],
                      elapsed_seconds=time.monotonic()-start)
        return record, None, None


def cad_infrastructure_error(cad):
    """Identify explicit missing input/runtime errors swallowed by the old wrapper.

    A CAD rejection, native execution failure or execution time budget failure
    retains the original executable-success predicate. Missing files or an
    unavailable executable cannot be attributed to the predicted geometry.
    """
    if cad.get('failure_stage') == 'execution_inputs':
        return cad.get('error') or 'execution_inputs_unavailable'
    error = str((cad.get('execution') or {}).get('error') or '')
    if error.startswith(('missing_current_step', 'freecad_unavailable:',
                         'FileNotFoundError:', 'PermissionError:', 'OSError:')):
        return error
    if (cad.get('error_details') or {}).get('type') in ('FileNotFoundError','PermissionError','OSError'):
        return cad.get('error') or 'execution_environment_unavailable'
    return None


def execute_and_measure(record, execution_row, prediction, spec, args):
    if execution_row is not None:
        work = Path(record['work_directory'])
        try:
            cad = execute_prediction(execution_row, prediction, work/'cad',
                {'spec': spec, 'cad_validation': {'freecad_cmd': str(args.freecad_cmd), 'timeout': args.timeout}})
            execution = cad.get('execution') or {}
            output = execution.get('output_step')
            record.update(cad=cad, compiled=cad.get('stage') in ('compiled','executed'),
                executed=execution.get('executed') is True, solid_valid=execution.get('solid_valid') is True,
                output_step=output, input_step=record['current_step'],
                target_step_measurement_only=record['target_step'], error=cad.get('error') or execution.get('error'))
            infrastructure_error = cad_infrastructure_error(cad)
            if infrastructure_error:
                raise OSError('teacher_forced_CAD_infrastructure_unavailable:' + infrastructure_error)
            # Ignore all legacy quality flags; measure only newly reimported STEP.
            classified = classify_unified(record)
            if classified['requires_measurement']:
                script = Path(output).parent/'execute.py'
                record['artifact_sha256'].update({str(p): digest(p) for p in (Path(output), script, work/'cad/result.json')})
                source_case = work/'execution_binding.json'
                atomic_json(source_case, {key:record[key] for key in ('trajectory_id','position','sample_id',
                    'current_step','target_step','output_step','executed','solid_valid')})
                normalized = dict(record, output_step_sha256=digest(output),
                    input_step_sha256=record['input_provenance']['current_step']['sha256'],
                    target_step_sha256=record['input_provenance']['target_step']['sha256'],
                    worker_script=str(script), worker_sha256=execution['metrics']['worker_sha256'],
                    source_kind='ours', source_case=str(source_case), source_case_sha256=digest(source_case))
                provenance = verify_step(normalized)
                measured, receipt = run_measurement(provenance, work/'unified_measurement',
                    freecad_cmd=args.freecad_cmd, timeout=args.timeout)
                classified = classify_unified(record, measured)
                record.update(measured=measured, worker_receipt=receipt,
                              measurement_directory=str(work/'unified_measurement'), measurement_provenance=provenance)
                for name in ('measure.py','request.json','metrics.json','worker_receipt.json'):
                    path = work/'unified_measurement'/name
                    record['artifact_sha256'][str(path)] = digest(path)
                record['artifact_sha256'][str(source_case)] = digest(source_case)
            record.update(classified)
        except (OSError, ValueError, TypeError, IndexError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            record.update(pipeline_error=f'{type(error).__name__}:{error}', strict_success=None,
                          failure_checks=[], unknown_checks=['teacher_forced_execution_or_measurement_pipeline_unavailable'])
    atomic_json(record['case_path'], record)
    return record


def markdown(summary):
    a = summary['aggregate']
    lines = ['# GT 中间状态 teacher forcing：统一严格几何评估', '',
        '每个计划步骤都从该步 GT current STEP 独立重建观察，由模型自由预测动作并实际 CAD 执行。前一步失败不会截断后缀。',
        '模型不读取当前 GT 动作、参数或标签；固定最终目标和语言沿用原任务。全步骤通过率不是自主闭环成功率。', '',
        f"计划 {a['planned_trajectories']} 条 / {a['planned_steps']} 步；已尝试 {a['attempted_steps']} 步。", '',
        '| 统计 | 确认通过 | 确认失败 | 未定 | 待运行 | 通过率范围 |', '|---|---:|---:|---:|---:|---:|',
        f"| 严格步骤 | {a['strict_steps']} | {a['failed_steps']} | {a['unknown_steps']} | {a['pending_steps']} | {a['strict_step_rate_lower_bound']:.2%}–{a['strict_step_rate_upper_bound']:.2%} |",
        f"| 全部独立步骤通过的任务 | {a['strict_trajectories']} | {a['failed_trajectories']} | {a['unknown_trajectories']} | {a['pending_trajectories']} | {a['strict_trajectory_rate_lower_bound']:.2%}–{a['strict_trajectory_rate_upper_bound']:.2%} |", '',
        '统一评分从序列化 STEP 重新导入，tessellation=0.2、最多16384个确定性顶点，沿用 DEFAULT_THRESHOLDS 和相同安全布尔预算。kernel体积变化参考是当前这一步的 GT 输入。',
        f"观察/推理/执行补评管线异常 {a['pipeline_error_steps']} 步，单独记录为未定。未定形成上下界，非统计置信区间。", '',
        '数据为已有训练设计；该实验测量正确中间状态下的逐步能力，不代表未见设计泛化。']
    return '\n'.join(lines)+'\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ours-root', type=Path, default=DEFAULT_OURS)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--allow-checkpoint-comparison', action='store_true',
                        help='Explicitly evaluate different actor weights while retaining historical plan/reference identities')
    parser.add_argument('--checkpoint-sha256',
                        help='Expected evaluated checkpoint SHA256; required with --allow-checkpoint-comparison')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--prepared-dir', type=Path, default=NATIVE/'rollout_templates_full_v1')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int)
    parser.add_argument('--limit-trajectories', type=int, default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--freecad-cmd', default=DEFAULT_FREECAD)
    parser.add_argument('--pointercad-builder', type=Path, default=DEFAULT_BUILDER)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.workers < 1 or args.timeout < 1:
        parser.error('workers and timeout must be positive')
    args.output_dir, args.prepared_dir, args.ours_root = (p.resolve() for p in (args.output_dir,args.prepared_dir,args.ours_root))
    source_paths = [args.ours_root/f'round03_autonomous_gpu{i}/summary.json' for i in range(2)]
    summaries = [read_json(p) for p in source_paths]
    if len({s['checkpoint_sha256'] for s in summaries}) != 1:
        raise ValueError('historical_checkpoints_differ')
    for summary in summaries:
        if summary.get('status') != 'COMPLETE' or summary.get('gt_state_feedback_used') is not False:
            raise ValueError('historical_rollout_not_complete_autonomous')
    args.checkpoint = (args.checkpoint or Path(summaries[0]['checkpoint'])).resolve()
    args.cache = (args.cache or Path(summaries[0]['cache'])).resolve()
    args.selection = (args.selection or Path(summaries[0]['selection'])).resolve()
    args.freecad_cmd = str(Path(args.freecad_cmd).resolve())
    args.pointercad_builder = args.pointercad_builder.resolve()
    checkpoint_binding = bind_evaluated_checkpoint(args.checkpoint,
        dict(path=summaries[0]['checkpoint'],sha256=summaries[0]['checkpoint_sha256']),
        allow_comparison=args.allow_checkpoint_comparison,expected_sha256=args.checkpoint_sha256)
    reject_output_overlap(args.output_dir, [args.ours_root,args.prepared_dir,args.cache.parent,args.selection.parent,
        args.checkpoint,Path(args.freecad_cmd),args.pointercad_builder,*source_paths])
    selection = load_external_trajectories(read_json(args.selection), args.selection)
    plan = build_plan(selection, summaries)
    validate_plan(plan)
    selected = select_plan(plan,args.start,args.end,args.limit_trajectories)
    print(json.dumps(dict(stage='PLAN_VALIDATED',full_trajectories=len(plan),full_steps=sum(t['planned_steps'] for t in plan),
                          selected_trajectories=len(selected))),flush=True)
    index = read_json(args.cache)
    indices = {r['row_index'] for t in selected for r in t['rows']}
    rows, descriptors = load_selected_rows(args.cache,index,indices)
    print(json.dumps(dict(stage='CACHE_SHARDS_VERIFIED',selected_rows=len(rows),shards=len(descriptors))),flush=True)
    inputs = bind_inputs(selected,rows,args.prepared_dir)
    print(json.dumps(dict(stage='GT_AND_TEMPLATE_INPUTS_BOUND',selected_steps=len(inputs))),flush=True)
    admission = Path(read_json(DEFAULT_CONFIG)['data']['canonical_dataset_admission']).resolve()
    sources = {k:v for k,v in source_hashes(ROOT).items() if not k.startswith('tests/')}
    for path in (ROOT/'external_baselines/unified_strict.py',ROOT/'external_baselines/strict_assessment.py'):
        sources[str(path.relative_to(ROOT))] = digest(path)
    manifest = dict(schema='minimal_cad.teacher_forced_strict_manifest.v1', protocol=PROTOCOL,
        **checkpoint_binding,
        cache=dict(path=str(args.cache),sha256=digest(args.cache)),
        selection=dict(path=str(args.selection),sha256=digest(args.selection)),
        trajectory_manifest=dict(path=selection['outputs']['trajectories'],sha256=selection['outputs']['trajectories_sha256']),
        source_summaries={str(p):digest(p) for p in source_paths}, cache_shards=descriptors,
        full_plan_sha256=fingerprint(plan), selected_plan_sha256=fingerprint(selected), sources=sources,
        freecad=dict(path=args.freecad_cmd,sha256=digest(args.freecad_cmd)),
        pointercad_builder=dict(path=str(args.pointercad_builder),sha256=digest(args.pointercad_builder)),
        frontend_config=dict(path=str(DEFAULT_CONFIG.resolve()),sha256=digest(DEFAULT_CONFIG)),
        dataset_admission=dict(path=str(admission),sha256=digest(admission)),
        device=args.device, inputs=inputs)
    if args.output_dir.exists():
        if not args.resume:
            raise ValueError('output_directory_exists_use_explicit_resume')
        validate_resume(read_json(args.output_dir/'manifest.json'),manifest)
        old_plan = read_json(args.output_dir/'plan.json')
        if old_plan != dict(full_plan=plan,selected_plan=selected,full_plan_sha256=fingerprint(plan),selected_plan_sha256=fingerprint(selected)):
            raise ValueError('resume_plan_changed')
    else:
        args.output_dir.mkdir(parents=True)
        atomic_json(args.output_dir/'manifest.json',manifest)
        atomic_json(args.output_dir/'plan.json',dict(full_plan=plan,selected_plan=selected,
            full_plan_sha256=fingerprint(plan),selected_plan_sha256=fingerprint(selected)))
    manifest_hash = digest(args.output_dir/'manifest.json')
    preflight = dict(status='PREFLIGHT_PASSED', full_trajectories=len(plan),full_steps=sum(t['planned_steps'] for t in plan),
        selected_trajectories=len(selected),selected_steps=len(indices), manifest_sha256=manifest_hash,
        checkpoint_sha256=manifest['checkpoint']['sha256'],device=args.device)
    preflight.update(checkpoint_mode=manifest['checkpoint_mode'],reference_checkpoint=manifest['reference_checkpoint'])
    atomic_json(args.output_dir/'preflight.json',preflight)
    print(json.dumps(preflight),flush=True)
    if args.preflight_only:
        return
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA_unavailable_use_server_GPU_namespace')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(20261016)
    model, checkpoint = load_actor(args.checkpoint,index['spec'],device)
    frontend, receipt = load_frontend(device)
    for key in ('checkpoint_sha256','sonata_checkpoint_sha256','model_config','variant','frontend_frozen',
                'optimizer_loaded','loaded_tensors','source_step','parent_data_contract'):
        if receipt.get(key) != index['initialization'].get(key) or any(receipt.get(key) != s['frontend_receipt'].get(key) for s in summaries):
            raise ValueError('frozen_frontend_identity_mismatch:'+key)
    atomic_json(args.output_dir/'frontend_receipt.json',receipt)
    records, futures = [], []
    start = time.monotonic()
    def publish(status, write_summary=True):
        aggregate = aggregate_teacher_forced(selected,records)
        summary = dict(schema='minimal_cad.teacher_forced_strict.v1',status=status,protocol=PROTOCOL,
            manifest_sha256=manifest_hash,full_plan_sha256=fingerprint(plan),selected_plan_sha256=fingerprint(selected),
            checkpoint_sha256=manifest['checkpoint']['sha256'], elapsed_seconds=time.monotonic()-start,
            checkpoint_mode=manifest['checkpoint_mode'],reference_checkpoint=manifest['reference_checkpoint'],
            aggregate=aggregate,records=sorted(records,key=lambda r:r['row_index']))
        if write_summary:
            atomic_json(args.output_dir/'summary.json',summary)
        atomic_json(args.output_dir/'progress.json',dict(status=status,**{k:v for k,v in aggregate.items() if k not in ('trajectories','failure_checks','by_step_position')},
            elapsed_seconds=summary['elapsed_seconds']))
        return summary
    def collect(future):
        result = future.result()
        records.append(result)
        print(json.dumps({key:result.get(key) for key in ('trajectory_id','position','inference_completed','executed','solid_valid','strict_success','error','pipeline_error')}),flush=True)
        publish('RUNNING_TEACHER_FORCED',write_summary=len(records)%20==0)
    publish('RUNNING_TEACHER_FORCED')
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=args.workers) as executor:
        for trajectory in selected:
            for declaration in trajectory['rows']:
                case = args.output_dir/declaration['trajectory_id']/f"step_{declaration['position']:03d}"/'case.json'
                if args.resume and case.is_file():
                    records.append(resume_record(case,declaration,inputs[str(declaration['row_index'])],manifest_hash))
                    continue
                record,execution_row,prediction = inference_step(args,trajectory,declaration,rows[declaration['row_index']],
                    frontend,model,device,admission,inputs[str(declaration['row_index'])],manifest_hash)
                futures.append(executor.submit(execute_and_measure,record,execution_row,prediction,index['spec'],args))
                ready = [future for future in futures if future.done()]
                for future in ready:
                    collect(future)
                    futures.remove(future)
                # Keep queued CPU work bounded while retaining overlapping GPU work.
                if len(futures) >= args.workers*2:
                    future = next(as_completed(futures))
                    collect(future)
                    futures.remove(future)
        for future in as_completed(futures):
            collect(future)
    print(json.dumps(dict(stage='VERIFYING_FROZEN_INPUTS_AND_SOURCES')),flush=True)
    integrity = verify_manifest_files(manifest)
    if digest(args.output_dir/'manifest.json') != manifest_hash:
        raise ValueError('run_manifest_changed_during_evaluation')
    atomic_json(args.output_dir/'integrity.json',integrity)
    status = 'COMPLETE_TEACHER_FORCED' if len(selected)==720 else 'COMPLETE_REDUCED_TEACHER_FORCED'
    summary = publish(status)
    (args.output_dir/'REPORT_ZH.md').write_text(markdown(summary))
    print(json.dumps(dict(status=status,output=str(args.output_dir),aggregate={k:v for k,v in summary['aggregate'].items() if k not in ('trajectories','failure_checks','by_step_position')})),flush=True)


if __name__ == '__main__':
    main()
