#!/usr/bin/env python3
"""Merge the fixed first-step prefix/suffix without inference or input changes."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import difflib
import hashlib
import json
from pathlib import Path
import shutil

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path('/home/amax/LFM/cad_vla_flow_runs/cad_observation_gap_20261018_v1')
ARMS = {'A_cached', 'T_recomputed', 'S_GTraw', 'D_renderedraw', 'R_reobserved'}
MODELS = {'old', 'latest'}
EVALUATOR = 'tools/audit_firststep_observation_gap.py'
CORE_TOOLS = {'tools/run_multistep_closed_loop.py', 'tools/run_threeway_observation_audit.py', 'tools/prepare_autonomous_cache.py'}
SLICE_BLOCK = """    if args.start_index < 0 or args.end_index < 0 or (args.end_index and args.end_index <= args.start_index):
        parser.error('invalid first-step slice')
    selected = selected[args.start_index:args.end_index or None]
    if not selected:
        parser.error('empty first-step slice')
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def json_records(path, *, allow_partial_tail=False):
    records, partial_bytes = [], 0
    with Path(path).open('rb') as stream:
        for number, raw in enumerate(stream, 1):
            try:
                require(bool(raw.strip()), f'blank JSONL line {number}: {path}')
                record = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                if allow_partial_tail and not raw.endswith(b'\n') and records:
                    partial_bytes = len(raw)
                    break
                raise ValueError(f'malformed JSONL line {number}: {path}') from None
            require(isinstance(record, dict), f'nonobject JSONL line {number}: {path}')
            records.append(record)
    return records, partial_bytes


def validate_record(record, expected):
    require((record.get('trajectory_id'), record.get('row')) == (expected['trajectory_id'], expected['row']), 'canonical first-step identity/order differs')
    require(record.get('sampling_receipt') == expected['sampling_receipt'], 'historical sampling receipt differs')
    require(set(record.get('arms', {})) == ARMS, 'must retain all five arms')
    for models in record['arms'].values():
        require(set(models) == MODELS, 'must retain both fixed actors')
        for value in models.values():
            require(isinstance(value.get('prediction'), dict), 'saved prediction missing')
            require(all(k in value for k in ('metrics', 'pointer_exact_frame', 'whole_discrete_exact_frame')), 'incomplete model measurement')
            if value['metrics'] is not None:
                require(value['whole_discrete_exact_frame'] == (value['metrics']['discrete']['whole_action_discrete'] and value['pointer_exact_frame']), 'exact-frame flag inconsistent')
    parity = record.get('latest_R_historical_prediction_parity') or {}
    require(isinstance(parity.get('discrete_equal'), bool), 'historical replay flag missing')
    for key in ('profile_values', 'distance_mm'):
        value = (parity.get('continuous_max_abs') or {}).get(key)
        require(isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < float('inf'), 'historical replay delta invalid')


def select_records(prefix, suffix, expected, cut):
    """Generic helper; the production caller fixes expected=720 and cut=360."""
    require(0 < cut < len(expected), 'invalid split')
    require(cut <= len(prefix) <= len(expected), 'prefix lacks complete selected cases or exceeds census')
    require(len(suffix) == len(expected) - cut, 'suffix must contain the complete fixed remainder')
    for records, targets in ((prefix, expected[:len(prefix)]), (suffix, expected[cut:])):
        require(len({r.get('trajectory_id') for r in records}) == len(records), 'duplicate source identity')
        for record, target in zip(records, targets):
            validate_record(record, target)
    combined = prefix[:cut] + suffix
    require(len({r['trajectory_id'] for r in combined}) == len(expected), 'combined cases duplicated or missing')
    return combined


def aggregate(records):
    counts = {}
    for record in records:
        for arm, models in record['arms'].items():
            for model, value in models.items():
                acc = counts.setdefault(f'{model}/{arm}', Counter())
                acc['attempted'] += 1
                if value['metrics'] is None:
                    continue
                acc['comparable'] += 1
                for key, correct in value['metrics']['discrete'].items():
                    require(isinstance(correct, bool), 'discrete correctness must be boolean')
                    acc[key] += int(correct)
                acc['whole_discrete_exact_frame'] += int(value['whole_discrete_exact_frame'])
                acc['joint_0_5mm'] += int(value['metrics']['tolerance']['action_parameters_within_tolerance'])
    return {key: dict(value) for key, value in counts.items()}


def replay_statistics(records):
    parity = [r['latest_R_historical_prediction_parity'] for r in records]
    return {'historical_replay_count': len(parity), 'historical_replay_discrete_equal': sum(p['discrete_equal'] for p in parity), 'historical_replay_max_profile_delta': max(p['continuous_max_abs']['profile_values'] for p in parity), 'historical_replay_max_distance_delta': max(p['continuous_max_abs']['distance_mm'] for p in parity)}


def validate_sources(prefix, suffix):
    old, new = prefix['sources'], suffix['sources']
    require(set(old) <= set(new), 'preexisting source receipt disappeared')
    core = {key for key in old if key.startswith('minimal_cad/')} | CORE_TOOLS
    require({k for k in old if k.startswith('minimal_cad/')} == {k for k in new if k.startswith('minimal_cad/')}, 'model core source set changed')
    require(CORE_TOOLS <= set(old), 'core helper source receipts missing')
    require(all(old[k] == new[k] for k in old if k != EVALUATOR), 'source changed beyond the authorized evaluator CLI patch')
    require(all(digest(PROJECT / k) == new[k] for k in core), 'current model/evaluation core differs from parent receipts')
    source = (PROJECT / EVALUATOR).read_text(encoding='utf-8')
    require(hashlib.sha256(source.encode()).hexdigest() == new[EVALUATOR], 'current evaluator differs from suffix snapshot')
    baseline = source
    if old[EVALUATOR] != new[EVALUATOR]:
        needles = ("parser.add_argument('--start-index'", "parser.add_argument('--end-index'", "'firststep_slice':")
        require(all(sum(needle in line for line in source.splitlines()) == 1 for needle in needles) and source.count(SLICE_BLOCK) == 1, 'recognized CLI-only patch absent')
        baseline = ''.join(line for line in source.splitlines(keepends=True) if not any(needle in line for needle in needles)).replace(SLICE_BLOCK, '')
        require(hashlib.sha256(baseline.encode()).hexdigest() == old[EVALUATOR], 'removing only slice CLI does not reproduce prefix evaluator')
    proof = {'core_paths': sorted(core), 'all_preexisting_other_sources_equal': True, 'new_tooling_paths': sorted(set(new) - set(old)), 'evaluator_prefix_sha256': old[EVALUATOR], 'evaluator_suffix_sha256': new[EVALUATOR], 'prefix_reconstructed_sha256': hashlib.sha256(baseline.encode()).hexdigest(), 'cli_only_patch': ''.join(difflib.unified_diff(baseline.splitlines(True), source.splitlines(True), fromfile='prefix_evaluator', tofile='suffix_evaluator')), 'scope': 'recorded top-level minimal_cad/tools/tests .py files; external legacy source is outside this receipt scope'}
    return proof, baseline, source


def cached_aggregate(records):
    require({r['row'] for r in records} == set(range(1877)) and len(records) == 1877, 'cached_all must contain exactly the 1877 unique original rows')
    result = {model: Counter() for model in MODELS}
    for record in records:
        require(set(record['models']) == MODELS, 'cached actor missing')
        for model, value in record['models'].items():
            acc = result[model]; acc['attempted'] += 1
            for key, correct in value['metrics']['discrete'].items():
                acc[key] += int(correct)
            acc['whole_discrete_exact_frame'] += int(value['whole_discrete_exact_frame'])
            acc['joint_0_5mm'] += int(value['metrics']['tolerance']['action_parameters_within_tolerance'])
    return {key: dict(value) for key, value in result.items()}


def self_test():
    smoke_dir = ROOT / 'firststep_high_smoke2'
    smoke = read_json(smoke_dir / 'summary.json')
    require(smoke.get('status') == 'COMPLETE', 'smoke input incomplete')
    records, partial = json_records(smoke_dir / 'cases.jsonl')
    require(len(records) == 2 and partial == 0, 'expected two complete smoke records')
    expected = [{k: r[k] for k in ('trajectory_id', 'row', 'sampling_receipt')} for r in records]
    merged = select_records(records[:1], records[1:], expected, 1)
    require(aggregate(merged) == smoke['aggregate'], 'smoke aggregate recomputation differs')
    require(all(smoke[k] == v for k, v in replay_statistics(merged).items()), 'smoke replay recomputation differs')
    require(select_records(records, records[1:], expected, 1) == merged, 'outcome-independent tail exclusion differs')
    with (ROOT / 'firststep_high_full720/cases.jsonl').open(encoding='utf-8') as stream:
        actual_prefix = [json.loads(next(stream)) for _ in range(2)]
    select_records(actual_prefix[:1], records[1:], expected, 1)
    rejected = 0
    bad = copy.deepcopy(records); bad[1]['sampling_receipt']['seed'] += 1
    for prefix, suffix in (([], records[1:]), (records[:1], []), (records[:1], records), (records[:1], bad[1:]), ([records[0], records[0]], records[1:])):
        try:
            select_records(prefix, suffix, expected, 1)
        except ValueError:
            rejected += 1
    require(rejected == 5, 'malformed selection unexpectedly accepted')
    validate_sources(read_json(ROOT / 'firststep_high_full720/provenance.json'), {'sources': {**smoke['sources'], EVALUATOR: digest(PROJECT / EVALUATOR)}})
    print(json.dumps({'status':'SELF_TEST_PASSED', 'smoke_cases':2, 'actual_prefix_cases':2, 'negative_checks':rejected, 'formal_case_requirement':720, 'files_written':False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', help='read-only smoke/prefix helper checks; never emits a formal merge')
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    prefix_dir, suffix_dir, output = (ROOT / name for name in ('firststep_high_full720', 'firststep_high_suffix360', 'firststep_high_combined720'))
    require(not output.exists(), 'combined output already exists; refusing overwrite')
    paths = [prefix_dir/'provenance.json', prefix_dir/'cases.jsonl', suffix_dir/'summary.json', suffix_dir/'provenance.json', suffix_dir/'cases.jsonl', suffix_dir/'cached_all.jsonl']
    receipts = {str(p): {'sha256':digest(p), 'size_bytes':p.stat().st_size} for p in paths}
    prefix, suffix = read_json(paths[0]), read_json(paths[2])
    require(suffix.get('status') == 'COMPLETE', 'suffix summary is not COMPLETE')
    contract = ('schema', 'run_dir', 'checkpoints', 'checkpoint_sha256', 'cache', 'cache_sha256', 'weights_updated', 'teacher_inputs_used', 'cad_executed', 'float32_matmul_precision', 'arm_definitions')
    require(all(prefix.get(k) == suffix.get(k) for k in contract), 'parent evaluation contracts differ')
    require(prefix['schema'] == 'cad_autonomous.firststep_input_audit.v1' and prefix.get('selected_first_steps') == 720, 'prefix is not the original full-census run')
    require(suffix.get('selected_first_steps') == 360 and suffix.get('firststep_slice') == [360,720], 'suffix is not the fixed second half')
    require(prefix['float32_matmul_precision'] == 'high' and all(prefix[k] is False for k in ('weights_updated','teacher_inputs_used','cad_executed')), 'requires unchanged high-precision parameter-only audit')
    suffix_provenance = read_json(paths[3])
    require(all(suffix_provenance.get(k) == suffix.get(k) for k in (*contract,'sources','firststep_slice','selected_first_steps')), 'suffix summary/provenance differ')
    require(set(prefix['checkpoints']) == set(prefix['checkpoint_sha256']) == MODELS, 'both checkpoint receipts required')
    for model in MODELS:
        path = Path(prefix['checkpoints'][model])
        require(digest(path) == prefix['checkpoint_sha256'][model], 'checkpoint changed')
        receipts[str(path)] = {'sha256':prefix['checkpoint_sha256'][model], 'size_bytes':path.stat().st_size}
    cache_path = Path(prefix['cache'])
    require(digest(cache_path) == prefix['cache_sha256'], 'cache index changed')
    receipts[str(cache_path)] = {'sha256':prefix['cache_sha256'], 'size_bytes':cache_path.stat().st_size}
    source_proof, baseline, source = validate_sources(prefix, suffix)
    for name in [*source_proof['core_paths'], EVALUATOR]:
        path = PROJECT / name
        receipts[str(path)] = {'sha256':suffix['sources'][name], 'size_bytes':path.stat().st_size}
    historical = []
    for gpu in (0,1):
        path = Path(prefix['run_dir']) / f'round03_autonomous_gpu{gpu}/summary.json'
        history = read_json(path)
        require(history.get('status') == 'COMPLETE' and history['checkpoint_sha256'] == prefix['checkpoint_sha256']['latest'], 'historical shard incomplete or actor differs')
        receipts[str(path)] = {'sha256':digest(path), 'size_bytes':path.stat().st_size}
        historical.extend(r for r in history['steps'] if r['position'] == 0)
    historical.sort(key=lambda r:r['trajectory_number'])
    require(len(historical) == len({r['trajectory_id'] for r in historical}) == len({r['trajectory_number'] for r in historical}) == 720 and all(r.get('view_id') == 0 for r in historical), 'historical census identities differ')
    prefix_records, partial_bytes = json_records(paths[1], allow_partial_tail=True)
    suffix_records, _ = json_records(paths[4])
    merged = select_records(prefix_records, suffix_records, historical, 360)
    require(aggregate(suffix_records) == suffix['aggregate'], 'suffix aggregate differs from saved records')
    require(all(suffix[k] == v for k,v in replay_statistics(suffix_records).items()), 'suffix replay statistics differ')
    cached_records, _ = json_records(paths[5]); cached = cached_aggregate(cached_records)
    require(cached == suffix['cached_all'], 'suffix cached_all differs from 1877 raw records')
    parents = {'prefix':{'directory':str(prefix_dir), 'selected_slice':[0,360], 'complete_jsonl_records':len(prefix_records), 'excluded_overlap_tail_count':len(prefix_records)-360, 'excluded_overlap_case_ids':[r['trajectory_id'] for r in prefix_records[360:]], 'excluded_partial_final_line_bytes':partial_bytes, 'metadata':prefix}, 'suffix':{'directory':str(suffix_dir), 'selected_slice':[360,720], 'metadata':suffix}}
    provenance = {k:copy.deepcopy(suffix[k]) for k in contract}
    provenance.update(status='COMPLETE', selected_first_steps=720, firststep_slice=[0,720], sources=suffix['sources'], physical_gpu=[prefix.get('physical_gpu'),suffix.get('physical_gpu')], parents=parents, source_verification=source_proof, input_sha256=receipts, merge_script_sha256=digest(Path(__file__)), selection_policy='canonical first_steps sorted by trajectory_number; prefix first360 + fixed suffix360; no outcome-based selection', elapsed_seconds=None)
    summary = {**provenance, 'aggregate':aggregate(merged), 'cached_all':cached, **replay_statistics(merged)}
    for path, receipt in receipts.items():
        require(digest(path) == receipt['sha256'], f'parent input changed during merge: {path}')
    output.mkdir()
    with (output/'cases.jsonl').open('x',encoding='utf-8') as stream:
        for record in merged:
            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
    shutil.copyfile(paths[5], output/'cached_all.jsonl')
    require(digest(output/'cached_all.jsonl') == receipts[str(paths[5])]['sha256'], 'copied cached_all changed')
    (output/'evaluator_prefix_reconstructed.py').write_text(baseline,encoding='utf-8')
    (output/'evaluator_suffix_snapshot.py').write_text(source,encoding='utf-8')
    summary['output_sha256'] = {name:digest(output/name) for name in ('cases.jsonl','cached_all.jsonl','evaluator_prefix_reconstructed.py','evaluator_suffix_snapshot.py')}
    for name, value in (('provenance.json',provenance),('summary.json',summary)):
        with (output/name).open('x',encoding='utf-8') as stream:
            json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False); stream.write('\n')
    print(json.dumps({'status':'COMPLETE','output':str(output),'cases':720,'cached_rows':1877,'excluded_overlap_tail_count':len(prefix_records)-360},ensure_ascii=False))


if __name__ == '__main__':
    main()
