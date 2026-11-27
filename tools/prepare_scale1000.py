#!/usr/bin/env python3
"""Explicit bounded real-part selection, one-edit inputs, and frozen feature cache."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from minimal_cad.data import (SCHEMA, CAPACITY, DEFAULT_CONFIG, DEFAULT_CHECKPOINT,
    configure_legacy, frozen_features, load_cache, load_frozen_c)
from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.probe_inputs import (assert_baseline_observation_matches,
    rebuild_probe_observation, encode_probe_targets)
from tools.prepare_autonomous_cache import REMOVED_FEATURES

PARENT = Path('/data1/LFM_data/cad_vla_flow_runs/cad_flow_canonical_fusion_zero2cad_full_20260810_155949/dataset')
BREP = Path('/data1/LFM_data/cad_vla_flow_runs/cad_flow_pointercad_brep_r12_full_20260906_203210/pointercad_brep_index.json')
TEMPLATE = Path('/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_train32_20260916_v1/cache/cache.pt')


def eligibility(row):
    stats = row['profile_target_statistics']
    if any(stats[name] > CAPACITY[key] for name, key in (
        ('profile_count', 'max_profiles'), ('maximum_loops_per_profile', 'max_loops'),
        ('maximum_curves_per_loop', 'max_curves'))):
        return 'capacity_exceeded'
    if set(stats['curve_types']) - {'Line3D', 'Circle3D', 'Arc3D'}:
        return 'unsupported_curve'
    macro = row['macro_action']
    if (macro['operation'] not in ('JoinFeatureOperation', 'CutFeatureOperation')
            or macro['extent_type'] != 'OneSideFeatureExtentType'):
        return 'executor_scope'
    return None


def select(args):
    from cad_vla_flow import canonical_dataset as canonical
    from cad_vla_flow.smoke_subset import selected_index, validate_subset
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = json.loads(DEFAULT_CONFIG.read_text())
    admission_path = PARENT / 'canonical_dataset_admission.json'
    admission = json.loads(admission_path.read_text())
    receipt = dict(schema='cad_vla_flow.bounded_smoke_subset.v1',
        scope='selected_train_val_rows_only', full_dataset_revalidated=False, test_opened=False,
        parent_admission_path=str(admission_path), parent_admission_sha256=digest(admission_path),
        parent_manifest_claims=admission['manifests'], selected={}, cache_indices={})
    selected, exclusions, scanned = {}, [], {}
    val_designs, sample_ids = set(), set()
    for split, count, budget in (('val', args.val_count, 127), ('train', args.train_count, 1800)):
        rows, seen_designs = [], set()
        parent = PARENT / f'{split}.canonical.jsonl'
        with parent.open() as stream:
            for index, line in enumerate(stream):
                if index >= budget:
                    break
                scanned[split] = index + 1
                row = json.loads(line)
                identity = (row['source_dataset'], row['design_id'])
                reason = eligibility(row)
                if split == 'train' and identity in val_designs:
                    reason = 'cross_split_design'
                if split == 'train' and identity in seen_designs:
                    reason = 'one_training_transition_per_design'
                if row['sample_id'] in sample_ids:
                    reason = 'duplicate_sample'
                if reason:
                    exclusions.append(dict(split=split, sample_id=row['sample_id'], reason=reason))
                    continue
                materialized = canonical._materialise_asset_paths(row, manifest_base=PARENT)
                rows.append(materialized)
                sample_ids.add(row['sample_id'])
                seen_designs.add(identity)
                if split == 'val':
                    val_designs.add(identity)
                if len(rows) == count:
                    break
        if len(rows) != count:
            raise ValueError(f'{split}: only {len(rows)}/{count} eligible within explicit scan budget {budget}')
        path = args.output_dir / f'{split}.jsonl'
        with path.open('x') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        receipt['selected'][split] = dict(source_path=str(parent), path=str(path.resolve()),
            rows=count, sha256=digest(path), sample_ids=[row['sample_id'] for row in rows])
        config['data'][f'{split}_manifest'] = str(path.resolve())
        selected[split] = rows
    index, scanned_index = selected_index(BREP, sample_ids)
    index_path = args.output_dir / 'pointercad_brep_index.json'
    atomic_json(index_path, index)
    receipt['cache_indices']['pointercad_brep_index'] = dict(source_path=str(BREP),
        path=str(index_path.resolve()), rows=len(index['entries']),
        metadata_entries_scanned=scanned_index, sha256=digest(index_path))
    receipt_path = args.output_dir / 'subset.json'
    atomic_json(receipt_path, receipt)
    config['data'].update(pointercad_brep_index=str(index_path.resolve()),
        smoke_subset_receipt=str(receipt_path.resolve()), profile_capacity=CAPACITY,
        max_train_rows=args.train_count, max_val_rows=args.val_count)
    config['data'].pop('test_manifest', None)
    config['dense1088_run'].update(preset='smoke', data_scope=receipt['schema'])
    atomic_json(args.output_dir / 'source_config.json', config)
    # Validate only these sealed source rows. Derived one-edit observations are
    # recorded separately and never masquerade as unchanged canonical rows.
    proof = validate_subset(config)
    template = load_cache(TEMPLATE)
    spec = copy.deepcopy(template['spec'])
    spec['experiment_scope'] = 'real_multiple_parts_one_edit_goal_next_state'
    report = dict(status='SELECTED', train_count=args.train_count, val_count=args.val_count,
        train_designs=len({r['design_id'] for r in selected['train']}),
        val_designs=len({r['design_id'] for r in selected['val']}),
        design_split_disjoint=True, selection='eligible_prefix_one_train_transition_per_design',
        source_metadata_rows_scanned=scanned, geometry_loaded_from_test=False,
        excluded=exclusions, canonical_validation=proof,
        goal_policy='input_goal_is_sealed_surrogate_next_geometry_for_one_edit_task',
        acceptance=dict(profile_max_error_mm=0.5, distance_error_mm=0.5),
        template_cache_sha256=digest(TEMPLATE), sources=source_hashes(ROOT))
    atomic_json(args.output_dir / 'spec.json', spec)
    atomic_json(args.output_dir / 'selection.json', report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('excluded','canonical_validation','sources')}), flush=True)


def datasets_for(directory):
    from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
    from cad_vla_flow.parameter_contract import OrderedMagnitudeFSQ, ParameterExecutionContract
    from cad_vla_flow.train import _dataset
    config = json.loads((directory / 'source_config.json').read_text())
    selection = json.loads((directory/'selection.json').read_text())
    if selection['canonical_validation']['status'] != 'PASS':
        raise ValueError('Full selected-source preflight missing')
    receipt = json.loads(Path(config['data']['smoke_subset_receipt']).read_text())
    if digest(config['data']['smoke_subset_receipt']) != selection['canonical_validation']['subset_receipt_sha256']:
        raise ValueError('Selected-source receipt changed')
    for claim in (*receipt['selected'].values(), *receipt['cache_indices'].values()):
        if digest(claim['path']) != claim['sha256']:
            raise ValueError('Selected-source input binding changed')
    vocab = FusionPointDeltaVocabulary.load(Path(config['paths']['vocab']))
    distance = OrderedMagnitudeFSQ.from_dict(config['model']['ordered_magnitude_fsq'])
    execution = ParameterExecutionContract.from_config(config['model']['parameter_execution_contract'],
        vocabulary_operations=vocab.operations, vocabulary_extent_types=vocab.extent_types,
        distance_codebook_size=distance.bin_count)
    datasets = {split: _dataset(Path(config['data'][f'{split}_manifest']), vocab,
        dict(config['data'], max_val_rows=config['data'][f'max_{split}_rows']),
        distance, execution, training=False) for split in ('train','val')}
    return config, vocab, datasets


def prepare(args):
    _, _, datasets = datasets_for(args.input_dir)
    spec = json.loads((args.input_dir / 'spec.json').read_text())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    audits = []
    started = time.monotonic()
    for split, dataset in datasets.items():
        count = min(args.prepare_per_split, len(dataset)) if args.prepare_per_split else len(dataset)
        (args.output_dir / split).mkdir()
        for index in range(count):
            original = dataset[index]
            surrogate = original['surrogate_supervision']
            observation, metadata = rebuild_probe_observation(dataset, index,
                surrogate['surrogate_surface_path'], surrogate['surrogate_step_path'],
                condition_id='one_edit_next', source_row_limit=len(dataset))
            if index == 0:
                baseline, _ = rebuild_probe_observation(dataset, index, original['goal_surface_path'],
                    original['goal_step_path'], condition_id='adapter_parity',
                    source_row_limit=len(dataset))
                assert_baseline_observation_matches(original, baseline)
            descriptor = dict(profile_schema_json=original['profile_schema_json'],
                pointer=int(original['pointer_target']), operation=int(original['operation_target']),
                extent=int(original['extent_target']), signed_distance_mm=float(original['signed_distance_mm']))
            targets = encode_probe_targets(observation, metadata, descriptor, spec)
            metadata.update(split=split, row_index=index, profile_schema_json=original['profile_schema_json'],
                source_profile_path=original['profile_target_path'],
                comparison_target='sealed_surrogate_next_geometry',
                source_sample_id=original['sample_id'])
            value = dict(observation=observation, targets=targets, metadata=metadata)
            with (args.output_dir / split / f'{index:04d}.pt').open('xb') as stream:
                torch.save(value, stream)
            audits.append(dict(split=split, row=index, sample_id=metadata['sample_id'],
                scale_mm=metadata['scale_mm'], profile_count=int(targets['profile_count']),
                distance_mm=float(targets['distance_mm'])))
            if index % 10 == 0:
                print(json.dumps(dict(event='input_prepared', **audits[-1])), flush=True)
    atomic_json(args.output_dir / 'spec.json', spec)
    atomic_json(args.output_dir / 'prepared.json', dict(status='COMPLETE', rows=audits,
        source_selection=str(args.input_dir.resolve()), elapsed_seconds=time.monotonic()-started,
        spec_sha256=digest(args.output_dir/'spec.json'), observation_target_separation=True,
        sources=source_hashes(ROOT)))


def cache(args):
    physical_gpu = str(args.physical_gpu)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != physical_gpu or not torch.cuda.is_available():
        raise RuntimeError(f'Explicit physical GPU{physical_gpu} CUDA access required')
    with Path(f'/tmp/cad_vla_minimal_gpu{physical_gpu}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proof = json.loads((args.input_dir/'prepared.json').read_text())
        if proof['status'] != 'COMPLETE' or digest(args.input_dir/'spec.json') != proof['spec_sha256']:
            raise ValueError('Prepared inputs incomplete or spec changed')
        # Initialize from the actual immutable R20-C source contract. The new
        # input selection is separately bound by the selection receipt.
        from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
        config = json.loads(DEFAULT_CONFIG.read_text())
        receipt = json.loads(Path(config['data']['smoke_subset_receipt']).read_text())
        vocab = FusionPointDeltaVocabulary.load(Path(config['paths']['vocab']))
        args.output_dir.mkdir(parents=True, exist_ok=False)
        model, initialization = load_frozen_c(DEFAULT_CHECKPOINT, config, receipt, vocab, torch.device('cuda:0'))
        result = dict(schema=SCHEMA, spec=json.loads((args.input_dir/'spec.json').read_text()),
            train=[], val=[], initialization=initialization, provenance=proof)
        for audit in proof['rows']:
            split, index = audit['split'], audit['row']
            item = torch.load(args.input_dir/split/f'{index:04d}.pt', weights_only=False, map_location='cpu')
            if item['metadata']['sample_id'] != audit['sample_id']:
                raise ValueError('Prepared sample order differs')
            features = frozen_features(model, item['observation'], torch.device('cuda:0'))
            for key in REMOVED_FEATURES:
                features.pop(key, None)
            result[split].append(dict(features=features, targets=item['targets'], metadata=item['metadata']))
            if index % 10 == 0:
                print(json.dumps(dict(event='cached', split=split, row=index)), flush=True)
        with (args.output_dir/'cache.pt').open('xb') as stream:
            torch.save(result, stream)
        atomic_json(args.output_dir/'cache_report.json', dict(status='COMPLETE',
            train_count=len(result['train']), val_count=len(result['val']),
            sha256=digest(args.output_dir/'cache.pt'), source_prepared=str(args.input_dir.resolve()),
            peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(), sources=source_hashes(ROOT)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['select','prepare','cache'])
    parser.add_argument('--input-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-count', type=int, default=900)
    parser.add_argument('--val-count', type=int, default=100)
    parser.add_argument('--prepare-per-split', type=int, default=0,
        help='explicit small preflight prefix; 0 processes only the selected bounded manifests')
    parser.add_argument('--physical-gpu', type=int, choices=(0, 1, 3), default=3,
        help='physical CUDA device used only by the cache phase')
    args = parser.parse_args()
    if not (1 <= args.train_count <= 900 and 1 <= args.val_count <= 100
            and args.prepare_per_split >= 0):
        raise ValueError('Require train<=900, val<=100 and nonnegative preflight prefix')
    torch.set_num_threads(4)
    torch.manual_seed(20260917)
    configure_legacy()
    globals()[args.phase](args)


if __name__ == '__main__':
    main()
