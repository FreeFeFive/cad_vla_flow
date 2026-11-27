import copy
import hashlib
import json

import pytest

from tools.run_latest_threeway_audit import (
    merge_historical_summaries, replay_comparison, rollout_sample_id,
    saved_brep_asset, saved_protocol,
)


def shard(number, trajectory):
    return {
        'status': 'COMPLETE', 'gt_state_feedback_used': False,
        'checkpoint': '/actor.pt', 'checkpoint_sha256': 'same', 'cache': '/cache.json',
        'selection': '/selection.json', 'frontend_receipt': {'frozen': True},
        'sampling_views': 1, 'sampling_round': 0, 'sampling_stage': 'autonomous_eval',
        'raw_points': 16384, 'num_shards': 2, 'shard_index': number,
        'steps': [{'trajectory_id': trajectory, 'view_id': 0, 'position': 1}],
        'trajectories': [{'trajectory_id': trajectory}], 'aggregate': {'only_this_shard': 1},
    }


def test_merge_preserves_both_shards_without_mislabeling_local_metrics():
    summaries = [shard(0, 'b'), shard(1, 'a')]
    before = copy.deepcopy(summaries)
    merged = merge_historical_summaries(summaries)
    assert [r['trajectory_id'] for r in merged['steps']] == ['a', 'b']
    assert merged['trajectory_total'] == 2
    assert 'aggregate' not in merged
    assert summaries == before


@pytest.mark.parametrize('change', ['checkpoint', 'teacher', 'duplicate', 'missing'])
def test_merge_rejects_mixed_or_duplicate_history(change):
    summaries = [shard(0, 'a'), shard(1, 'b')]
    if change == 'checkpoint':
        summaries[1]['checkpoint_sha256'] = 'different'
    elif change == 'teacher':
        summaries[1]['gt_state_feedback_used'] = True
    elif change == 'duplicate':
        summaries[1]['steps'] = copy.deepcopy(summaries[0]['steps'])
    else:
        summaries.pop()
    with pytest.raises(ValueError):
        merge_historical_summaries(summaries)


def historical_record():
    protocol = {'schema': 'minimal_cad.multiview_sampling.v1', 'trajectory_id': 'train_00001',
                'view_id': 0, 'round_id': 0, 'position': 1, 'stage': 'autonomous_eval',
                'seed': 20261016, 'raw_points': 16384}
    return {'trajectory_id': 'train_00001', 'position': 1, 'view_id': 0,
            'sampling_protocol': protocol, 'sampling_receipt': {**protocol, 'input_points': 512}}


def test_protocol_uses_saved_stage_position_seed_and_receipt():
    record = historical_record()
    assert saved_protocol(record)['seed'] == 20261016
    assert rollout_sample_id(saved_protocol(record)) == 'closed_loop_autonomous_eval_r00_train_00001_v00_step_01'
    record['sampling_protocol']['position'] = 0
    with pytest.raises(ValueError, match='protocol differs'):
        saved_protocol(record)


def test_protocol_rejects_receipt_from_another_sampling_seed():
    record = historical_record()
    record['sampling_receipt']['seed'] = 20261015
    with pytest.raises(ValueError, match='receipt differs'):
        saved_protocol(record)


def test_brep_resolves_saved_asset_and_checks_input_identity(tmp_path):
    record = historical_record()
    step = tmp_path / 'input.step'
    step.write_bytes(b'input STEP')
    record['current_step'] = str(step)
    brep = tmp_path / 'pointercad'
    (brep / 'assets').mkdir(parents=True)
    asset = brep / 'assets' / 'state.npz'
    asset.write_bytes(b'BRep fixture')
    entry = {'path': 'assets/state.npz', 'current_step_sha256': hashlib.sha256(step.read_bytes()).hexdigest()}
    payload = {'status': 'PASS', 'entries': {rollout_sample_id(saved_protocol(record)): entry}}
    index = brep / 'pointercad_brep_index.json'
    index.write_text(json.dumps(payload))
    assert saved_brep_asset(tmp_path / 'case.json', record) == asset.resolve()
    step.write_bytes(b'changed STEP')
    with pytest.raises(ValueError, match='STEP hash differs'):
        saved_brep_asset(tmp_path / 'case.json', record)
    entry['path'] = '../input.step'
    index.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='escapes'):
        saved_brep_asset(tmp_path / 'case.json', record)


def test_replay_distinguishes_sampling_parity_from_discrete_and_continuous_changes():
    from tools.report_threeway_observation_audit import DISCRETE_FIELDS
    prediction = {k: 1 for k in DISCRETE_FIELDS}
    prediction['distance_mm'] = 1.0
    newer = {**prediction, 'distance_mm': 1.25}
    parity = replay_comparison(newer, prediction, {'seed': 1}, {'seed': 2})
    assert parity['complete_discrete_equal'] is True
    assert parity['sampling_receipt_equal'] is False
    assert parity['continuous_max_abs_delta']['distance_mm'] == .25
    newer['pointer'] = 2
    assert replay_comparison(newer, prediction, {}, {})['complete_discrete_equal'] is False
