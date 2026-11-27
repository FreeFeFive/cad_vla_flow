"""Protect physical tolerance semantics and full-dataset metric denominators."""
import copy
import pytest
import torch
from test_model import model_batch
from test_metrics import _target
from minimal_cad.batched import RowBatches, evaluate_rows, tolerance_metrics
from minimal_cad.data import collate_rows, load_cache, SCHEMA, CAPACITY, CAPACITY_SCHEMA
from tools.train import evaluate


def test_max_error_boundary_and_wrong_frame_or_topology_are_distinct():
    target = _target()
    final = copy.deepcopy(target)
    physical = {'per_task':[
        {'profile_final_max_error_mm':0.5, 'distance_final_error_mm':0.5},
        {'profile_final_max_error_mm':0.50001, 'distance_final_error_mm':0.49}]}
    def check():
        return tolerance_metrics(final, target, physical, profile_mm=.5, distance_mm=.5)
    assert check()['action_parameters_within_tolerance_count'] == 1
    final['profile_codes'] += 1  # Different bin does not invalidate physical tolerance.
    assert check()['action_parameters_within_tolerance_count'] == 1
    final['curve_count'][0] = 2
    assert check()['action_parameters_within_tolerance_count'] == 0
    final['curve_count'] = target['curve_count'].clone()
    final['pointer'][0] = 1
    assert check()['profile_module_within_tolerance_count'] == 0
    final['pointer'][0] = 0
    physical['per_task'][0]['distance_final_error_mm'] = float('nan')
    assert check()['action_parameters_within_tolerance_count'] == 0


def test_cache_requires_explicit_scale_budget(tmp_path):
    path = tmp_path/'cache.pt'
    torch.save(dict(schema=SCHEMA, train=[{}]*900, val=[{}]*100,
        spec=dict(capacity=CAPACITY, capacity_schema=CAPACITY_SCHEMA)), path)
    with pytest.raises(ValueError, match='train_limit'):
        load_cache(path)
    assert len(load_cache(path, train_limit=900, val_limit=100)['train']) == 900
    with pytest.raises(ValueError):
        load_cache(path, train_limit=10001, val_limit=100)


def test_minibatch_epoch_visits_each_row_once_including_tail():
    rows = [dict(features={'x':torch.tensor(i)}, targets={'y':torch.tensor(i)},
        metadata={'sample_id':str(i)}) for i in range(5)]
    batches = RowBatches(rows, 'cpu', 2)
    observed = [value for _ in range(3) for value in batches.next()['features']['x'].tolist()]
    assert sorted(observed) == list(range(5))
    assert batches.epochs == 1
    batches.next()
    assert batches.epochs == 2


@pytest.mark.parametrize('with_flow', [False, True])
def test_batched_evaluation_matches_single_batch_with_unequal_active_slots(model_batch, with_flow):
    model, features, targets = model_batch
    rows = [dict(features={k:v[i].clone() for k,v in features.items()},
        targets={k:v[i].clone() for k,v in targets.items()}, metadata={'sample_id':str(i)}) for i in range(2)]
    reference = evaluate(model, collate_rows(rows), with_flow=with_flow, save_predictions=True)
    actual = evaluate_rows(model, RowBatches(rows, 'cpu', 1), with_flow=with_flow, save_predictions=True)
    for name in ('free','gt_parent_diagnostic','free_geometry'):
        for key,value in reference[name].items():
            if isinstance(value,(int,float)) and not isinstance(value,bool):
                assert actual[name][key] == pytest.approx(value, rel=1e-5, abs=1e-6), (name,key)
    assert [p['sample_id'] for p in actual['predictions']] == ['0','1']
