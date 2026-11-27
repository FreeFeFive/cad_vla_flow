import numpy as np
import pytest
import torch

from tools import audit_firststep_observation_gap as audit


def test_first_step_merge_rejects_duplicate_trajectory_view():
    item = dict(position=0, trajectory_id='a', view_id=0, trajectory_number=0)
    with pytest.raises(ValueError, match='duplicate'):
        audit.first_steps([{'steps':[item]}, {'steps':[item]}])


def test_point_intervention_preserves_brep_and_canonical_frame(monkeypatch):
    template = {'normalization_center':torch.tensor([1.,2.,3.]),
                'normalization_scale':torch.tensor(2.), 'entity_features':torch.randn(2,16),
                'pointercad_face_grids':torch.randn(2,3,3,8)}
    current = {'points':np.asarray([[3.,2.,3.],[5.,2.,3.]]), 'normals':np.asarray([[1.,0.,0.],[0.,1.,0.]])}
    goal = {'points':np.asarray([[1.,4.,3.],[1.,6.,3.]]), 'normals':np.asarray([[0.,0.,1.],[0.,0.,-1.]])}
    monkeypatch.setattr(audit, 'sample_multiview_indices', lambda *args:(np.asarray([1]),np.asarray([0]),{'test':True}))
    changed,_ = audit.resample_points(template,current,goal,{})
    assert changed['entity_features'] is template['entity_features']
    assert changed['pointercad_face_grids'] is template['pointercad_face_grids']
    assert changed['normalization_center'] is template['normalization_center']
    torch.testing.assert_close(changed['current_points'],torch.tensor([[2.,0.,0.]]))
    torch.testing.assert_close(changed['goal_points'],torch.tensor([[0.,1.,0.]]))
    assert 'current_points' not in template


def test_parity_separates_discrete_from_continuous():
    original = {'pointer':0,'profile_values':[[1.]],'distance_mm':2.}
    changed = {'pointer':1,'profile_values':[[1.25]],'distance_mm':3.}
    result = audit.prediction_parity(original,changed)
    assert result['discrete_equal'] is False
    assert result['continuous_max_abs'] == {'profile_values':.25,'distance_mm':1.}


def test_missing_target_is_not_a_correct_action():
    result = audit.aggregate([{'arms':{'A':{'latest':{'metrics':None}}}}])
    assert result['latest/A']['attempted'] == 1
    assert result['latest/A'].get('whole_action_discrete',0) == 0
