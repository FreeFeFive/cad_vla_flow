"""Feedback chronology, native edit boundaries and predicted-only execution."""
from pathlib import Path

import numpy as np
import pytest
import torch

from external_baselines.native_codec import ARGUMENT_MASK, EOS, EXT, RepresentationError, encode_schema
from external_baselines.react.feedback import (NativeReACTFeedback, collate_react_rows,
                                               prepare_react_row, profile_lbp)
from external_baselines.react.geometry import RewardConfig


SPEC = {"operations": ["JoinFeatureOperation"], "extent_types": ["OneSideFeatureExtentType"], "max_length": 60}


def schema(profiles=1):
    return {"profiles": [{"plane": {"origin": [float(i)*3, 0., 0.], "normal": [0., 0., 1.],
                                     "axis_u": [1., 0., 0.], "axis_v": [0., 1., 0.]},
                           "loops": [{"is_outer": True, "curves": [{"type": "Circle3D", "center_uv": [0., 0.],
                                      "radius": 1., "normal_sign": 1}]}]} for i in range(profiles)]}


def sequence(profiles=1):
    return encode_schema(schema(profiles), operation="JoinFeatureOperation", extent="OneSideFeatureExtentType",
                         distance_mm=2., center=[0., 0., 0.], scale=20., max_length=60)


def goal():
    angle = torch.arange(16) * (2*torch.pi/16)
    return torch.stack((torch.cos(angle), torch.sin(angle), torch.ones(16)), -1)


def make_row(tmp_path, position, center=(0.,0.,0.)):
    center, scale = torch.tensor(center), 20.
    world = goal()
    surface = tmp_path / f"next{position}.npz"
    np.savez(surface, points=world.numpy())
    seq = encode_schema(schema(), operation="JoinFeatureOperation", extent="OneSideFeatureExtentType",
                        distance_mm=2., center=center.numpy(), scale=scale, max_length=60)
    command = torch.from_numpy(seq.commands).long()
    normalized = (world-center)/scale
    points = torch.cat((normalized, torch.zeros_like(normalized)), -1)
    return dict(commands=command, parameters=torch.from_numpy(seq.parameters).long(),
                parameters_float=torch.from_numpy(seq.parameters).float(),
                parameter_mask=torch.from_numpy(ARGUMENT_MASK[seq.commands].copy()),
                padding_mask=torch.arange(60)>=seq.length, length=seq.length, parameter_count=seq.parameter_count,
                current_points=points, goal_points=points, task_tokens=torch.zeros(24,dtype=torch.long),
                normalization_center=center, normalization_scale=torch.tensor(scale),
                targets={"operation": torch.tensor(0), "extent": torch.tensor(0), "distance_mm": torch.tensor(2.)},
                metadata={"sample_id": f"edit{position}", "trajectory_id": "trajectory0", "trajectory_position": position,
                          "current_step": str(tmp_path/f"state{position}.step"),
                          "target_step": str(tmp_path/f"state{position+1}.step"),
                          "goal_step": str(tmp_path/"goal.step"), "target_point_path": str(surface)},
                gt_schema=schema())


def test_history_reencoded_in_anchor_frame_and_exclusive_scaffold(tmp_path):
    rows = [make_row(tmp_path,0), make_row(tmp_path,1,(1.,2.,3.))]
    prepared = prepare_react_row(rows[1],rows,SPEC)
    history = rows[0]["length"]
    expected = encode_schema(schema(),operation="JoinFeatureOperation",extent="OneSideFeatureExtentType",
                             distance_mm=2.,center=[1.,2.,3.],scale=20.,max_length=60)
    assert prepared["react_history_length"] == history
    assert prepared["react_commands"][:history].tolist() == expected.commands[:expected.length].tolist()
    torch.testing.assert_close(prepared["react_parameters"][:history],torch.from_numpy(expected.parameters[:expected.length]).long())
    assert prepared["react_commands"][history-1] == EOS
    masks = prepared["react_scaffold_masks"]
    assert not masks[:3].any()  # SOL, circle, and EXT cannot see current EXT.
    assert masks[3:].all()     # EOS and next edit can see completed EXT.
    assert prepared["metadata"]["react_history_sample_ids"] == ["edit0"]


def test_alignment_only_eos_and_terminal_bonus_only_last_edit(tmp_path):
    rows = [make_row(tmp_path,0),make_row(tmp_path,1)]
    result = prepare_react_row(rows[1],rows,SPEC)
    reward = result["react_rewards"]
    config = RewardConfig()
    assert reward[0] == pytest.approx(-config.step_penalty)
    assert reward[2] == pytest.approx(1.-config.step_penalty) # coverage only
    assert reward[3] == pytest.approx(2.-config.step_penalty) # nonterminal edit
    assert reward[7] == pytest.approx(3.-config.step_penalty) # final edit terminal
    torch.testing.assert_close(result["react_returns_to_go"],reward.flip(0).cumsum(0).flip(0))


def test_collation_history_visible_but_not_supervised(tmp_path):
    rows=[make_row(tmp_path,0),make_row(tmp_path,1)]
    prepared=[prepare_react_row(row,rows,SPEC) for row in rows]
    batch=collate_react_rows(prepared)
    assert batch["commands"].shape == (2,8)
    assert not batch["padding_mask"][1].any()
    assert batch["loss_padding_mask"][1,:4].all()
    assert not batch["loss_padding_mask"][1,4:].any()
    assert batch["padding_mask"][0,4:].all()
    assert batch["react_returns_to_go"].shape == (2,8)


def test_missing_history_or_overflow_is_explicit_not_truncated(tmp_path):
    rows=[make_row(tmp_path,0),make_row(tmp_path,1)]
    with pytest.raises(ValueError,match="incomplete_trajectory_history"):
        prepare_react_row(rows[1],rows[1:],SPEC)
    with pytest.raises(ValueError,match="react_context_capacity"):
        prepare_react_row(rows[1],rows,SPEC,max_sequence=7)


class FakeExecutor:
    def __init__(self,fail_index=None):
        self.calls=[]
        self.fail_index=fail_index

    def execute(self,actions,current_step,tag,*,target_step=None):
        index=len(self.calls)
        self.calls.append((actions,Path(current_step),tag,target_step))
        success=index!=self.fail_index
        return {"executed": success,"solid_valid":success,"output_step":f"state{index+1}.step",
                "internal_steps":[{"index":index}],"metrics":{"success":success},
                "error":None if success else "kernel_failure"}


def test_callback_executes_each_ext_once_and_delays_alignment_until_eos(tmp_path):
    seq=sequence(2)
    commands=torch.from_numpy(seq.commands[:seq.length]).long()[None]
    parameters=torch.from_numpy(seq.parameters[:seq.length]).long()[None]
    executor=FakeExecutor()
    normalized_goal=goal()/20.
    feedback=NativeReACTFeedback(executor,"seed.step",normalized_goal,[0.,0.,0.],20.,tmp_path,
                                 terminal_edit=True,measurement_target_step="measurement_only.step",
                                 surface_sampler=lambda _: normalized_goal)
    rewards=[]
    for end in range(1,seq.length+1):
        rewards.append(float(feedback(commands[:,:end],parameters[:,:end])["reward"]))
    assert len(executor.calls)==2
    assert executor.calls[1][1]==Path("state1.step")
    assert all(call[3]=="measurement_only.step" for call in executor.calls)
    assert rewards[-1]==pytest.approx(2.99,abs=1e-6)
    assert rewards[0]==pytest.approx(-.01)
    assert feedback.last_execution["executed"] and feedback.last_execution["solid_valid"]
    assert len(feedback.last_execution["internal_steps"])==2
    assert feedback.last_execution["output_step"]=="state2.step"
    assert float(feedback(commands,parameters)["reward"])==0.
    assert len(executor.calls)==2


def test_callback_failure_sticky_and_never_replaced_by_ground_truth(tmp_path):
    seq=sequence(2)
    commands=torch.from_numpy(seq.commands[:seq.length]).long()[None]
    parameters=torch.from_numpy(seq.parameters[:seq.length]).long()[None]
    executor=FakeExecutor(fail_index=0)
    feedback=NativeReACTFeedback(executor,"seed.step",goal()/20.,[0.,0.,0.],20.,tmp_path,
                                 surface_sampler=lambda _: pytest.fail("failed state must not be sampled"))
    for end in range(1,seq.length+1):
        feedback(commands[:,:end],parameters[:,:end])
    assert len(executor.calls)==1
    assert feedback.last_execution["executed"] is False
    assert feedback.last_execution["solid_valid"] is False
    assert feedback.last_error=="kernel_failure"


def test_valid_ext_and_eos_keep_execution_when_surface_reward_is_unavailable(tmp_path):
    seq = sequence()
    commands = torch.from_numpy(seq.commands[:seq.length]).long()[None]
    parameters = torch.from_numpy(seq.parameters[:seq.length]).long()[None]
    executor = FakeExecutor()

    def unavailable_surface(_):
        raise OSError("surface worker failed after valid STEP")

    feedback = NativeReACTFeedback(executor, "seed.step", goal()/20., [0.,0.,0.], 20., tmp_path,
                                  surface_sampler=unavailable_surface)
    result = feedback(commands, parameters)
    assert len(executor.calls) == 1
    assert feedback.last_execution["executed"] is True
    assert feedback.last_execution["solid_valid"] is True
    assert feedback.last_execution["output_step"] == "state1.step"
    assert feedback.last_execution["reward_available"] is False
    assert "post_execution_reward_diagnostic:OSError" in feedback.last_execution["error"]
    assert torch.isfinite(result["reward"]).all()
    assert feedback._stopped
    assert float(feedback(commands, parameters)["reward"]) == 0.
    assert len(executor.calls) == 1


def test_invalid_eos_prefix_still_invalidates_previously_executed_ext(tmp_path):
    seq = sequence()
    commands = torch.from_numpy(seq.commands[:seq.length]).long()[None]
    parameters = torch.from_numpy(seq.parameters[:seq.length]).long()[None]
    # Append an unclosed SOL before EOS after the valid EXT.
    commands = torch.cat((commands[:, :-1], torch.tensor([[4, EOS]])), dim=1)
    parameters = torch.cat((parameters[:, :-1], torch.full((1, 2, 16), -1)), dim=1)
    executor = FakeExecutor()
    feedback = NativeReACTFeedback(executor, "seed.step", goal()/20., [0.,0.,0.], 20., tmp_path,
                                  surface_sampler=lambda _: pytest.fail("invalid native EOS must not sample"))
    feedback(commands, parameters)
    assert len(executor.calls) == 1
    assert feedback.last_execution["executed"] is False
    assert feedback.last_execution["solid_valid"] is False
    assert feedback.last_error


@pytest.mark.parametrize("stage", ["cad", "eos_reward"])
@pytest.mark.parametrize("error_type,message", [
    (torch.OutOfMemoryError, "allocation failed"),
    (MemoryError, "host allocation failed"),
    (RuntimeError, "CUDA out of memory. Tried to allocate 128 MiB"),
])
def test_callback_never_turns_infrastructure_oom_into_prediction_failure(
        tmp_path, monkeypatch, stage, error_type, message):
    seq = sequence()
    commands = torch.from_numpy(seq.commands[:seq.length]).long()[None]
    parameters = torch.from_numpy(seq.parameters[:seq.length]).long()[None]
    failure = error_type(message)
    executor = FakeExecutor()

    def fail(*args, **kwargs):
        raise failure

    if stage == "cad":
        monkeypatch.setattr(executor, "execute", fail)
    feedback = NativeReACTFeedback(executor, "seed.step", goal()/20., [0.,0.,0.], 20., tmp_path,
                                  surface_sampler=fail if stage == "eos_reward" else lambda _: goal()/20.)
    with pytest.raises(error_type) as caught:
        feedback(commands, parameters)
    assert caught.value is failure
    assert feedback.last_error is None
    if stage == "cad":
        assert feedback.last_execution is None
    else:
        assert feedback.last_execution["executed"] is True
        assert feedback.last_execution["solid_valid"] is True
        assert feedback.last_execution["error"] is None
        assert "reward_available" not in feedback.last_execution


def test_representation_failure_is_not_reclassified_by_oom_words(tmp_path, monkeypatch):
    seq = sequence()
    commands = torch.from_numpy(seq.commands[:seq.length]).long()[None]
    parameters = torch.from_numpy(seq.parameters[:seq.length]).long()[None]
    executor = FakeExecutor()

    def fail(*args, **kwargs):
        raise RepresentationError("CUDA out of memory is just model-produced failure text")

    monkeypatch.setattr(executor, "execute", fail)
    feedback = NativeReACTFeedback(executor, "seed.step", goal()/20., [0.,0.,0.], 20., tmp_path,
                                  surface_sampler=lambda _: goal()/20.)
    feedback(commands, parameters)
    assert feedback.last_execution["executed"] is False
    assert feedback.last_execution["solid_valid"] is False
    assert feedback.last_error == "CUDA out of memory is just model-produced failure text"


def test_callback_skips_true_history_prefix(tmp_path):
    seq=sequence()
    command=torch.from_numpy(seq.commands[:seq.length]).long()[None]
    parameter=torch.from_numpy(seq.parameters[:seq.length]).long()[None]
    executor=FakeExecutor()
    feedback=NativeReACTFeedback(executor,"seed.step",goal()/20.,[0.,0.,0.],20.,tmp_path,
                                 history_length=seq.length,surface_sampler=lambda _:goal()/20.)
    feedback(torch.cat((command,command),1),torch.cat((parameter,parameter),1))
    assert len(executor.calls)==1


def test_negative_height_lbp_uses_true_signed_slab():
    points=torch.tensor([[1.,0.,-1.],[1.,0.,1.]])
    mask=profile_lbp(schema()["profiles"][0],-2.,points,[0.,0.,0.],1.)
    assert mask.tolist()==[True,False]
